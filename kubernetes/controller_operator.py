"""Kubernetes two-timescale joint CPU-GPU autoscaling operator."""

import argparse
from collections import deque
import csv
import json
import os
import signal
import sys
import time
import urllib.parse
import urllib.request
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Load external `kubernetes` package from site-packages without shadowing by local `kubernetes/` dir.
_saved_path = list(sys.path)
sys.path = [p for p in sys.path if os.path.abspath(p or ".") not in {ROOT_DIR, THIS_DIR}]
try:
    from kubernetes import client as k8s_client, config as k8s_config  # noqa: E402
except ImportError:
    k8s_client = None
    k8s_config = None
sys.path = _saved_path
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from autoscaling.baselines import (
    IndependentQuantilePolicy,
    KEDAPolicy,
    MagicScalerStylePolicy,
    PointHeadroomPolicy,
    ReactiveHPAPolicy,
)
from autoscaling.controller import ClusterSpec, TwoTimescaleJointController
from prediction.forecaster import JointConformalForecaster, load_trace_arrays


def query_prometheus_scalar(prom_url: str, promql: str, default: float = 0.0) -> float:
    qs = urllib.parse.urlencode({"query": promql})
    url = f"{prom_url.rstrip('/')}/api/v1/query?{qs}"
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        res = payload.get("data", {}).get("result", [])
        if res:
            return float(res[0]["value"][1])
    except Exception:
        pass
    return default


class JointAutoscalingOperator:
    """Watches Prometheus CPU/GPU demand and reconciles K8s Deployment replicas."""

    def __init__(
        self,
        namespace: str,
        cpu_deploy: str,
        gpu_deploy: str,
        prom_url: str,
        spec: ClusterSpec,
        fc_slow: JointConformalForecaster,
        fc_fast: JointConformalForecaster,
        policy_name: str = "TwoTimescaleJoint",
        dry_run: bool = False,
    ):
        self.namespace = namespace
        self.cpu_deploy = cpu_deploy
        self.gpu_deploy = gpu_deploy
        self.prom_url = prom_url
        self.spec = spec
        self.policy_name = policy_name
        self.controller = TwoTimescaleJointController(spec)
        self.baselines = {
            "HPA": ReactiveHPAPolicy(spec),
            "KEDA": KEDAPolicy(spec),
            "PointHeadroom": PointHeadroomPolicy(spec),
            "IndependentQuantile": IndependentQuantilePolicy(spec),
            "MagicScalerStyle": MagicScalerStylePolicy(spec),
        }
        self.fc_slow = fc_slow
        self.fc_fast = fc_fast
        self.dry_run = dry_run

        self.hist_cpu = deque(maxlen=max(20, fc_slow.lag + 5))
        self.hist_gpu = deque(maxlen=max(20, fc_slow.lag + 5))
        self.hist_phr = deque(maxlen=max(20, fc_slow.lag + 5))
        self.apps_v1 = None
        if not dry_run:
            if k8s_client is None or k8s_config is None:
                raise RuntimeError("Install the `kubernetes` package (`pip install kubernetes`) for live cluster mode.")
            try:
                k8s_config.load_incluster_config()
            except k8s_config.ConfigException:
                k8s_config.load_kube_config()
            self.apps_v1 = k8s_client.AppsV1Api()

    def get_replicas(self, name: str) -> int:
        if self.dry_run or self.apps_v1 is None:
            return 1
        dep = self.apps_v1.read_namespaced_deployment(name, self.namespace)
        return dep.spec.replicas or 1

    def scale_deployment(self, name: str, replicas: int):
        if self.dry_run or self.apps_v1 is None:
            print(f"[DRY-RUN] scale {self.namespace}/{name} -> {replicas}")
            return
        body = {"spec": {"replicas": int(replicas)}}
        self.apps_v1.patch_namespaced_deployment_scale(name, self.namespace, body)
        print(f"[K8S] scaled {self.namespace}/{name} -> {replicas}")

    def reconcile_once(
        self,
        obs_cpu: float,
        obs_gpu: float,
        obs_phr: float,
        step_idx: int,
        obs_queue: float = 0.0,
    ):
        self.hist_cpu.append(obs_cpu)
        self.hist_gpu.append(obs_gpu)
        self.hist_phr.append(obs_phr)

        if len(self.hist_cpu) <= self.fc_slow.lag:
            return None

        w_c = np.array(self.hist_cpu, dtype=np.float32)
        w_g = np.array(self.hist_gpu, dtype=np.float32)
        p_h = np.array(self.hist_phr, dtype=np.float32)

        # Pad short horizon tail with latest observation for single-step online inference
        pad = np.full(self.fc_slow.horizon + 1, w_c[-1], dtype=np.float32)
        pad_g = np.full(self.fc_slow.horizon + 1, w_g[-1], dtype=np.float32)
        pad_p = np.full(self.fc_slow.horizon + 1, p_h[-1], dtype=np.float32)

        slow_pred = self.fc_slow.predict_series(
            np.concatenate([w_c, pad]), np.concatenate([w_g, pad_g]), np.concatenate([p_h, pad_p]), adaptive=True
        )[-1]
        fast_pred = self.fc_fast.predict_series(
            np.concatenate([w_c, pad[: self.fc_fast.horizon + 1]]),
            np.concatenate([w_g, pad_g[: self.fc_fast.horizon + 1]]),
            np.concatenate([p_h, pad_p[: self.fc_fast.horizon + 1]]),
            adaptive=True,
        )[-1]

        cur_g = self.get_replicas(self.gpu_deploy)
        cur_c = self.get_replicas(self.cpu_deploy)

        if self.policy_name == "TwoTimescaleJoint":
            # Stage 1 (slow GPU timescale): run every L_c steps or on GPU boundary
            new_g = cur_g
            if step_idx % max(1, self.spec.l_c_sec) == 0:
                new_g = self.controller.decide_stage1_gpu(
                    slow_pred["point_cpu"],
                    slow_pred["point_gpu"],
                    slow_pred["upper_cpu"],
                    slow_pred["upper_gpu"],
                    cur_g,
                )
            # Stage 2 (fast CPU correction): every step given committed g
            new_c = self.controller.decide_stage2_cpu(
                new_g,
                fast_pred["point_cpu"],
                fast_pred["point_gpu"],
                fast_pred["upper_cpu"],
            )
        else:
            state = {
                "cur_g": cur_g,
                "cur_c": cur_c,
                "obs_cpu": obs_cpu,
                "obs_gpu": obs_gpu,
                "queue_len": obs_queue,
                "point_cpu_fast": fast_pred["point_cpu"],
                "point_gpu_slow": slow_pred["point_gpu"],
                "upper_gpu_slow": slow_pred["upper_gpu"],
                "uncal_up_cpu_slow": slow_pred["uncal_up_cpu"],
                "uncal_up_gpu_slow": slow_pred["uncal_up_gpu"],
            }
            new_g, new_c = self.baselines[self.policy_name].step(state)

        if new_g != cur_g:
            self.scale_deployment(self.gpu_deploy, new_g)
        if new_c != cur_c:
            self.scale_deployment(self.cpu_deploy, new_c)
        return new_g, new_c

    def run_loop(self, interval_s: float = 1.0, max_steps: int | None = None, log_csv: str | None = None):
        step = 0
        history = []
        stop_flag = {"stop": False}

        def _handle_sig(_signum, _frame):
            stop_flag["stop"] = True

        signal.signal(signal.SIGTERM, _handle_sig)
        signal.signal(signal.SIGINT, _handle_sig)
        try:
            while not stop_flag["stop"] and (max_steps is None or step < max_steps):
                obs_gpu = query_prometheus_scalar(
                    self.prom_url, 'sum(rate(inference_requests_total[10s]))', default=20.0
                )
                obs_pre_rps = query_prometheus_scalar(
                    self.prom_url, 'sum(rate(preprocess_requests_total[10s]))', default=obs_gpu
                )
                obs_cpu = query_prometheus_scalar(
                    self.prom_url, 'sum(rate(preprocess_work_units_total[10s]))', default=obs_gpu * 1.5
                )
                obs_phr = query_prometheus_scalar(
                    self.prom_url, 'avg(preprocess_highres_ratio)', default=0.15
                )
                obs_queue = max(0.0, obs_pre_rps - obs_gpu)
                res = self.reconcile_once(obs_cpu, obs_gpu, obs_phr, step, obs_queue=obs_queue)
                history.append({
                    "step": step,
                    "obs_cpu": round(obs_cpu, 3),
                    "obs_gpu": round(obs_gpu, 3),
                    "obs_phr": round(obs_phr, 4),
                    "target_g": res[0] if res else "",
                    "target_c": res[1] if res else "",
                })
                step += 1
                time.sleep(interval_s)
        finally:
            if log_csv and history:
                os.makedirs(os.path.dirname(log_csv) or ".", exist_ok=True)
                with open(log_csv, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                    w.writeheader()
                    w.writerows(history)


def main():
    parser = argparse.ArgumentParser(description="Two-timescale Kubernetes autoscaling operator.")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--cpu-deploy", default="cpu-preprocessor")
    parser.add_argument("--gpu-deploy", default="gpu-model-server")
    parser.add_argument("--prom-url", default="http://prometheus-operated.monitoring:9090")
    parser.add_argument("--train-trace", default=os.path.join(ROOT_DIR, "data", "workloads", "azure_like_trace.csv"))
    parser.add_argument("--profile", choices=["rtx2050", "rtx5060ti"], default="rtx2050")
    parser.add_argument(
        "--policy",
        choices=["TwoTimescaleJoint", "HPA", "KEDA", "PointHeadroom", "IndependentQuantile", "MagicScalerStyle"],
        default="TwoTimescaleJoint",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--log-csv", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run offline dry-run reconciliation check")
    args = parser.parse_args()

    spec = ClusterSpec.rtx5060ti() if args.profile == "rtx5060ti" else ClusterSpec()
    w_cpu, w_gpu, p_hr, _ = load_trace_arrays(args.train_trace)
    fc_slow = JointConformalForecaster(horizon=spec.l_g_sec, lag=10, epsilon=0.05).fit(w_cpu, w_gpu, p_hr)
    fc_fast = JointConformalForecaster(horizon=spec.l_c_sec, lag=10, epsilon=0.05).fit(w_cpu, w_gpu, p_hr)

    op = JointAutoscalingOperator(
        args.namespace,
        args.cpu_deploy,
        args.gpu_deploy,
        args.prom_url,
        spec,
        fc_slow,
        fc_fast,
        policy_name=args.policy,
        dry_run=args.dry_run or args.smoke_test,
    )
    if args.smoke_test:
        for i in range(15):
            res = op.reconcile_once(float(w_cpu[i]), float(w_gpu[i]), float(p_hr[i]), i)
            if res is not None:
                print(f"step={i} decision (g, c)={res}")
    else:
        op.run_loop(max_steps=args.max_steps, log_csv=args.log_csv)


if __name__ == "__main__":
    main()
