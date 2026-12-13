"""Trace-driven two-stage CPU-GPU pipeline simulator and policy evaluator (RQ2)."""

import argparse
import csv
import math
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from autoscaling.baselines import (
    IndependentQuantilePolicy,
    KEDAPolicy,
    MagicScalerStylePolicy,
    PointHeadroomPolicy,
    ReactiveHPAPolicy,
)
from autoscaling.controller import ClusterSpec, TwoTimescaleJointController
from prediction.forecaster import JointConformalForecaster, load_trace_arrays


def _percentile(vals, pct: float) -> float:
    ordered = sorted(vals)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _advance_timers(timers: list[int], ready: int, cap: int) -> tuple[int, list[int]]:
    """Advance 1s startup timers up to current node capacity `cap`."""
    still: list[int] = []
    for rem in timers:
        if rem <= 1 and ready < cap:
            ready += 1
        elif rem <= 1:
            # Pod image/schedule waits for node capacity to become ready
            still.append(1)
        else:
            still.append(rem - 1)
    return ready, still


def _reconcile_pod_timers(
    ready: int,
    target: int,
    new_target: int,
    timers: list[int],
    delay_s: int,
    scale_up_delays: list[float],
    extra_delay_s: int = 0,
) -> tuple[int, int, list[int], int]:
    """Apply target replica change, returning (ready, target, timers, actions_inc)."""
    if new_target == target:
        return ready, target, timers, 0
    if new_target < ready:
        return max(1, new_target), new_target, [], 1
    needed = new_target - (ready + len(timers))
    if needed > 0:
        pod_delay = delay_s + extra_delay_s
        for _ in range(needed):
            timers.append(pod_delay)
            scale_up_delays.append(float(pod_delay))
    elif needed < 0:
        timers = timers[: max(0, new_target - ready)]
    return ready, new_target, timers, 1


def simulate_trace(
    spec: ClusterSpec,
    trace_rows: list[dict],
    forecasts_slow: dict[int, dict],
    forecasts_fast: dict[int, dict],
    policy_name: str,
    fixed_gc: tuple[int, int] | None = None,
    node_cooldown_sec: int = 20,
    return_series: bool = False,
):
    """Simulate 1s control steps with pod startup delays L_g/L_c, GPU saturation, and optional multi-node provisioning."""
    controller = TwoTimescaleJointController(spec)
    baselines = {
        "HPA": ReactiveHPAPolicy(spec),
        "KEDA": KEDAPolicy(spec),
        "PointHeadroom": PointHeadroomPolicy(spec),
        "IndependentQuantile": IndependentQuantilePolicy(spec),
        "MagicScalerStyle": MagicScalerStylePolicy(spec),
    }

    ready_nodes = 1
    pending_node_timers: list[int] = []
    node_scale_ups = 0
    node_idle_steps = 0

    ready_g, ready_c = (fixed_gc if fixed_gc else (1, 1))
    target_g, target_c = ready_g, ready_c
    pending_g_timers: list[int] = []
    pending_c_timers: list[int] = []

    q_cpu = 0.0
    q_gpu = 0.0
    scaling_actions = 0
    scale_up_delays: list[float] = []
    total_energy_j = 0.0
    total_mem_gb_s = 0.0
    total_cpu_core_s = 0.0
    total_reqs = 0.0
    slo_viol_reqs = 0.0
    step_p99_latencies = []
    step_throughputs = []
    g_history = []
    c_history = []
    nodes_history = []
    gpu_util_history = []
    gpu_eff_history = []
    per_step = []

    for row in trace_rows:
        t = int(row["t_sec"])
        w_cpu = float(row["w_cpu_units"])
        w_gpu = float(row["w_gpu_units"])
        p_hr = float(row["p_highres"])

        # Advance multi-node provisioning timers first, then pod startup timers
        still_nodes: list[int] = []
        for rem in pending_node_timers:
            if rem <= 1:
                ready_nodes = min(spec.max_nodes, ready_nodes + 1)
            else:
                still_nodes.append(rem - 1)
        pending_node_timers = still_nodes

        ready_g, pending_g_timers = _advance_timers(pending_g_timers, ready_g, spec.max_cluster_g(ready_nodes))
        ready_c, pending_c_timers = _advance_timers(pending_c_timers, ready_c, spec.max_cluster_c(ready_nodes))

        # Policy decision
        if fixed_gc is not None:
            new_g, new_c = fixed_gc
        else:
            f_slow = forecasts_slow.get(t + spec.l_g_sec)
            f_fast = forecasts_fast.get(t + spec.l_c_sec)
            if f_slow is None or f_fast is None:
                new_g, new_c = target_g, target_c
            elif policy_name == "TwoTimescaleJoint":
                new_g = controller.decide_stage1_gpu(
                    f_slow["point_cpu"],
                    f_slow["point_gpu"],
                    f_slow["upper_cpu"],
                    f_slow["upper_gpu"],
                    target_g,
                )
                committed_g = max(ready_g, new_g) if new_g >= ready_g else new_g
                new_c = controller.decide_stage2_cpu(
                    committed_g,
                    f_fast["point_cpu"],
                    f_fast["point_gpu"],
                    f_fast["upper_cpu"],
                )
            else:
                state = {
                    "cur_g": ready_g,
                    "cur_c": ready_c,
                    "obs_cpu": w_cpu,
                    "obs_gpu": w_gpu,
                    "queue_len": q_cpu + q_gpu,
                    "point_cpu_fast": f_fast["point_cpu"],
                    "point_gpu_slow": f_slow["point_gpu"],
                    "upper_gpu_slow": f_slow["upper_gpu"],
                    "uncal_up_cpu_slow": f_slow["uncal_up_cpu"],
                    "uncal_up_gpu_slow": f_slow["uncal_up_gpu"],
                }
                new_g, new_c = baselines[policy_name].step(state)

        # Trigger GPU node provisioning when target replicas exceed ready+pending node capacity
        extra_g_delay = 0
        extra_c_delay = 0
        if spec.max_nodes > 1:
            req_nodes = max(
                spec.min_nodes_for_g(new_g),
                min(spec.max_nodes, math.ceil(new_c / spec.c_max)),
            )
            if req_nodes > ready_nodes + len(pending_node_timers):
                add_nodes = req_nodes - (ready_nodes + len(pending_node_timers))
                for _ in range(add_nodes):
                    pending_node_timers.append(spec.node_provision_sec)
                    node_scale_ups += 1
                node_idle_steps = 0
            elif req_nodes < ready_nodes and not pending_node_timers:
                node_idle_steps += 1
                if node_idle_steps >= node_cooldown_sec:
                    ready_nodes = max(1, req_nodes)
                    ready_g = min(ready_g, spec.max_cluster_g(ready_nodes))
                    ready_c = min(ready_c, spec.max_cluster_c(ready_nodes))
                    node_idle_steps = 0
            else:
                node_idle_steps = 0
            if new_g > spec.max_cluster_g(ready_nodes) and pending_node_timers:
                extra_g_delay = max(pending_node_timers)
            if new_c > spec.max_cluster_c(ready_nodes) and pending_node_timers:
                extra_c_delay = max(pending_node_timers)

        # Apply scaling changes with L_g / L_c startup delays on scale-up (+ node wait if new node needed)
        ready_g, target_g, pending_g_timers, inc_g = _reconcile_pod_timers(
            ready_g, target_g, new_g, pending_g_timers, spec.l_g_sec, scale_up_delays, extra_g_delay
        )
        ready_c, target_c, pending_c_timers, inc_c = _reconcile_pod_timers(
            ready_c, target_c, new_c, pending_c_timers, spec.l_c_sec, scale_up_delays, extra_c_delay
        )
        scaling_actions += inc_g + inc_c

        # Execute 1-second CPU -> GPU pipeline step
        cap_c = spec.mu_c * ready_c
        cap_g = spec.cluster_mu_g(ready_g, ready_nodes)

        cpu_demand = w_cpu + q_cpu
        cpu_done = min(cpu_demand, cap_c)
        q_cpu = max(0.0, cpu_demand - cap_c)

        # Convert processed CPU work units back into GPU requests proportionally
        cpu_to_gpu_ratio = w_gpu / max(w_cpu, 1e-6)
        gpu_arrivals = cpu_done * cpu_to_gpu_ratio
        gpu_demand = gpu_arrivals + q_gpu
        gpu_done = min(gpu_demand, cap_g)
        q_gpu = max(0.0, gpu_demand - cap_g)

        # Latency model calibrated from single & multi-replica runs
        cpu_service_ms = spec.cpu_lowres_ms * (1.0 - p_hr) + spec.cpu_highres_ms * p_hr
        gpu_service_ms = spec.cluster_gpu_inf_ms(ready_g, ready_nodes)
        rho_c = min(0.99, cpu_demand / max(cap_c, 1e-6))
        rho_g = min(0.99, gpu_demand / max(cap_g, 1e-6))
        # M/G/1-style tail + queue drain contribution
        queue_ms = ((q_cpu / max(cap_c, 1e-6)) + (q_gpu / max(cap_g, 1e-6))) * 1000.0
        util_infl_ms = (rho_c / max(1.0 - rho_c, 0.08)) * 8.0 + (rho_g / max(1.0 - rho_g, 0.08)) * 14.0
        p99_ms = cpu_service_ms + gpu_service_ms + spec.base_overhead_ms + queue_ms + util_infl_ms

        step_p99_latencies.append(p99_ms)
        step_throughputs.append(gpu_done)
        g_history.append(ready_g)
        c_history.append(ready_c)
        nodes_history.append(ready_nodes)
        gpu_util_history.append(min(100.0, (gpu_done / max(cap_g, 1e-6)) * 100.0))
        gpu_eff_history.append(gpu_done / max(ready_g, 1))
        total_reqs += w_gpu
        if p99_ms > spec.slo_ms:
            # Estimate violated fraction proportionally to how far p99 exceeds SLO
            frac = min(1.0, max(0.05, (p99_ms - spec.slo_ms) / max(p99_ms, 1.0)))
            slo_viol_reqs += w_gpu * frac

        step_power_w = spec.expected_power_w(ready_g, ready_c, gpu_done, nodes=ready_nodes)
        total_energy_j += step_power_w
        alloc_g = ready_g + len(pending_g_timers)
        total_mem_gb_s += alloc_g * spec.m_model_gb + ready_nodes * spec.m_runtime_gb
        total_cpu_core_s += ready_c * min(1.0, max(0.15, cpu_demand / max(cap_c, 1e-6)))
        if return_series:
            per_step.append({
                "t_sec": t,
                "sim_rps": round(gpu_done, 2),
                "sim_p99_ms": round(p99_ms, 2),
                "sim_power_w": round(step_power_w, 2),
            })

    summary = {
        "policy": policy_name,
        "slo_violation_rate": round(slo_viol_reqs / max(total_reqs, 1.0), 4),
        "p95_latency_ms": round(_percentile(step_p99_latencies, 95), 2),
        "p99_latency_ms": round(_percentile(step_p99_latencies, 99), 2),
        "mean_p99_ms": round(float(np.mean(step_p99_latencies)), 2),
        "gpu_energy_j_per_req": round(total_energy_j / max(total_reqs, 1.0), 4),
        "gpu_mem_gb_s": round(total_mem_gb_s, 2),
        "cpu_core_s": round(total_cpu_core_s, 2),
        "mean_g": round(float(np.mean(g_history)), 2),
        "max_g": int(max(g_history)),
        "mean_c": round(float(np.mean(c_history)), 2),
        "max_c": int(max(c_history)),
        "mean_nodes": round(float(np.mean(nodes_history)), 2),
        "max_nodes": int(max(nodes_history)),
        "node_scale_ups": node_scale_ups,
        "mean_gpu_util_pct": round(float(np.mean(gpu_util_history)), 2),
        "gpu_efficiency_rps_per_g": round(float(np.mean(gpu_eff_history)), 2),
        "scaling_actions": scaling_actions,
        "scale_up_events": len(scale_up_delays),
        "mean_scaling_delay_s": round(float(np.mean(scale_up_delays)), 2) if scale_up_delays else 0.0,
        "mean_throughput_rps": round(float(np.mean(step_throughputs)), 2),
    }
    if return_series:
        summary["per_step"] = per_step
    return summary


def run_policy_comparison(
    trace_paths: dict[str, str],
    out_csv: str,
    spec: ClusterSpec | None = None,
    source_labels: dict[str, str] | None = None,
    trace_scale: float = 1.0,
):
    spec = spec or ClusterSpec()
    source_labels = source_labels or {}
    policies = [
        "HPA",
        "KEDA",
        "PointHeadroom",
        "IndependentQuantile",
        "MagicScalerStyle",
        "TwoTimescaleJoint",
    ]
    all_results = []
    for trace_name, path in trace_paths.items():
        w_cpu, w_gpu, p_hr, rows = load_trace_arrays(path)
        if trace_scale != 1.0:
            w_cpu = w_cpu * trace_scale
            w_gpu = w_gpu * trace_scale
        mid = len(w_cpu) // 2

        fc_slow = JointConformalForecaster(horizon=spec.l_g_sec, lag=10, epsilon=0.05)
        fc_slow.fit(w_cpu[:mid], w_gpu[:mid], p_hr[:mid])
        preds_slow = {
            p["target_t"]: p
            for p in fc_slow.predict_series(w_cpu[mid:], w_gpu[mid:], p_hr[mid:], adaptive=True)
        }

        fc_fast = JointConformalForecaster(horizon=spec.l_c_sec, lag=10, epsilon=0.05)
        fc_fast.fit(w_cpu[:mid], w_gpu[:mid], p_hr[:mid])
        preds_fast = {
            p["target_t"]: p
            for p in fc_fast.predict_series(w_cpu[mid:], w_gpu[mid:], p_hr[mid:], adaptive=True)
        }

        eval_rows = []
        for idx, r in enumerate(rows[mid:]):
            # Re-index relative to mid slice so target_t aligns
            r_copy = dict(r)
            r_copy["t_sec"] = idx
            if trace_scale != 1.0:
                r_copy["w_cpu_units"] = float(r["w_cpu_units"]) * trace_scale
                r_copy["w_gpu_units"] = float(r["w_gpu_units"]) * trace_scale
            eval_rows.append(r_copy)

        for pol in policies:
            res = simulate_trace(spec, eval_rows, preds_slow, preds_fast, pol)
            res["trace"] = trace_name
            res["trace_source"] = source_labels.get(trace_name, "synthetic")
            res["profile"] = spec.profile_name
            all_results.append(res)
            node_info = f" n={res['mean_nodes']:.2f}" if spec.max_nodes > 1 else ""
            print(
                f"{trace_name:22s} | {pol:20s} | viol={res['slo_violation_rate']:.4f} | "
                f"p99={res['p99_latency_ms']:7.2f} ms | rps={res['mean_throughput_rps']:6.1f} | "
                f"g={res['mean_g']:.2f} c={res['mean_c']:.2f}{node_info} | eff={res['gpu_efficiency_rps_per_g']:5.1f} rps/g | "
                f"E={res['gpu_energy_j_per_req']:.4f} J/req | actions={res['scaling_actions']}"
            )

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    fieldnames = [
        "profile",
        "trace",
        "trace_source",
        "policy",
        "slo_violation_rate",
        "p95_latency_ms",
        "p99_latency_ms",
        "mean_p99_ms",
        "mean_throughput_rps",
        "gpu_energy_j_per_req",
        "gpu_mem_gb_s",
        "cpu_core_s",
        "mean_g",
        "max_g",
        "mean_c",
        "max_c",
        "mean_nodes",
        "max_nodes",
        "node_scale_ups",
        "mean_gpu_util_pct",
        "gpu_efficiency_rps_per_g",
        "scaling_actions",
        "scale_up_events",
        "mean_scaling_delay_s",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run simulator-based autoscaling policy evaluation.")
    parser.add_argument("--profile", choices=["rtx2050", "rtx5060ti"], default="rtx2050")
    parser.add_argument("--lg-sec", type=int, default=None)
    parser.add_argument("--max-nodes", type=int, default=1)
    parser.add_argument("--node-provision-s", type=int, default=30)
    parser.add_argument("--scale-trace", type=float, default=1.0)
    parser.add_argument("--gpu-mem-gb", type=float, default=None, help="Override per-GPU VRAM limit in GB (e.g., 24.0)")
    parser.add_argument("--model-mem-gb", type=float, default=None, help="Override per-replica model VRAM in GB")
    parser.add_argument("--workloads-dir", default=os.path.join(ROOT_DIR, "data", "workloads"))
    parser.add_argument("--hardware-trace", default=None)
    parser.add_argument("--out", default=os.path.join(ROOT_DIR, "results", "policy_comparison.csv"))
    args = parser.parse_args()

    if args.profile == "rtx5060ti":
        spec = ClusterSpec.rtx5060ti(
            l_g_sec=args.lg_sec if args.lg_sec is not None else 3,
            max_nodes=args.max_nodes,
            node_provision_sec=args.node_provision_s,
        )
    else:
        spec = ClusterSpec(
            max_nodes=args.max_nodes,
            node_provision_sec=args.node_provision_s,
        )
        if args.lg_sec is not None:
            spec.l_g_sec = args.lg_sec

    if args.gpu_mem_gb is not None:
        spec.gpu_mem_limit_gb = args.gpu_mem_gb
    if args.model_mem_gb is not None:
        spec.m_model_gb = args.model_mem_gb

    traces = {
        k: os.path.join(args.workloads_dir, f"{k}_trace.csv")
        for k in ("azure_like", "burst", "ramp")
        if os.path.isfile(os.path.join(args.workloads_dir, f"{k}_trace.csv"))
    }
    labels = {k: "synthetic" for k in traces}
    if args.hardware_trace and os.path.isfile(args.hardware_trace):
        traces["rtx5060ti_live_replay"] = args.hardware_trace
        labels["rtx5060ti_live_replay"] = "hardware_trace"

    run_policy_comparison(traces, args.out, spec=spec, source_labels=labels, trace_scale=args.scale_trace)
