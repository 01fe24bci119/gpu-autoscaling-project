"""Trace-driven two-stage CPU-GPU pipeline simulator and policy evaluator (RQ2)."""

import csv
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


def simulate_trace(
    spec: ClusterSpec,
    trace_rows: list[dict],
    forecasts_slow: dict[int, dict],
    forecasts_fast: dict[int, dict],
    policy_name: str,
    fixed_gc: tuple[int, int] | None = None,
):
    """Simulate 1-second control steps with pod startup delays L_g, L_c and shared-GPU saturation."""
    controller = TwoTimescaleJointController(spec)
    baselines = {
        "HPA": ReactiveHPAPolicy(spec),
        "KEDA": KEDAPolicy(spec),
        "PointHeadroom": PointHeadroomPolicy(spec),
        "IndependentQuantile": IndependentQuantilePolicy(spec),
        "MagicScalerStyle": MagicScalerStylePolicy(spec),
    }

    ready_g, ready_c = (fixed_gc if fixed_gc else (1, 1))
    target_g, target_c = ready_g, ready_c
    pending_g_timers: list[int] = []
    pending_c_timers: list[int] = []

    q_cpu = 0.0
    q_gpu = 0.0
    scaling_actions = 0
    total_energy_j = 0.0
    total_mem_gb_s = 0.0
    total_cpu_core_s = 0.0
    total_reqs = 0.0
    slo_viol_reqs = 0.0
    step_p99_latencies = []
    step_throughputs = []

    for row in trace_rows:
        t = int(row["t_sec"])
        w_cpu = float(row["w_cpu_units"])
        w_gpu = float(row["w_gpu_units"])
        p_hr = float(row["p_highres"])

        # Advance pending replica startup timers
        still_g = []
        for rem in pending_g_timers:
            if rem <= 1:
                ready_g = min(spec.max_feasible_g(), ready_g + 1)
            else:
                still_g.append(rem - 1)
        pending_g_timers = still_g

        still_c = []
        for rem in pending_c_timers:
            if rem <= 1:
                ready_c = min(spec.c_max, ready_c + 1)
            else:
                still_c.append(rem - 1)
        pending_c_timers = still_c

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

        # Apply scaling changes with L_g / L_c startup delays on scale-up
        if new_g != target_g:
            scaling_actions += 1
            if new_g < ready_g:
                ready_g = max(1, new_g)
                pending_g_timers = []
            else:
                needed = new_g - (ready_g + len(pending_g_timers))
                for _ in range(max(0, needed)):
                    pending_g_timers.append(spec.l_g_sec)
                if needed < 0:
                    pending_g_timers = pending_g_timers[: max(0, new_g - ready_g)]
            target_g = new_g

        if new_c != target_c:
            scaling_actions += 1
            if new_c < ready_c:
                ready_c = max(1, new_c)
                pending_c_timers = []
            else:
                needed = new_c - (ready_c + len(pending_c_timers))
                for _ in range(max(0, needed)):
                    pending_c_timers.append(spec.l_c_sec)
                if needed < 0:
                    pending_c_timers = pending_c_timers[: max(0, new_c - ready_c)]
            target_c = new_c

        # Execute 1-second CPU -> GPU pipeline step
        cap_c = spec.mu_c * ready_c
        cap_g = spec.mu_g(ready_g)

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
        cpu_service_ms = 5.3 * (1.0 - p_hr) + 35.7 * p_hr
        gpu_service_ms = spec.gpu_inf_ms_table[min(ready_g, len(spec.gpu_inf_ms_table) - 1)]
        rho_c = min(0.99, cpu_demand / max(cap_c, 1e-6))
        rho_g = min(0.99, gpu_demand / max(cap_g, 1e-6))
        # M/G/1-style tail + queue drain contribution
        queue_ms = ((q_cpu / max(cap_c, 1e-6)) + (q_gpu / max(cap_g, 1e-6))) * 1000.0
        util_infl_ms = (rho_c / max(1.0 - rho_c, 0.08)) * 8.0 + (rho_g / max(1.0 - rho_g, 0.08)) * 14.0
        p99_ms = cpu_service_ms + gpu_service_ms + 14.0 + queue_ms + util_infl_ms

        step_p99_latencies.append(p99_ms)
        step_throughputs.append(gpu_done)
        total_reqs += w_gpu
        if p99_ms > spec.slo_ms:
            # Estimate violated fraction proportionally to how far p99 exceeds SLO
            frac = min(1.0, max(0.05, (p99_ms - spec.slo_ms) / max(p99_ms, 1.0)))
            slo_viol_reqs += w_gpu * frac

        total_energy_j += spec.expected_power_w(ready_g, ready_c, gpu_done)
        alloc_g = ready_g + len(pending_g_timers)
        total_mem_gb_s += alloc_g * spec.m_model_gb + spec.m_runtime_gb
        total_cpu_core_s += ready_c * min(1.0, max(0.15, cpu_demand / max(cap_c, 1e-6)))

    return {
        "policy": policy_name,
        "slo_violation_rate": round(slo_viol_reqs / max(total_reqs, 1.0), 4),
        "p99_latency_ms": round(_percentile(step_p99_latencies, 99), 2),
        "mean_p99_ms": round(float(np.mean(step_p99_latencies)), 2),
        "gpu_energy_j_per_req": round(total_energy_j / max(total_reqs, 1.0), 4),
        "gpu_mem_gb_s": round(total_mem_gb_s, 2),
        "cpu_core_s": round(total_cpu_core_s, 2),
        "scaling_actions": scaling_actions,
        "mean_throughput_rps": round(float(np.mean(step_throughputs)), 2),
    }


def run_policy_comparison(trace_paths: dict[str, str], out_csv: str):
    spec = ClusterSpec()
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
            eval_rows.append(r_copy)

        for pol in policies:
            res = simulate_trace(spec, eval_rows, preds_slow, preds_fast, pol)
            res["trace"] = trace_name
            all_results.append(res)
            print(
                f"{trace_name:10s} | {pol:20s} | viol={res['slo_violation_rate']:.4f} | "
                f"p99={res['p99_latency_ms']:7.2f} ms | E={res['gpu_energy_j_per_req']:.4f} J/req | "
                f"mem_s={res['gpu_mem_gb_s']:6.1f} | cpu_s={res['cpu_core_s']:6.1f} | actions={res['scaling_actions']}"
            )

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    fieldnames = [
        "trace",
        "policy",
        "slo_violation_rate",
        "p99_latency_ms",
        "mean_p99_ms",
        "gpu_energy_j_per_req",
        "gpu_mem_gb_s",
        "cpu_core_s",
        "scaling_actions",
        "mean_throughput_rps",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    return all_results


if __name__ == "__main__":
    traces = {
        k: os.path.join(ROOT_DIR, "data", "workloads", f"{k}_trace.csv")
        for k in ("azure_like", "burst", "ramp")
    }
    run_policy_comparison(traces, os.path.join(ROOT_DIR, "results", "policy_comparison.csv"))
