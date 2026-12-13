"""Systematic RQ1 (joint calibration) and RQ3 (per-resource adaptive uncertainty) validation suite."""

import argparse
import csv
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from autoscaling.controller import ClusterSpec
from autoscaling.simulator import simulate_trace
from prediction.forecaster import JointConformalForecaster, load_trace_arrays


def _summarize_preds(preds: list[dict], use_uncal: bool = False):
    act_c = np.array([p["actual_cpu"] for p in preds], dtype=np.float64)
    act_g = np.array([p["actual_gpu"] for p in preds], dtype=np.float64)
    pt_c = np.array([p["point_cpu"] for p in preds], dtype=np.float64)
    pt_g = np.array([p["point_gpu"] for p in preds], dtype=np.float64)
    up_c = np.array([p["uncal_up_cpu"] if use_uncal else p["upper_cpu"] for p in preds], dtype=np.float64)
    up_g = np.array([p["uncal_up_gpu"] if use_uncal else p["upper_gpu"] for p in preds], dtype=np.float64)

    cpu_cov = float(np.mean(act_c <= up_c))
    gpu_cov = float(np.mean(act_g <= up_g))
    joint_cov = float(np.mean((act_c <= up_c) & (act_g <= up_g)))
    w_c = float(np.mean(np.maximum(0.0, up_c - pt_c)))
    w_g = float(np.mean(np.maximum(0.0, up_g - pt_g)))
    return cpu_cov, gpu_cov, joint_cov, w_c, w_g


def run_rq1_validation(traces: dict[str, str], out_csv: str, horizon: int = 3):
    """Evaluate empirical vs. nominal coverage across epsilons and compare Joint vs. Marginal conformal."""
    rows = []
    for trace_name, path in traces.items():
        w_cpu, w_gpu, p_hr, _ = load_trace_arrays(path)
        mid = len(w_cpu) // 2
        for eps in (0.20, 0.10, 0.05, 0.01):
            fc = JointConformalForecaster(horizon=horizon, lag=10, epsilon=eps).fit(w_cpu[:mid], w_gpu[:mid], p_hr[:mid])
            variants = [
                ("Uncalibrated", dict(adaptive=False, joint_calib=True), True),
                ("IndependentMarginal", dict(adaptive=False, joint_calib=False), False),
                ("JointStaticConformal", dict(adaptive=False, joint_calib=True), False),
                ("JointAdaptiveRQ3", dict(adaptive=True, per_resource=True), False),
            ]
            for method_name, kw, use_uncal in variants:
                preds = fc.predict_series(w_cpu[mid:], w_gpu[mid:], p_hr[mid:], **kw)
                c_cov, g_cov, j_cov, wc, wg = _summarize_preds(preds, use_uncal=use_uncal)
                rows.append({
                    "trace": trace_name,
                    "horizon_s": horizon,
                    "epsilon": eps,
                    "target_coverage": round(1.0 - eps, 2),
                    "method": method_name,
                    "cpu_coverage": round(c_cov, 4),
                    "gpu_coverage": round(g_cov, 4),
                    "joint_coverage": round(j_cov, 4),
                    "coverage_gap": round(j_cov - (1.0 - eps), 4),
                    "mean_width_cpu": round(wc, 2),
                    "mean_width_gpu": round(wg, 2),
                })

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_rq3_ablation(traces: dict[str, str], out_csv: str, spec: ClusterSpec):
    """Compare Static, ScalarACI, SharedBurstPID, and PerResourceAdaptiveRQ3 on forecast & downstream scaling."""
    variants = [
        ("StaticConformal", dict(adaptive=False, per_resource=False, aci_only=False)),
        ("ScalarACI", dict(adaptive=True, per_resource=False, aci_only=True)),
        ("SharedBurstPID", dict(adaptive=True, per_resource=False, aci_only=False)),
        ("PerResourceAdaptiveRQ3", dict(adaptive=True, per_resource=True, aci_only=False)),
    ]
    rows = []
    for trace_name, path in traces.items():
        w_cpu, w_gpu, p_hr, raw_rows = load_trace_arrays(path)
        mid = len(w_cpu) // 2
        reg_by_t = {i: raw_rows[mid + i]["regime"] for i in range(len(raw_rows) - mid)}

        eval_rows = []
        for idx, r in enumerate(raw_rows[mid:]):
            r_copy = dict(r)
            r_copy["t_sec"] = idx
            eval_rows.append(r_copy)

        fc_slow = JointConformalForecaster(horizon=spec.l_g_sec, lag=10, epsilon=0.05).fit(w_cpu[:mid], w_gpu[:mid], p_hr[:mid])
        fc_fast = JointConformalForecaster(horizon=spec.l_c_sec, lag=10, epsilon=0.05).fit(w_cpu[:mid], w_gpu[:mid], p_hr[:mid])

        for mode_name, kw in variants:
            preds_slow_list = fc_slow.predict_series(w_cpu[mid:], w_gpu[mid:], p_hr[mid:], **kw)
            preds_fast_list = fc_fast.predict_series(w_cpu[mid:], w_gpu[mid:], p_hr[mid:], **kw)
            preds_slow = {p["target_t"]: p for p in preds_slow_list}
            preds_fast = {p["target_t"]: p for p in preds_fast_list}

            c_cov, g_cov, j_cov, wc, wg = _summarize_preds(preds_slow_list)
            stress_sub = [p for p in preds_slow_list if reg_by_t.get(p["target_t"]) in ("burst", "shift")]
            stress_cov = float(np.mean([p["joint_covered"] for p in stress_sub])) if stress_sub else j_cov
            mean_alpha = float(np.mean([p["alpha_eff"] for p in preds_slow_list]))

            sim_res = simulate_trace(spec, eval_rows, preds_slow, preds_fast, "TwoTimescaleJoint")
            rows.append({
                "trace": trace_name,
                "adaptation_mode": mode_name,
                "overall_joint_cov": round(j_cov, 4),
                "stress_regime_cov": round(stress_cov, 4),
                "cpu_cov": round(c_cov, 4),
                "gpu_cov": round(g_cov, 4),
                "mean_width_cpu": round(wc, 2),
                "mean_width_gpu": round(wg, 2),
                "mean_alpha_eff": round(mean_alpha, 4),
                "sim_slo_viol_rate": sim_res["slo_violation_rate"],
                "sim_p99_ms": sim_res["p99_latency_ms"],
                "sim_mean_g": sim_res["mean_g"],
                "sim_mean_c": sim_res["mean_c"],
                "sim_energy_j_per_req": sim_res["gpu_energy_j_per_req"],
            })

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_rq1_multiseed_validation(traces: dict[str, str], out_csv: str, horizon: int = 3, seeds=(42, 43, 44, 45, 46)):
    """Evaluate 5-seed mean +/- std joint coverage at 95% and 99% targets and during burst/shift regimes."""
    rows = []
    for trace_name, path in traces.items():
        w_cpu, w_gpu, p_hr, raw_rows = load_trace_arrays(path)
        mid = len(w_cpu) // 2
        reg_by_t = {i: raw_rows[mid + i]["regime"] for i in range(len(raw_rows) - mid)}
        for eps in (0.05, 0.01):
            for method_name, kw, use_uncal in [
                ("Uncalibrated", dict(adaptive=False, joint_calib=True), True),
                ("JointStaticConformal", dict(adaptive=False, joint_calib=True), False),
                ("JointAdaptiveRQ3", dict(adaptive=True, per_resource=True), False),
            ]:
                j_covs, stress_covs, w_cs, w_gs = [], [], [], []
                for sd in seeds:
                    fc = JointConformalForecaster(horizon=horizon, lag=10, epsilon=eps, seed=sd).fit(
                        w_cpu[:mid], w_gpu[:mid], p_hr[:mid]
                    )
                    preds = fc.predict_series(w_cpu[mid:], w_gpu[mid:], p_hr[mid:], **kw)
                    _, _, j_cov, wc, wg = _summarize_preds(preds, use_uncal=use_uncal)
                    stress_sub = [p for p in preds if reg_by_t.get(p["target_t"]) in ("burst", "shift")]
                    if stress_sub:
                        if use_uncal:
                            s_cov = float(
                                np.mean(
                                    [
                                        (p["actual_cpu"] <= p["uncal_up_cpu"]) and (p["actual_gpu"] <= p["uncal_up_gpu"])
                                        for p in stress_sub
                                    ]
                                )
                            )
                        else:
                            s_cov = float(np.mean([p["joint_covered"] for p in stress_sub]))
                    else:
                        s_cov = j_cov
                    j_covs.append(j_cov)
                    stress_covs.append(s_cov)
                    w_cs.append(wc)
                    w_gs.append(wg)
                rows.append({
                    "trace": trace_name,
                    "horizon_s": horizon,
                    "target_coverage": round(1.0 - eps, 2),
                    "method": method_name,
                    "seeds": len(seeds),
                    "joint_cov_mean": round(float(np.mean(j_covs)), 4),
                    "joint_cov_std": round(float(np.std(j_covs)), 4),
                    "stress_cov_mean": round(float(np.mean(stress_covs)), 4),
                    "stress_cov_std": round(float(np.std(stress_covs)), 4),
                    "mean_width_cpu": round(float(np.mean(w_cs)), 2),
                    "mean_width_gpu": round(float(np.mean(w_gs)), 2),
                })

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Run RQ1 & RQ3 forecaster validation.")
    parser.add_argument("--workloads-dir", default=os.path.join(ROOT_DIR, "results", "rtx5060ti", "workloads"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results", "rtx5060ti"))
    args = parser.parse_args()

    traces = {
        k: os.path.join(args.workloads_dir, f"{k}_trace.csv")
        for k in ("azure_like", "azure_real", "burst", "ramp")
        if os.path.isfile(os.path.join(args.workloads_dir, f"{k}_trace.csv"))
    }
    rq1 = run_rq1_validation(traces, os.path.join(args.out_dir, "rq1_calibration_validation.csv"), horizon=3)
    print("=== RQ1 SUMMARY (eps=0.05) ===")
    for r in rq1:
        if r["epsilon"] == 0.05:
            print(r)

    rq3 = run_rq3_ablation(traces, os.path.join(args.out_dir, "rq3_adaptation_ablation.csv"), ClusterSpec.rtx5060ti())
    print("=== RQ3 ABLATION ===")
    for r in rq3:
        print(r)

    ms = run_rq1_multiseed_validation(traces, os.path.join(args.out_dir, "rq1_multiseed_99_burst.csv"), horizon=3)
    print("=== RQ1 5-SEED (95% & 99% + BURST) ===")
    for r in ms:
        if r["target_coverage"] == 0.99 or r["trace"] in ("burst", "ramp"):
            print(r)


if __name__ == "__main__":
    main()
