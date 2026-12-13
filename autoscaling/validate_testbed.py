"""Validate simulator numerical accuracy against a live 2-stage CPU+GPU testbed replay."""

import argparse
import csv
import math
import os
import statistics
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from autoscaling.controller import ClusterSpec
from autoscaling.simulator import simulate_trace
from workload.benchmark_api import build_multipart_body, ensure_sample_image, percentile, send_one_request, wait_for_health
from workload.trace_replay import replay_trace


def main():
    parser = argparse.ArgumentParser(description="Numerical simulator-vs-testbed validation.")
    parser.add_argument("--profile", choices=["rtx2050", "rtx5060ti"], default="rtx5060ti")
    parser.add_argument("--trace", default=os.path.join(ROOT_DIR, "results", "rtx5060ti", "workloads", "azure_like_trace.csv"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "results", "rtx5060ti"))
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--rate-scale", type=float, default=0.85)
    parser.add_argument("--max-workers", type=int, default=24)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    live_csv = os.path.join(args.out_dir, "live_testbed_val.csv")
    tel_csv = os.path.join(args.out_dir, "live_testbed_val_telemetry.csv")
    out_csv = os.path.join(args.out_dir, "simulator_vs_testbed.csv")
    per_sec_csv = os.path.join(args.out_dir, "simulator_vs_testbed_per_sec.csv")
    err_csv = os.path.join(args.out_dir, "simulator_vs_testbed_errors.csv")

    gpu_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "inference.gpu_server_api:app", "--host", "127.0.0.1", "--port", "8032", "--log-level", "warning"],
        cwd=ROOT_DIR,
    )
    cpu_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "inference.cpu_preprocess_api:app", "--host", "127.0.0.1", "--port", "8031", "--log-level", "warning"],
        cwd=ROOT_DIR,
        env={**os.environ, "GPU_SERVER_URL": "http://127.0.0.1:8032/infer"},
    )
    try:
        wait_for_health("http://127.0.0.1:8032", timeout_s=60.0)
        wait_for_health("http://127.0.0.1:8031", timeout_s=60.0)

        for name, w, h in [("sample_447.jpg", 447, 447), ("sample_1920.jpg", 1920, 1080)]:
            b, ct = build_multipart_body(ensure_sample_image(os.path.join(ROOT_DIR, "data", name), w, h), name)
            for _ in range(4):
                send_one_request(0, "http://127.0.0.1:8031/predict", b, ct, True)

        spec = ClusterSpec.rtx5060ti() if args.profile == "rtx5060ti" else ClusterSpec()
        hr_mult = spec.cpu_highres_ms / max(spec.cpu_lowres_ms, 0.1)

        live_rows = replay_trace(
            trace_csv=args.trace,
            url="http://127.0.0.1:8031/predict",
            out_csv=live_csv,
            telemetry_csv=tel_csv,
            max_seconds=args.seconds,
            rate_scale=args.rate_scale,
            slo_ms=spec.slo_ms,
            max_workers=args.max_workers,
            server_pid=gpu_proc.pid,
            baseline_cpu_ms=spec.cpu_lowres_ms,
        )

        with open(args.trace, "r", newline="") as f:
            raw_trace = list(csv.DictReader(f))[: args.seconds]
        scaled_trace = []
        for idx, r in enumerate(raw_trace):
            rps = max(1, int(round(float(r["rps"]) * args.rate_scale)))
            p_hr = float(r["p_highres"])
            scaled_trace.append({
                "t_sec": idx,
                "rps": rps,
                "p_highres": p_hr,
                "w_cpu_units": rps * ((1.0 - p_hr) + p_hr * hr_mult),
                "w_gpu_units": float(rps),
            })

        sim_res = simulate_trace(
            spec, scaled_trace, {}, {}, policy_name="Fixed(1,1)", fixed_gc=(1, 1), return_series=True
        )
        per_step = sim_res["per_step"]

        with open(tel_csv, "r", newline="") as f:
            tel_rows = list(csv.DictReader(f))
        powers = [float(t["gpu_power_w"]) for t in tel_rows if t.get("gpu_power_w", "") != ""]
        live_power_mean = statistics.mean(powers) if powers else 0.0
        live_total_reqs = sum(int(r["completed"]) for r in live_rows)
        live_energy_j_per_req = (live_power_mean * args.seconds) / max(live_total_reqs, 1)

        live_p99 = percentile([float(r["p99_ms"]) for r in live_rows], 99)
        live_mean_p99 = statistics.mean(float(r["p99_ms"]) for r in live_rows)
        live_rps = statistics.mean(float(r["achieved_rps"]) for r in live_rows)
        live_viol = statistics.mean(float(r["slo_violation_rate"]) for r in live_rows)

        aligned_rows = []
        rps_errs, rps_pct_errs, p99_errs, p99_sq_errs = [], [], [], []
        for lr, sr in zip(live_rows, per_step):
            l_rps = float(lr["achieved_rps"])
            s_rps = float(sr["sim_rps"])
            l_p99 = float(lr["p99_ms"])
            s_p99 = float(sr["sim_p99_ms"])
            rps_errs.append(abs(l_rps - s_rps))
            rps_pct_errs.append(abs(l_rps - s_rps) / max(l_rps, 1e-6) * 100.0)
            p99_errs.append(abs(l_p99 - s_p99))
            p99_sq_errs.append((l_p99 - s_p99) ** 2)
            aligned_rows.append({
                "t_sec": sr["t_sec"],
                "live_rps": round(l_rps, 2),
                "sim_rps": round(s_rps, 2),
                "abs_err_rps": round(abs(l_rps - s_rps), 2),
                "live_p99_ms": round(l_p99, 2),
                "sim_p99_ms": round(s_p99, 2),
                "abs_err_p99_ms": round(abs(l_p99 - s_p99), 2),
                "sim_power_w": sr["sim_power_w"],
            })

        with open(per_sec_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(aligned_rows[0].keys()))
            w.writeheader()
            w.writerows(aligned_rows)

        comparison = [
            {
                "source": f"{args.profile}_live_testbed",
                "seconds": args.seconds,
                "mean_throughput_rps": round(live_rps, 2),
                "mean_p99_ms": round(live_mean_p99, 2),
                "p99_latency_ms": round(live_p99, 2),
                "slo_violation_rate": round(live_viol, 4),
                "gpu_energy_j_per_req": round(live_energy_j_per_req, 4),
            },
            {
                "source": f"{args.profile}_simulator",
                "seconds": args.seconds,
                "mean_throughput_rps": sim_res["mean_throughput_rps"],
                "mean_p99_ms": sim_res["mean_p99_ms"],
                "p99_latency_ms": sim_res["p99_latency_ms"],
                "slo_violation_rate": sim_res["slo_violation_rate"],
                "gpu_energy_j_per_req": sim_res["gpu_energy_j_per_req"],
            },
        ]
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(comparison[0].keys()))
            w.writeheader()
            w.writerows(comparison)

        err_summary = [{
            "profile": args.profile,
            "seconds": args.seconds,
            "throughput_mae_rps": round(statistics.mean(rps_errs), 3),
            "throughput_mape_pct": round(statistics.mean(rps_pct_errs), 3),
            "mean_throughput_rel_err_pct": round(abs(live_rps - sim_res["mean_throughput_rps"]) / max(live_rps, 1e-6) * 100.0, 3),
            "p99_mae_ms": round(statistics.mean(p99_errs), 2),
            "p99_medae_ms": round(statistics.median(p99_errs), 2),
            "p99_rmse_ms": round(math.sqrt(statistics.mean(p99_sq_errs)), 2),
            "mean_p99_bias_ms": round(sim_res["mean_p99_ms"] - live_mean_p99, 2),
            "slo_viol_abs_err": round(abs(live_viol - sim_res["slo_violation_rate"]), 4),
            "energy_live_j_per_req": round(live_energy_j_per_req, 4),
            "energy_sim_j_per_req": sim_res["gpu_energy_j_per_req"],
            "energy_rel_err_pct": round(abs(live_energy_j_per_req - sim_res["gpu_energy_j_per_req"]) / max(live_energy_j_per_req, 1e-6) * 100.0, 2),
        }]
        with open(err_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(err_summary[0].keys()))
            w.writeheader()
            w.writerows(err_summary)

        print("Testbed vs Simulator:", comparison)
        print("Numerical Errors:", err_summary[0])
    finally:
        cpu_proc.terminate()
        gpu_proc.terminate()
        cpu_proc.wait()
        gpu_proc.wait()


if __name__ == "__main__":
    main()
