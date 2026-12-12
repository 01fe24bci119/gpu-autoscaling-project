"""Validate simulator accuracy against a live 2-stage CPU+GPU testbed replay."""

import csv
import os
import statistics
import subprocess
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from autoscaling.controller import ClusterSpec
from autoscaling.simulator import simulate_trace
from workload.benchmark_api import build_multipart_body, ensure_sample_image, percentile, send_one_request, wait_for_health
from workload.trace_replay import replay_trace


def main():
    trace_csv = os.path.join(ROOT_DIR, "data", "workloads", "azure_like_trace.csv")
    live_csv = os.path.join(ROOT_DIR, "results", "live_trace_replay.csv")
    tel_csv = os.path.join(ROOT_DIR, "results", "live_trace_telemetry.csv")
    out_csv = os.path.join(ROOT_DIR, "results", "simulator_vs_testbed.csv")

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

        # Warm up HTTP keep-alive pool and 1920x1080 decode path before timed trace
        for name, w, h in [("sample_447.jpg", 447, 447), ("sample_1920.jpg", 1920, 1080)]:
            b, ct = build_multipart_body(ensure_sample_image(os.path.join(ROOT_DIR, "data", name), w, h), name)
            send_one_request(0, "http://127.0.0.1:8031/predict", b, ct, True)

        max_seconds = 15
        rate_scale = 0.75
        live_rows = replay_trace(
            trace_csv=trace_csv,
            url="http://127.0.0.1:8031/predict",
            out_csv=live_csv,
            telemetry_csv=tel_csv,
            max_seconds=max_seconds,
            rate_scale=rate_scale,
            slo_ms=150.0,
            max_workers=12,
            server_pid=gpu_proc.pid,
        )

        with open(trace_csv, "r", newline="") as f:
            raw_trace = list(csv.DictReader(f))[:max_seconds]
        scaled_trace = []
        for idx, r in enumerate(raw_trace):
            rps = max(1, int(round(float(r["rps"]) * rate_scale)))
            p_hr = float(r["p_highres"])
            scaled_trace.append({
                "t_sec": idx,
                "rps": rps,
                "p_highres": p_hr,
                "w_cpu_units": rps * ((1.0 - p_hr) + p_hr * 6.8),
                "w_gpu_units": float(rps),
            })

        spec = ClusterSpec()
        sim_res = simulate_trace(
            spec, scaled_trace, {}, {}, policy_name="Fixed(1,1)", fixed_gc=(1, 1)
        )

        live_p99 = percentile([float(r["p99_ms"]) for r in live_rows], 99)
        live_mean_p99 = statistics.mean(float(r["p99_ms"]) for r in live_rows)
        live_rps = statistics.mean(float(r["achieved_rps"]) for r in live_rows)
        live_viol = statistics.mean(float(r["slo_violation_rate"]) for r in live_rows)

        comparison = [
            {
                "source": "live_testbed",
                "mean_throughput_rps": round(live_rps, 2),
                "mean_p99_ms": round(live_mean_p99, 2),
                "p99_latency_ms": round(live_p99, 2),
                "slo_violation_rate": round(live_viol, 4),
            },
            {
                "source": "simulator",
                "mean_throughput_rps": sim_res["mean_throughput_rps"],
                "mean_p99_ms": sim_res["mean_p99_ms"],
                "p99_latency_ms": sim_res["p99_latency_ms"],
                "slo_violation_rate": sim_res["slo_violation_rate"],
            },
        ]
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(comparison[0].keys()))
            w.writeheader()
            w.writerows(comparison)

        print("Testbed vs Simulator:", comparison)
    finally:
        cpu_proc.terminate()
        gpu_proc.terminate()
        cpu_proc.wait()
        gpu_proc.wait()


if __name__ == "__main__":
    main()
