"""Replay a workload trace against live split CPU+GPU inference services."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import os
import statistics
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from monitoring.telemetry import TelemetryCollector
from workload.benchmark_api import build_multipart_body, ensure_sample_image, percentile, send_one_request


def replay_trace(
    trace_csv: str,
    url: str,
    out_csv: str,
    telemetry_csv: str,
    max_seconds: int = 30,
    rate_scale: float = 1.0,
    slo_ms: float = 150.0,
    max_workers: int = 16,
    server_pid: int | None = None,
    baseline_cpu_ms: float = 2.713,
):
    img_447 = ensure_sample_image(os.path.join(ROOT_DIR, "data", "sample_447.jpg"), 447, 447)
    img_1080 = ensure_sample_image(os.path.join(ROOT_DIR, "data", "sample_1920.jpg"), 1920, 1080)
    body_447, ct_447 = build_multipart_body(img_447, "sample_447.jpg")
    body_1080, ct_1080 = build_multipart_body(img_1080, "sample_1920.jpg")

    with open(trace_csv, "r", newline="") as f:
        trace_rows = list(csv.DictReader(f))[:max_seconds]

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    telemetry = TelemetryCollector(output_csv=telemetry_csv, interval_ms=250, pid=server_pid)
    telemetry.start()
    time.sleep(0.3)

    window_rows = []
    req_counter = 0
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for bin_row in trace_rows:
                t_sec = int(bin_row["t_sec"])
                n_reqs = max(1, int(round(float(bin_row["rps"]) * rate_scale)))
                p_hr = float(bin_row["p_highres"])
                n_hr = int(round(n_reqs * p_hr))

                win_start = time.perf_counter()
                futures = []
                spacing = 1.0 / max(n_reqs, 1)
                for k in range(n_reqs):
                    req_counter += 1
                    use_hr = k < n_hr
                    b, ct = (body_1080, ct_1080) if use_hr else (body_447, ct_447)
                    target_t = win_start + k * spacing
                    now = time.perf_counter()
                    if target_t > now:
                        time.sleep(target_t - now)
                    futures.append(pool.submit(send_one_request, req_counter, url, b, ct, True))

                latencies = []
                gpu_times = []
                cpu_times = []
                errors = 0
                for fut in as_completed(futures):
                    try:
                        res = fut.result()
                    except Exception:
                        errors += 1
                        continue
                    latencies.append(float(res["client_ms"]))
                    if res["inference_gpu_ms"] != "":
                        gpu_times.append(float(res["inference_gpu_ms"]))
                    if res["decode_ms"] != "" and res["preprocessing_ms"] != "":
                        cpu_times.append(float(res["decode_ms"]) + float(res["preprocessing_ms"]))

                elapsed = time.perf_counter() - win_start
                if elapsed < 1.0:
                    time.sleep(1.0 - elapsed)
                actual_win_s = time.perf_counter() - win_start

                p99 = percentile(latencies, 99) if latencies else slo_ms
                viol_rate = (sum(1 for x in latencies if x > slo_ms) + errors) / max(len(latencies) + errors, 1)
                w_cpu_obs = sum(max(1.0, c_ms / max(baseline_cpu_ms, 0.1)) for c_ms in cpu_times) if cpu_times else float(len(latencies))
                window_rows.append({
                    "t_sec": t_sec,
                    "target_rps": n_reqs,
                    "p_highres": p_hr,
                    "completed": len(latencies),
                    "errors": errors,
                    "achieved_rps": round(len(latencies) / actual_win_s, 2),
                    "w_cpu_units": round(w_cpu_obs, 3),
                    "w_gpu_units": float(len(latencies)),
                    "cpu_ms_mean": round(statistics.mean(cpu_times), 3) if cpu_times else "",
                    "p50_ms": round(statistics.median(latencies), 3) if latencies else "",
                    "p95_ms": round(percentile(latencies, 95), 3) if latencies else "",
                    "p99_ms": round(p99, 3),
                    "slo_violation_rate": round(viol_rate, 4),
                    "gpu_inf_mean_ms": round(statistics.mean(gpu_times), 3) if gpu_times else "",
                })
    finally:
        time.sleep(0.25)
        telemetry.stop()

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(window_rows[0].keys()))
        writer.writeheader()
        writer.writerows(window_rows)
    return window_rows


def main():
    parser = argparse.ArgumentParser(description="Replay workload trace against live inference API.")
    parser.add_argument("--trace", default=os.path.join(ROOT_DIR, "data", "workloads", "azure_like_trace.csv"))
    parser.add_argument("--url", default="http://127.0.0.1:8011/predict")
    parser.add_argument("--out", default=os.path.join(ROOT_DIR, "results", "live_trace_replay.csv"))
    parser.add_argument("--telemetry", default=os.path.join(ROOT_DIR, "results", "live_trace_telemetry.csv"))
    parser.add_argument("--max-seconds", type=int, default=20)
    parser.add_argument("--rate-scale", type=float, default=0.5)
    parser.add_argument("--slo-ms", type=float, default=150.0)
    args = parser.parse_args()

    rows = replay_trace(
        args.trace, args.url, args.out, args.telemetry, args.max_seconds, args.rate_scale, args.slo_ms
    )
    print(f"Replayed {len(rows)}s -> {args.out}")


if __name__ == "__main__":
    main()
