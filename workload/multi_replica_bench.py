"""Measure saturating GPU throughput mu_g(g) for g co-located GPU model-server replicas."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import os
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from monitoring.telemetry import TelemetryCollector
from workload.benchmark_api import build_tensor_payload, percentile, send_one_request, wait_for_health


def run_for_replicas(
    g: int,
    requests: int,
    concurrency: int,
    base_port: int,
    results_dir: str,
    warmup_per_replica: int = 10,
):
    procs = []
    urls = []
    try:
        startup_t0 = time.perf_counter()
        for idx in range(g):
            port = base_port + idx
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "inference.gpu_server_api:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--log-level",
                    "warning",
                ],
                cwd=ROOT_DIR,
            )
            procs.append(proc)
            urls.append(f"http://127.0.0.1:{port}/infer")

        for idx in range(g):
            wait_for_health(f"http://127.0.0.1:{base_port + idx}", timeout_s=90.0)
        startup_s = time.perf_counter() - startup_t0

        body, content_type = build_tensor_payload()
        for url in urls:
            for _ in range(warmup_per_replica):
                send_one_request(0, url, body, content_type)

        tel_csv = os.path.join(results_dir, f"multi_gpu_g{g}_telemetry.csv")
        telemetry = TelemetryCollector(output_csv=tel_csv, interval_ms=200)
        telemetry.start()
        time.sleep(0.35)

        rows = []
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(
                    send_one_request,
                    i,
                    urls[(i - 1) % g],
                    body,
                    content_type,
                )
                for i in range(1, requests + 1)
            ]
            for fut in as_completed(futures):
                rows.append(fut.result())
        wall_s = time.perf_counter() - t0
        time.sleep(0.35)
        telemetry.stop()

        rows.sort(key=lambda r: r["request_id"])
        req_csv = os.path.join(results_dir, f"multi_gpu_g{g}_requests.csv")
        with open(req_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        client_lat = [float(r["client_ms"]) for r in rows]
        gpu_inf = [float(r["inference_gpu_ms"]) for r in rows if r["inference_gpu_ms"] != ""]
        gpu_utils = [r["gpu_util_pct"] for r in telemetry.rows if isinstance(r["gpu_util_pct"], float)]
        gpu_mems = [r["gpu_mem_used_mb"] for r in telemetry.rows if isinstance(r["gpu_mem_used_mb"], float)]
        gpu_powers = [r["gpu_power_w"] for r in telemetry.rows if isinstance(r["gpu_power_w"], float)]
        gpu_temps = [r.get("gpu_temp_c") for r in telemetry.rows if isinstance(r.get("gpu_temp_c"), float)]
        sys_cpus = [r["sys_cpu_pct"] for r in telemetry.rows if isinstance(r["sys_cpu_pct"], float)]

        power_mean = statistics.mean(gpu_powers) if gpu_powers else 0.0
        summary = {
            "replicas_g": g,
            "requests": requests,
            "concurrency": concurrency,
            "startup_s": round(startup_s, 3),
            "wall_s": round(wall_s, 3),
            "mu_g_rps": round(len(rows) / wall_s, 2),
            "client_mean_ms": round(statistics.mean(client_lat), 3),
            "client_p50_ms": round(statistics.median(client_lat), 3),
            "client_p95_ms": round(percentile(client_lat, 95), 3),
            "client_p99_ms": round(percentile(client_lat, 99), 3),
            "inference_gpu_mean_ms": round(statistics.mean(gpu_inf), 3) if gpu_inf else "",
            "inference_gpu_p99_ms": round(percentile(gpu_inf, 99), 3) if gpu_inf else "",
            "gpu_util_mean_pct": round(statistics.mean(gpu_utils), 2) if gpu_utils else "",
            "gpu_util_max_pct": round(max(gpu_utils), 2) if gpu_utils else "",
            "gpu_mem_max_mb": round(max(gpu_mems), 2) if gpu_mems else "",
            "gpu_power_mean_w": round(power_mean, 3),
            "gpu_temp_mean_c": round(statistics.mean(gpu_temps), 2) if gpu_temps else "",
            "gpu_temp_max_c": round(max(gpu_temps), 2) if gpu_temps else "",
            "sys_cpu_mean_pct": round(statistics.mean(sys_cpus), 2) if sys_cpus else "",
            "gpu_energy_j_per_req": round((power_mean * wall_s) / len(rows), 4),
        }
        print(
            f"g={g} | conc={concurrency} | startup={summary['startup_s']}s | mu_g={summary['mu_g_rps']} req/s | "
            f"p50={summary['client_p50_ms']} ms | p99={summary['client_p99_ms']} ms | "
            f"inf_gpu={summary['inference_gpu_mean_ms']} ms | VRAM={summary['gpu_mem_max_mb']} MB | "
            f"temp={summary['gpu_temp_mean_c']} C | energy={summary['gpu_energy_j_per_req']} J/req"
        )
        return summary
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description="Measure shared-GPU throughput curve mu_g(g).")
    parser.add_argument("--max-g", type=int, default=3, help="Max co-located GPU replicas to test")
    parser.add_argument("--requests", type=int, default=90, help="Total requests per g value (when --requests-per-replica is unset)")
    parser.add_argument("--requests-per-replica", type=int, default=None, help="Measured requests per replica (total = g * requests_per_replica)")
    parser.add_argument("--warmup-per-replica", type=int, default=10, help="Warmup requests sent to each replica")
    parser.add_argument("--conc-per-replica", type=int, default=4, help="Concurrent clients per replica")
    parser.add_argument("--base-port", type=int, default=8021)
    parser.add_argument("--results-dir", default=os.path.join(ROOT_DIR, "results"))
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    summaries = []
    for g in range(1, args.max_g + 1):
        conc = max(4, g * args.conc_per_replica)
        reqs = g * args.requests_per_replica if args.requests_per_replica is not None else args.requests
        summaries.append(
            run_for_replicas(
                g,
                reqs,
                conc,
                args.base_port,
                args.results_dir,
                warmup_per_replica=args.warmup_per_replica,
            )
        )

    out_csv = os.path.join(args.results_dir, "multi_replica_gpu_curve.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
