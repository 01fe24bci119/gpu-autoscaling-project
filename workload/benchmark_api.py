"""HTTP load generator and baseline dataset collector for inference/api.py."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

# Allow running directly from workspace root or workload/
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from monitoring.telemetry import TelemetryCollector


PERF_FIELDS = [
    "decode_ms",
    "preprocessing_ms",
    "sync_before_ms",
    "host_pin_copy_ms",
    "transfer_call_ms",
    "event_start_record_ms",
    "event_end_record_ms",
    "sync_after_ms",
    "transfer_wall_ms",
    "transfer_cuda_event_ms",
    "inference_gpu_ms",
    "inference_wall_ms",
    "total_ms",
]


def ensure_sample_image(path: str, width: int = 447, height: int = 447) -> bytes:
    """Load an image file or generate a deterministic WxH JPEG if none exists."""
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return f.read()

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    rng = np.random.default_rng(42)
    y, x = np.mgrid[0:height, 0:width]
    r = ((x * 255) // width).astype(np.uint8)
    g = ((y * 255) // height).astype(np.uint8)
    b = rng.integers(40, 200, size=(height, width), dtype=np.uint8)
    img = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    data = buf.getvalue()
    with open(path, "wb") as f:
        f.write(data)
    return data


def build_tensor_payload() -> tuple[bytes, str]:
    """Create deterministic float32 (1, 3, 224, 224) payload bytes (602,112 B)."""
    rng = np.random.default_rng(42)
    arr = rng.standard_normal((1, 3, 224, 224), dtype=np.float32)
    return arr.tobytes(), "application/octet-stream"


def build_multipart_body(image_bytes: bytes, filename: str = "sample_447.jpg"):
    boundary = "----GPUAutoscalingBenchmarkBoundary"
    content_type = "image/png" if filename.lower().endswith(".png") else "image/jpeg"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + image_bytes + f"\r\n--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def send_one_request(
    request_id: int,
    url: str,
    body: bytes,
    content_type: str,
    parse_json: bool = True,
):
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read()
        status = resp.status
    client_ms = (time.perf_counter() - t0) * 1000

    perf = {}
    if parse_json:
        payload = json.loads(raw.decode("utf-8"))
        perf = payload.get("performance", {})

    row = {
        "request_id": request_id,
        "status": status,
        "client_ms": round(client_ms, 3),
    }
    for field in PERF_FIELDS:
        val = perf.get(field)
        row[field] = val if val is not None else ""
    return row


def percentile(values, pct: float) -> float:
    ordered = sorted(values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_metric(values):
    if not values:
        return {"mean": "", "median": "", "p95": "", "p99": "", "std": ""}
    return {
        "mean": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
        "p95": round(percentile(values, 95), 3),
        "p99": round(percentile(values, 99), 3),
        "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
    }


def wait_for_health(base_url: str, timeout_s: float = 45.0):
    deadline = time.perf_counter() + timeout_s
    health_url = base_url.rstrip("/") + "/health"
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Server did not respond on {health_url} within {timeout_s}s")


def run_benchmark(args):
    os.makedirs(args.results_dir, exist_ok=True)

    parsed = urllib.parse.urlparse(args.url)
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    port = parsed.port or 8000
    host = parsed.hostname or "127.0.0.1"

    server_proc = None
    server_pid = args.server_pid
    if args.spawn_server:
        server_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "inference.api:app",
                "--host",
                host,
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=ROOT_DIR,
        )
        server_pid = server_proc.pid
        wait_for_health(base_url)

    try:
        if args.payload_mode == "tensor":
            body, content_type = build_tensor_payload()
        else:
            w_str, h_str = args.image_size.lower().split("x")
            image_bytes = ensure_sample_image(args.image, int(w_str), int(h_str))
            body, content_type = build_multipart_body(
                image_bytes, os.path.basename(args.image)
            )
        parse_json = not args.raw_response

        # Optional warmup requests before recording baseline
        for _ in range(args.warmup):
            send_one_request(0, args.url, body, content_type, parse_json=parse_json)

        req_csv = os.path.join(args.results_dir, f"{args.name}_requests.csv")
        tel_csv = os.path.join(args.results_dir, f"{args.name}_telemetry.csv")

        telemetry = TelemetryCollector(
            output_csv=tel_csv, interval_ms=args.telemetry_ms, pid=server_pid
        )
        telemetry.start()
        # Allow nvidia-smi -lms stream to emit initial sample before load starts
        time.sleep(0.35)

        rows = []
        wall_start = time.perf_counter()
        if args.concurrency <= 1:
            for i in range(1, args.requests + 1):
                rows.append(
                    send_one_request(i, args.url, body, content_type, parse_json=parse_json)
                )
        else:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = [
                    pool.submit(
                        send_one_request, i, args.url, body, content_type, parse_json=parse_json
                    )
                    for i in range(1, args.requests + 1)
                ]
                for fut in as_completed(futures):
                    rows.append(fut.result())
            rows.sort(key=lambda r: r["request_id"])

        wall_elapsed_s = time.perf_counter() - wall_start
        time.sleep(0.35)
        telemetry.stop()

        fieldnames = ["request_id", "status", "client_ms"] + PERF_FIELDS
        with open(req_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        throughput_rps = len(rows) / wall_elapsed_s if wall_elapsed_s > 0 else 0.0
        stats_by_metric = {}
        for m in [
            "client_ms",
            "total_ms",
            "decode_ms",
            "preprocessing_ms",
            "host_pin_copy_ms",
            "transfer_call_ms",
            "sync_after_ms",
            "transfer_cuda_event_ms",
            "inference_gpu_ms",
        ]:
            vals = [float(r[m]) for r in rows if r[m] != ""]
            stats_by_metric[m] = summarize_metric(vals)

        gpu_utils = [r["gpu_util_pct"] for r in telemetry.rows if isinstance(r["gpu_util_pct"], float)]
        gpu_mems = [r["gpu_mem_used_mb"] for r in telemetry.rows if isinstance(r["gpu_mem_used_mb"], float)]
        gpu_powers = [r["gpu_power_w"] for r in telemetry.rows if isinstance(r["gpu_power_w"], float)]
        gpu_temps = [r.get("gpu_temp_c") for r in telemetry.rows if isinstance(r.get("gpu_temp_c"), float)]
        sys_cpus = [r["sys_cpu_pct"] for r in telemetry.rows if isinstance(r["sys_cpu_pct"], float)]
        proc_cpus = [r["proc_cpu_pct"] for r in telemetry.rows if isinstance(r["proc_cpu_pct"], float)]
        proc_rss = [r["proc_rss_mb"] for r in telemetry.rows if isinstance(r["proc_rss_mb"], float)]

        gpu_power_mean_w = round(statistics.mean(gpu_powers), 3) if gpu_powers else ""
        gpu_temp_mean_c = round(statistics.mean(gpu_temps), 2) if gpu_temps else ""
        gpu_temp_max_c = round(max(gpu_temps), 2) if gpu_temps else ""
        gpu_energy_j_per_req = (
            round((statistics.mean(gpu_powers) * wall_elapsed_s) / len(rows), 4)
            if gpu_powers and rows
            else ""
        )
        gpu_mem_gb_s = (
            round((statistics.mean(gpu_mems) / 1024.0) * wall_elapsed_s, 4)
            if gpu_mems
            else ""
        )
        cpu_count = os.cpu_count() or 1
        cpu_core_s = (
            round((statistics.mean(proc_cpus) / 100.0) * cpu_count * wall_elapsed_s, 4)
            if proc_cpus
            else ""
        )

        summary_row = {
            "experiment": args.name,
            "requests": args.requests,
            "concurrency": args.concurrency,
            "replicas": 1,
            "wall_s": round(wall_elapsed_s, 3),
            "throughput_rps": round(throughput_rps, 2),
            "client_mean_ms": stats_by_metric["client_ms"]["mean"],
            "client_p50_ms": stats_by_metric["client_ms"]["median"],
            "client_p95_ms": stats_by_metric["client_ms"]["p95"],
            "client_p99_ms": stats_by_metric["client_ms"]["p99"],
            "client_std_ms": stats_by_metric["client_ms"]["std"],
            "total_mean_ms": stats_by_metric["total_ms"]["mean"],
            "total_p95_ms": stats_by_metric["total_ms"]["p95"],
            "total_p99_ms": stats_by_metric["total_ms"]["p99"],
            "transfer_call_mean_ms": stats_by_metric["transfer_call_ms"]["mean"],
            "transfer_call_p95_ms": stats_by_metric["transfer_call_ms"]["p95"],
            "inference_gpu_mean_ms": stats_by_metric["inference_gpu_ms"]["mean"],
            "inference_gpu_p95_ms": stats_by_metric["inference_gpu_ms"]["p95"],
            "inference_gpu_p99_ms": stats_by_metric["inference_gpu_ms"]["p99"],
            "gpu_util_mean_pct": round(statistics.mean(gpu_utils), 2) if gpu_utils else "",
            "gpu_util_max_pct": round(max(gpu_utils), 2) if gpu_utils else "",
            "gpu_mem_max_mb": round(max(gpu_mems), 2) if gpu_mems else "",
            "gpu_power_mean_w": gpu_power_mean_w,
            "gpu_temp_mean_c": gpu_temp_mean_c,
            "gpu_temp_max_c": gpu_temp_max_c,
            "gpu_energy_j_per_req": gpu_energy_j_per_req,
            "gpu_mem_gb_s": gpu_mem_gb_s,
            "sys_cpu_mean_pct": round(statistics.mean(sys_cpus), 2) if sys_cpus else "",
            "proc_cpu_mean_pct": round(statistics.mean(proc_cpus), 2) if proc_cpus else "",
            "cpu_core_s": cpu_core_s,
            "proc_rss_max_mb": round(max(proc_rss), 2) if proc_rss else "",
        }

        summary_csv = os.path.join(args.results_dir, args.summary_csv)
        write_header = not os.path.isfile(summary_csv)
        with open(summary_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(summary_row)

        print(f"\n=== {args.name} (requests={args.requests}, concurrency={args.concurrency}) ===")
        print(f"Wall time: {wall_elapsed_s:.3f} s | Throughput: {throughput_rps:.2f} req/s")
        for m, st in stats_by_metric.items():
            if st["mean"] == "":
                continue
            print(
                f"  {m:24s} mean={st['mean']} ms | median={st['median']} ms | p95={st['p95']} ms | p99={st['p99']} ms | std={st['std']} ms"
            )
        if gpu_utils:
            print(
                f"  GPU: util mean={summary_row['gpu_util_mean_pct']}% max={summary_row['gpu_util_max_pct']}% | VRAM max={summary_row['gpu_mem_max_mb']} MB | power={gpu_power_mean_w} W | energy={gpu_energy_j_per_req} J/req | mem_s={gpu_mem_gb_s} GB-s"
            )
        if sys_cpus:
            print(
                f"  CPU: sys_mean={summary_row['sys_cpu_mean_pct']}% | proc_mean={summary_row['proc_cpu_mean_pct']}% | cpu_core_s={cpu_core_s} | rss_max={summary_row['proc_rss_max_mb']} MB"
            )
        print(f"Saved: {req_csv}, {tel_csv}, {summary_csv}")

    finally:
        if server_proc is not None:
            server_proc.terminate()
            server_proc.wait()


def main():
    parser = argparse.ArgumentParser(description="Benchmark FastAPI GPU inference service.")
    parser.add_argument("--name", default="baseline_10", help="Experiment name prefix for output CSVs")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict", help="Target endpoint URL")
    parser.add_argument("--requests", type=int, default=10, help="Number of measured requests")
    parser.add_argument("--concurrency", type=int, default=1, help="Number of concurrent worker threads")
    parser.add_argument("--warmup", type=int, default=0, help="Unmeasured warmup HTTP requests before recording")
    parser.add_argument("--image", default=os.path.join(ROOT_DIR, "data", "sample_447.jpg"), help="Image file path")
    parser.add_argument("--image-size", default="447x447", help="Generated image size WxH when --image does not exist")
    parser.add_argument("--payload-mode", choices=["image", "tensor"], default="image", help="Send multipart image or raw float32 tensor")
    parser.add_argument("--raw-response", action="store_true", help="Do not parse JSON response body (e.g. raw tensor output)")
    parser.add_argument("--results-dir", default=os.path.join(ROOT_DIR, "results"), help="Output directory")
    parser.add_argument("--summary-csv", default="single_replica_summary.csv", help="Summary CSV filename")
    parser.add_argument("--telemetry-ms", type=int, default=250, help="Telemetry sampling interval in ms")
    parser.add_argument("--spawn-server", action="store_true", help="Spawn uvicorn inference.api:app automatically")
    parser.add_argument("--server-pid", type=int, default=None, help="Existing server PID for CPU/RSS tracking")
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
