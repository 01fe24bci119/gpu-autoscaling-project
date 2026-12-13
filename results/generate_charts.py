"""Generate clean summary PNG charts from results/*.csv using Pillow (no matplotlib required)."""

import argparse
import csv
import os
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
CHARTS_DIR = os.path.join(RESULTS_DIR, "charts")


def _load_csv(path: str):
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def _draw_bar_chart(title: str, subtitle: str, labels: list[str], values: list[float], unit: str, out_path: str, colors=None):
    w, h = 920, 500
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text((40, 22), title, fill=(20, 25, 35), font=font)
    draw.text((40, 42), subtitle, fill=(95, 105, 120), font=font)

    left, top, right, bottom = 85, 80, w - 40, h - 85
    draw.line([(left, top), (left, bottom), (right, bottom)], fill=(60, 70, 85), width=2)

    max_val = max(values) if values and max(values) > 0 else 1.0
    max_val *= 1.15

    # Y-axis gridlines
    for frac in (0.25, 0.5, 0.75, 1.0):
        y = int(bottom - frac * (bottom - top))
        draw.line([(left, y), (right, y)], fill=(230, 234, 240), width=1)
        draw.text((15, y - 6), f"{max_val * frac:.1f}", fill=(90, 95, 110), font=font)

    n = len(labels)
    slot_w = (right - left) / max(n, 1)
    bar_w = max(24, min(75, int(slot_w * 0.55)))
    palette = colors or [(37, 99, 235), (16, 185, 129), (245, 158, 11), (239, 68, 68), (139, 92, 246), (14, 165, 233)]

    for i, (lbl, val) in enumerate(zip(labels, values)):
        cx = int(left + (i + 0.5) * slot_w)
        x0 = cx - bar_w // 2
        x1 = cx + bar_w // 2
        bh = int((val / max_val) * (bottom - top))
        y0 = bottom - bh
        color = palette[i % len(palette)]
        draw.rectangle([x0, y0, x1, bottom], fill=color)
        draw.text((x0, max(top, y0 - 15)), f"{val:.2f} {unit}".strip(), fill=(20, 25, 35), font=font)
        draw.text((x0 - 4, bottom + 12), lbl[:16], fill=(35, 40, 55), font=font)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    img.save(out_path)
    return out_path


def generate_all_charts(results_dir: str, charts_dir: str, hardware_label: str = "RTX 2050"):
    os.makedirs(charts_dir, exist_ok=True)

    # 1. Shared-GPU Saturation Curve mu_g(g)
    curve = _load_csv(os.path.join(results_dir, "multi_replica_gpu_curve.csv"))
    g_list = ",".join(r["replicas_g"] for r in curve)
    _draw_bar_chart(
        f"Shared-GPU Saturating Throughput mu_g(g) - {hardware_label}",
        f"Sub-linear scaling across co-located GPU replicas (g={g_list})",
        [f"g={r['replicas_g']}" for r in curve],
        [float(r["mu_g_rps"]) for r in curve],
        "req/s",
        os.path.join(charts_dir, "shared_gpu_saturation.png"),
        colors=[(59, 130, 246), (16, 185, 129), (245, 158, 11), (139, 92, 246), (236, 72, 153), (239, 68, 68)],
    )

    # 2. GPU Inference Latency Interference across g
    _draw_bar_chart(
        f"Shared-GPU Kernel Latency Interference - {hardware_label}",
        "Mean inference_gpu_ms rises as co-located replicas compete for GPU",
        [f"g={r['replicas_g']}" for r in curve],
        [float(r["inference_gpu_mean_ms"]) for r in curve],
        "ms",
        os.path.join(charts_dir, "shared_gpu_interference_ms.png"),
        colors=[(99, 102, 241), (249, 115, 22), (220, 38, 38), (185, 28, 28), (153, 27, 27), (127, 29, 29)],
    )

    # 3. Policy Comparison on Azure-like Trace (P99 Latency)
    pol_all = _load_csv(os.path.join(results_dir, "policy_comparison.csv"))
    pol_rows = [r for r in pol_all if r["trace"] == "azure_like"]
    if pol_rows:
        _draw_bar_chart(
            f"Policy P99 Latency Comparison (azure_like trace) - {hardware_label}",
            "Lower is better; SLO target = 150 ms (Simulator)",
            [r["policy"] for r in pol_rows],
            [float(r["p99_latency_ms"]) for r in pol_rows],
            "ms",
            os.path.join(charts_dir, "policy_p99_azure_like.png"),
        )

    # 4. Policy SLO Violation Rate on Burst Trace
    burst_rows = [r for r in pol_all if r["trace"] == "burst"]
    if burst_rows:
        _draw_bar_chart(
            f"Policy SLO Violation Rate (burst trace) - {hardware_label}",
            "Fraction of requests violating P99 > 150 ms SLO (Simulator)",
            [r["policy"] for r in burst_rows],
            [float(r["slo_violation_rate"]) * 100.0 for r in burst_rows],
            "%",
            os.path.join(charts_dir, "policy_slo_viol_burst.png"),
        )

    # 5. Policy SLO Violation Rate on Hardware Replay Trace (if present)
    hw_rows = [r for r in pol_all if r.get("trace_source") == "hardware_trace"]
    if hw_rows:
        _draw_bar_chart(
            f"Policy SLO Violation Rate (Live Hardware Trace) - {hardware_label}",
            "Evaluated on 120s split CPU+GPU hardware replay trace (SLO = 150 ms)",
            [r["policy"] for r in hw_rows],
            [float(r["slo_violation_rate"]) * 100.0 for r in hw_rows],
            "%",
            os.path.join(charts_dir, "policy_slo_viol_hardware_trace.png"),
        )

    # 6. Live Kubernetes (k3s) 6-Policy Comparison (if present)
    k8s_csv = os.path.join(results_dir, "k8s_all_policies.csv")
    if os.path.isfile(k8s_csv):
        k8s_rows = _load_csv(k8s_csv)
        short_lbl = lambda n: n.replace("K8s_TwoTimescaleOperator_InCluster_V2", "TwoTimescaleV2").replace("K8s_", "").replace("_Baseline", "")
        _draw_bar_chart(
            f"Live Kubernetes (k3s) Burst SLO Violation Rate - {hardware_label}",
            "45s burst slice (3,286 reqs, 0 errors, SLO = 150 ms, live Prometheus)",
            [short_lbl(r["controller"]) for r in k8s_rows],
            [float(r["mean_slo_violation_rate"]) * 100.0 for r in k8s_rows],
            "%",
            os.path.join(charts_dir, "k8s_live_slo_viol.png"),
        )
        _draw_bar_chart(
            f"Live Kubernetes (k3s) Mean P99 Latency - {hardware_label}",
            "45s burst slice (3,286 reqs, 0 errors, live Prometheus)",
            [short_lbl(r["controller"]) for r in k8s_rows],
            [float(r["mean_p99_ms"]) for r in k8s_rows],
            "ms",
            os.path.join(charts_dir, "k8s_live_mean_p99_ms.png"),
        )

    print("Charts generated in:", charts_dir)


def main():
    parser = argparse.ArgumentParser(description="Generate summary charts from results CSVs.")
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--charts-dir", default=None)
    parser.add_argument("--hardware-label", default="RTX 2050")
    args = parser.parse_args()
    charts_dir = args.charts_dir or os.path.join(args.results_dir, "charts")
    generate_all_charts(args.results_dir, charts_dir, hardware_label=args.hardware_label)


if __name__ == "__main__":
    main()
