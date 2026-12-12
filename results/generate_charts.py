"""Generate clean summary PNG charts from results/*.csv using Pillow (no matplotlib required)."""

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


def main():
    os.makedirs(CHARTS_DIR, exist_ok=True)

    # 1. Shared-GPU Saturation Curve mu_g(g)
    curve = _load_csv(os.path.join(RESULTS_DIR, "multi_replica_gpu_curve.csv"))
    _draw_bar_chart(
        "Shared-GPU Saturating Throughput mu_g(g) - RTX 2050",
        "Sub-linear scaling across co-located GPU replicas (g=1,2,3)",
        [f"g={r['replicas_g']}" for r in curve],
        [float(r["mu_g_rps"]) for r in curve],
        "req/s",
        os.path.join(CHARTS_DIR, "shared_gpu_saturation.png"),
        colors=[(59, 130, 246), (16, 185, 129), (245, 158, 11)],
    )

    # 2. GPU Inference Latency Interference across g
    _draw_bar_chart(
        "Shared-GPU Kernel Latency Interference - RTX 2050",
        "Mean inference_gpu_ms rises as co-located replicas compete for GPU",
        [f"g={r['replicas_g']}" for r in curve],
        [float(r["inference_gpu_mean_ms"]) for r in curve],
        "ms",
        os.path.join(CHARTS_DIR, "shared_gpu_interference_ms.png"),
        colors=[(99, 102, 241), (249, 115, 22), (220, 38, 38)],
    )

    # 3. Policy Comparison on Azure-like Trace (P99 Latency)
    pol_rows = [r for r in _load_csv(os.path.join(RESULTS_DIR, "policy_comparison.csv")) if r["trace"] == "azure_like"]
    _draw_bar_chart(
        "Policy P99 Latency Comparison (azure_like trace)",
        "Lower is better; SLO target = 150 ms",
        [r["policy"] for r in pol_rows],
        [float(r["p99_latency_ms"]) for r in pol_rows],
        "ms",
        os.path.join(CHARTS_DIR, "policy_p99_azure_like.png"),
    )

    # 4. Policy SLO Violation Rate on Burst Trace
    burst_rows = [r for r in _load_csv(os.path.join(RESULTS_DIR, "policy_comparison.csv")) if r["trace"] == "burst"]
    _draw_bar_chart(
        "Policy SLO Violation Rate (burst trace)",
        "Fraction of requests violating P99 > 150 ms SLO",
        [r["policy"] for r in burst_rows],
        [float(r["slo_violation_rate"]) * 100.0 for r in burst_rows],
        "%",
        os.path.join(CHARTS_DIR, "policy_slo_viol_burst.png"),
    )

    print("Charts generated in:", CHARTS_DIR)


if __name__ == "__main__":
    main()
