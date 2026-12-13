"""Generate publication-style PNG summary charts from results CSVs using matplotlib."""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")


def _load_csv(path: str) -> list[dict]:
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def _save_bar_chart(
    *,
    title: str,
    subtitle: str,
    xlabel: str,
    ylabel: str,
    labels: list[str],
    values: list[float],
    value_labels: list[str] | None = None,
    out_path: str,
    colors: list[str] | None = None,
    ref_line: tuple[float, str] | None = None,
    rotate_x: int = 0,
) -> str:
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=200)
    default_palette = ["#2563eb", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#0284c7"]
    bar_colors = colors or [default_palette[i % len(default_palette)] for i in range(len(labels))]

    x = list(range(len(labels)))
    bars = ax.bar(x, values, width=0.56, color=bar_colors, edgecolor="#1e293b", linewidth=0.6, zorder=3)

    if ref_line is not None:
        ref_y, ref_label = ref_line
        ax.axhline(ref_y, color="#dc2626", linestyle="--", linewidth=1.4, zorder=4, label=ref_label)
        ax.legend(loc="upper right", frameon=True, fontsize=9)

    top_val = max(values + ([ref_line[0]] if ref_line else [0.0])) if values else 1.0
    ax.set_ylim(0, max(top_val * 1.18, 1e-6))

    text_labels = value_labels or [f"{v:.2f}" for v in values]
    for bar, txt in zip(bars, text_labels):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + top_val * 0.02,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="normal",
            color="#0f172a",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rotate_x, ha="right" if rotate_x else "center", fontsize=9.5)
    ax.set_xlabel(xlabel, fontsize=10, fontweight="bold", labelpad=8)
    ax.set_ylabel(ylabel, fontsize=10, fontweight="bold", labelpad=8)
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight="bold", loc="left", pad=10)

    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def generate_all_charts(results_dir: str, charts_dir: str, hardware_label: str = "RTX 2050") -> None:
    os.makedirs(charts_dir, exist_ok=True)

    # 1. Shared-GPU saturation curve mu_g(g)
    curve = _load_csv(os.path.join(results_dir, "multi_replica_gpu_curve.csv"))
    g_list = ",".join(r["replicas_g"] for r in curve)
    base_mu = float(curve[0]["mu_g_rps"]) if curve else 1.0
    mu_vals = [float(r["mu_g_rps"]) for r in curve]
    _save_bar_chart(
        title=f"Shared-GPU Saturating Throughput — {hardware_label}",
        subtitle=f"Sub-linear scaling across co-located GPU replicas (g={g_list})",
        xlabel="Co-located GPU Replicas (g)",
        ylabel="Throughput (req/s)",
        labels=[f"g={r['replicas_g']}" for r in curve],
        values=mu_vals,
        value_labels=[f"{v:.1f}\n({v / base_mu:.2f}x)" for v in mu_vals],
        out_path=os.path.join(charts_dir, "shared_gpu_saturation.png"),
        colors=["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899", "#ef4444"][: len(curve)],
    )

    # 2. Shared-GPU kernel latency interference across g
    inf_vals = [float(r["inference_gpu_mean_ms"]) for r in curve]
    _save_bar_chart(
        title=f"Shared-GPU Kernel Latency Interference — {hardware_label}",
        subtitle="Mean GPU inference latency rises as co-located replicas contend for GPU compute",
        xlabel="Co-located GPU Replicas (g)",
        ylabel="Mean GPU Kernel Latency (ms)",
        labels=[f"g={r['replicas_g']}" for r in curve],
        values=inf_vals,
        value_labels=[f"{v:.2f} ms" for v in inf_vals],
        out_path=os.path.join(charts_dir, "shared_gpu_interference_ms.png"),
        colors=["#6366f1", "#f97316", "#ef4444", "#dc2626", "#b91c1c", "#7f1d1d"][: len(curve)],
    )

    # 3. Policy P99 latency comparison on azure_like (Simulator)
    pol_all = _load_csv(os.path.join(results_dir, "policy_comparison.csv"))
    pol_rows = [r for r in pol_all if r["trace"] == "azure_like"]
    if pol_rows:
        p99_vals = [float(r["p99_latency_ms"]) for r in pol_rows]
        _save_bar_chart(
            title=f"Policy P99 Latency (azure_like trace) — {hardware_label}",
            subtitle="Simulator comparison (lower is better)",
            xlabel="Autoscaling Policy",
            ylabel="P99 Latency (ms)",
            labels=[r["policy"] for r in pol_rows],
            values=p99_vals,
            value_labels=[f"{v:.2f} ms" for v in p99_vals],
            out_path=os.path.join(charts_dir, "policy_p99_azure_like.png"),
            colors=["#0284c7" if r["policy"] == "TwoTimescaleJoint" else "#64748b" for r in pol_rows],
            ref_line=(150.0, "SLO Target (150 ms)"),
            rotate_x=18,
        )

    # 4. Policy SLO violation rate on burst trace (Simulator)
    burst_rows = [r for r in pol_all if r["trace"] == "burst"]
    if burst_rows:
        burst_vals = [float(r["slo_violation_rate"]) * 100.0 for r in burst_rows]
        _save_bar_chart(
            title=f"Policy SLO Violation Rate (burst trace) — {hardware_label}",
            subtitle="Requests exceeding 150 ms SLO in simulator (lower is better)",
            xlabel="Autoscaling Policy",
            ylabel="SLO Violation Rate (%)",
            labels=[r["policy"] for r in burst_rows],
            values=burst_vals,
            value_labels=[f"{v:.2f}%" for v in burst_vals],
            out_path=os.path.join(charts_dir, "policy_slo_viol_burst.png"),
            colors=["#0284c7" if r["policy"] == "TwoTimescaleJoint" else "#64748b" for r in burst_rows],
            rotate_x=18,
        )

    # 5. Policy SLO violation rate on live hardware replay trace (Simulator)
    hw_rows = [r for r in pol_all if r.get("trace_source") == "hardware_trace"]
    if hw_rows:
        hw_vals = [float(r["slo_violation_rate"]) * 100.0 for r in hw_rows]
        _save_bar_chart(
            title=f"Policy SLO Violation Rate (Hardware Replay) — {hardware_label}",
            subtitle="Evaluated on 120s split CPU+GPU hardware replay trace (SLO = 150 ms)",
            xlabel="Autoscaling Policy",
            ylabel="SLO Violation Rate (%)",
            labels=[r["policy"] for r in hw_rows],
            values=hw_vals,
            value_labels=[f"{v:.2f}%" for v in hw_vals],
            out_path=os.path.join(charts_dir, "policy_slo_viol_hardware_trace.png"),
            colors=["#0284c7" if r["policy"] == "TwoTimescaleJoint" else "#64748b" for r in hw_rows],
            rotate_x=18,
        )

    # 6. Live Kubernetes (k3s) 6-policy comparison
    k8s_csv = os.path.join(results_dir, "k8s_all_policies.csv")
    if os.path.isfile(k8s_csv):
        k8s_rows = _load_csv(k8s_csv)
        short_lbl = (
            lambda n: n.replace("K8s_TwoTimescaleOperator_InCluster_V2", "TwoTimescaleV2 (Ours)")
            .replace("K8s_", "")
            .replace("_Baseline", "")
        )
        k8s_labels = [short_lbl(r["controller"]) for r in k8s_rows]
        k8s_colors = ["#0284c7" if "TwoTimescale" in r["controller"] else "#64748b" for r in k8s_rows]

        k8s_slo = [float(r["mean_slo_violation_rate"]) * 100.0 for r in k8s_rows]
        _save_bar_chart(
            title=f"Live Kubernetes (k3s) Burst SLO Violation Rate — {hardware_label}",
            subtitle="45s live cluster burst (3,286 requests, 0 errors, SLO = 150 ms)",
            xlabel="Kubernetes Autoscaling Controller",
            ylabel="Missed-Deadline Rate (%)",
            labels=k8s_labels,
            values=k8s_slo,
            value_labels=[f"{v:.2f}%" for v in k8s_slo],
            out_path=os.path.join(charts_dir, "k8s_live_slo_viol.png"),
            colors=k8s_colors,
            rotate_x=18,
        )

        k8s_p99 = [float(r["mean_p99_ms"]) for r in k8s_rows]
        _save_bar_chart(
            title=f"Live Kubernetes (k3s) Mean P99 Latency — {hardware_label}",
            subtitle="45s live cluster burst (3,286 requests, 0 errors, lower is better)",
            xlabel="Kubernetes Autoscaling Controller",
            ylabel="Mean P99 Latency (ms)",
            labels=k8s_labels,
            values=k8s_p99,
            value_labels=[f"{v:.1f} ms" for v in k8s_p99],
            out_path=os.path.join(charts_dir, "k8s_live_mean_p99_ms.png"),
            colors=k8s_colors,
            ref_line=(150.0, "SLO Target (150 ms)"),
            rotate_x=18,
        )

    print("Charts generated in:", charts_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate summary charts from results CSVs.")
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--charts-dir", default=None)
    parser.add_argument("--hardware-label", default="RTX 2050")
    args = parser.parse_args()
    charts_dir = args.charts_dir or os.path.join(args.results_dir, "charts")
    generate_all_charts(args.results_dir, charts_dir, hardware_label=args.hardware_label)


if __name__ == "__main__":
    main()
