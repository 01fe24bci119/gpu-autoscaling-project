"""Generate Azure-like, burst, and ramp inference workload traces with CPU-GPU coupling."""

import argparse
import csv
import os
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Calibrated from single-replica resolution experiments:
# 1920x1080 takes ~35.74 ms CPU (decode+preprocess) vs ~5.26 ms for 447x447 (~6.8x ratio).
HIGHRES_CPU_MULTIPLIER = 6.8


def generate_trace(kind: str, length_s: int = 300, seed: int = 42, scale_rps: float = 1.0):
    rng = np.random.default_rng(seed)
    t = np.arange(length_s, dtype=float)

    if kind == "azure_like":
        # Diurnal base + AR(1) correlation + heavy-tailed lognormal micro-bursts
        base = 28.0 + 18.0 * np.sin(2.0 * np.pi * t / max(length_s, 60))
        ar = np.zeros(length_s)
        for i in range(1, length_s):
            ar[i] = 0.78 * ar[i - 1] + rng.normal(0.0, 4.5)
        spikes = np.where(rng.random(length_s) < 0.08, rng.lognormal(mean=2.6, sigma=0.55, size=length_s), 0.0)
        rps = np.clip(base + ar + spikes, 4.0, None) * scale_rps
        # High-resolution mix oscillates smoothly with occasional regime shifts
        p_highres = np.clip(0.18 + 0.14 * np.sin(2.0 * np.pi * t / 90.0 + 0.6) + rng.normal(0.0, 0.03, length_s), 0.02, 0.75)
        regime = ["burst" if s > 0 else "normal" for s in spikes]

    elif kind == "burst":
        rps = np.full(length_s, 22.0) + rng.normal(0.0, 2.0, length_s)
        p_highres = np.full(length_s, 0.12) + rng.normal(0.0, 0.02, length_s)
        regime = ["normal"] * length_s
        for start, dur, amp, hr in [(50, 25, 65.0, 0.45), (140, 30, 85.0, 0.60), (225, 20, 70.0, 0.35)]:
            end = min(length_s, start + dur)
            if start < length_s:
                rps[start:end] += amp
                p_highres[start:end] = hr
                for k in range(start, end):
                    regime[k] = "burst"
        rps = np.clip(rps, 4.0, None) * scale_rps
        p_highres = np.clip(p_highres, 0.02, 0.85)

    elif kind == "ramp":
        half = length_s // 2
        up = np.linspace(10.0, 95.0, half)
        down = np.linspace(95.0, 15.0, length_s - half)
        rps = np.clip(np.concatenate([up, down]) + rng.normal(0.0, 3.0, length_s), 4.0, None) * scale_rps
        # Distribution shift in image resolution midway through the ramp
        p_highres = np.where(t < half, 0.10, 0.48) + rng.normal(0.0, 0.02, length_s)
        p_highres = np.clip(p_highres, 0.02, 0.85)
        regime = ["shift" if i >= half else "ramp_up" for i in range(length_s)]

    else:
        raise ValueError(f"Unknown trace kind: {kind}")

    rps_int = np.maximum(1, np.round(rps)).astype(int)
    w_cpu = rps_int * ((1.0 - p_highres) * 1.0 + p_highres * HIGHRES_CPU_MULTIPLIER)
    w_gpu = rps_int.astype(float)

    rows = []
    for i in range(length_s):
        rows.append({
            "t_sec": i,
            "rps": int(rps_int[i]),
            "p_highres": round(float(p_highres[i]), 4),
            "w_cpu_units": round(float(w_cpu[i]), 3),
            "w_gpu_units": round(float(w_gpu[i]), 3),
            "regime": regime[i],
        })
    return rows


def save_trace(rows, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_azure_functions_csv(
    csv_path: str,
    length_s: int = 300,
    target_mean_rps: float = 42.0,
    seed: int = 42,
):
    """Parse an Azure Functions invocation CSV (minute columns 1..1440) and rescale to 1s bins."""
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        minute_cols = [c for c in fieldnames if c.isdigit()]
        if not minute_cols:
            raise ValueError(f"No numeric minute columns found in Azure trace: {csv_path}")
        minute_cols.sort(key=int)

        totals = np.zeros(len(minute_cols), dtype=float)
        for row in reader:
            for idx, col in enumerate(minute_cols):
                val = row.get(col, "0")
                totals[idx] += float(val) if val else 0.0

    # Interpolate minute-level totals onto 1-second grid and rescale to testbed capacity
    needed_mins = max(2, int(np.ceil(length_s / 60.0)) + 1)
    series = totals[: min(len(totals), needed_mins)]
    if len(series) < 2:
        series = np.repeat(series, 2)

    xp = np.arange(len(series)) * 60.0
    x_sec = np.arange(length_s, dtype=float)
    interp = np.interp(x_sec, xp, series)
    mean_val = max(float(np.mean(interp)), 1e-6)
    rng = np.random.default_rng(seed)
    jitter = rng.normal(1.0, 0.12, size=length_s)
    rps = np.maximum(1, np.round((interp / mean_val) * target_mean_rps * jitter)).astype(int)

    p_highres = np.clip(0.18 + 0.12 * np.sin(2.0 * np.pi * x_sec / 90.0) + rng.normal(0.0, 0.02, length_s), 0.05, 0.70)
    w_cpu = rps * ((1.0 - p_highres) * 1.0 + p_highres * HIGHRES_CPU_MULTIPLIER)
    w_gpu = rps.astype(float)

    rows = []
    for i in range(length_s):
        rows.append({
            "t_sec": i,
            "rps": int(rps[i]),
            "p_highres": round(float(p_highres[i]), 4),
            "w_cpu_units": round(float(w_cpu[i]), 3),
            "w_gpu_units": round(float(w_gpu[i]), 3),
            "regime": "azure_real",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Generate CPU-GPU coupled inference workload traces.")
    parser.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "data", "workloads"))
    parser.add_argument("--length-s", type=int, default=300)
    parser.add_argument("--scale-rps", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--azure-csv", default=None, help="Optional real Azure Functions invocations CSV path")
    parser.add_argument("--target-mean-rps", type=float, default=42.0, help="Rescaled mean RPS for --azure-csv")
    args = parser.parse_args()

    if args.azure_csv:
        rows = load_azure_functions_csv(
            args.azure_csv, length_s=args.length_s, target_mean_rps=args.target_mean_rps, seed=args.seed
        )
        out_path = os.path.join(args.out_dir, "azure_real_trace.csv")
        save_trace(rows, out_path)
        print(f"Rescaled real Azure trace: {len(rows)}s | rps=[{min(r['rps'] for r in rows)}, {max(r['rps'] for r in rows)}] -> {out_path}")
        return

    for idx, kind in enumerate(["azure_like", "burst", "ramp"]):
        rows = generate_trace(kind, length_s=args.length_s, seed=args.seed + idx, scale_rps=args.scale_rps)
        path = os.path.join(args.out_dir, f"{kind}_trace.csv")
        save_trace(rows, path)
        print(f"Generated {kind}: {len(rows)}s | rps=[{min(r['rps'] for r in rows)}, {max(r['rps'] for r in rows)}] -> {path}")


if __name__ == "__main__":
    main()
