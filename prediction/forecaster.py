"""Calibrated joint CPU-GPU demand forecaster (Quantile Regression + Conformal Calibration)."""

import argparse
import csv
import os
import numpy as np
import torch
import torch.nn as nn


def build_features_and_targets(w_cpu: np.ndarray, w_gpu: np.ndarray, p_hr: np.ndarray, lag: int = 10, horizon: int = 6):
    """Build supervised feature matrix X(t) and joint targets Y(t + horizon) = [w_cpu, w_gpu]."""
    xs, ys, idxs = [], [], []
    n = len(w_cpu)
    for t in range(lag, n - horizon):
        win_c = w_cpu[t - lag : t]
        win_g = w_gpu[t - lag : t]
        win_p = p_hr[t - lag : t]
        feat = [
            win_c[-1], win_c[-2], win_c[-3],
            float(np.mean(win_c)), float(np.std(win_c) + 1e-6), float(np.max(win_c)),
            float(win_c[-1] - win_c[-4]),
            win_g[-1], win_g[-2], win_g[-3],
            float(np.mean(win_g)), float(np.std(win_g) + 1e-6), float(np.max(win_g)),
            float(win_g[-1] - win_g[-4]),
            float(win_p[-1]), float(np.mean(win_p)),
            float(win_c[-1] / max(win_g[-1], 1.0)),
        ]
        xs.append(feat)
        ys.append([w_cpu[t + horizon], w_gpu[t + horizon]])
        idxs.append(t + horizon)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(idxs, dtype=int)


class _JointQuantileMLP(nn.Module):
    """Predicts median (q=0.5) and upper quantile (q=1-alpha) for (W_cpu, W_gpu)."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            # Outputs: [med_cpu, med_gpu, spread_cpu, spread_gpu] (spread >= 0 via softplus)
            nn.Linear(32, 4),
        )
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor):
        raw = self.net(x)
        med = raw[:, :2]
        spread = self.softplus(raw[:, 2:]) + 1e-3
        upper = med + spread
        return med, upper


def _pinball_loss(pred: torch.Tensor, target: torch.Tensor, q: float) -> torch.Tensor:
    err = target - pred
    return torch.mean(torch.maximum(q * err, (q - 1.0) * err))


class JointConformalForecaster:
    """Quantile regressor with joint split/adaptive conformal calibration (RQ1 & RQ3)."""

    def __init__(self, horizon: int, lag: int = 10, epsilon: float = 0.05, seed: int = 42):
        self.horizon = horizon
        self.lag = lag
        self.epsilon = epsilon
        self.seed = seed
        self.model: _JointQuantileMLP | None = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean: np.ndarray | None = None
        self.y_std: np.ndarray | None = None
        self.cal_scores: np.ndarray | None = None
        self.cal_scores_cpu: np.ndarray | None = None
        self.cal_scores_gpu: np.ndarray | None = None
        self.base_q: float = 0.0
        self.base_q_cpu: float = 0.0
        self.base_q_gpu: float = 0.0

    def fit(self, w_cpu: np.ndarray, w_gpu: np.ndarray, p_hr: np.ndarray, epochs: int = 220):
        torch.manual_seed(self.seed)
        X, Y, _ = build_features_and_targets(w_cpu, w_gpu, p_hr, lag=self.lag, horizon=self.horizon)
        n = len(X)
        split = max(int(0.65 * n), 20)
        X_tr, Y_tr = X[:split], Y[:split]
        X_cal, Y_cal = X[split:], Y[split:]
        anchor_tr = X_tr[:, [0, 7]]
        anchor_cal = X_cal[:, [0, 7]]

        self.x_mean = X_tr.mean(axis=0)
        self.x_std = X_tr.std(axis=0) + 1e-6
        dY_tr = Y_tr - anchor_tr
        self.y_mean = dY_tr.mean(axis=0)
        self.y_std = np.maximum(dY_tr.std(axis=0), 1.0)
        Xn_tr = torch.tensor(np.clip((X_tr - self.x_mean) / self.x_std, -4.0, 4.0), dtype=torch.float32)
        Yn_tr = torch.tensor((dY_tr - self.y_mean) / self.y_std, dtype=torch.float32)

        self.model = _JointQuantileMLP(X.shape[1])
        opt = torch.optim.Adam(self.model.parameters(), lr=0.015, weight_decay=1e-3)
        q_upper = 1.0 - self.epsilon

        self.model.train()
        for _ in range(epochs):
            opt.zero_grad()
            med, upper = self.model(Xn_tr)
            loss = _pinball_loss(med, Yn_tr, 0.5) + _pinball_loss(upper, Yn_tr, q_upper)
            loss.backward()
            opt.step()

        # Joint split conformal calibration on held-out calibration slice
        self.model.eval()
        with torch.no_grad():
            Xn_cal = torch.tensor(np.clip((X_cal - self.x_mean) / self.x_std, -4.0, 4.0), dtype=torch.float32)
            med_cal, up_cal = self.model(Xn_cal)
            med_cal_np = anchor_cal + med_cal.numpy() * self.y_std + self.y_mean
            up_cal_np = anchor_cal + up_cal.numpy() * self.y_std + self.y_mean

        scale = np.maximum(up_cal_np - med_cal_np, 0.25 * self.y_std)
        res_cal = (Y_cal - up_cal_np) / scale
        # Joint max normalized residual guarantees simultaneous P(W_cpu <= U_cpu AND W_gpu <= U_gpu) >= 1 - eps
        scores = np.max(res_cal, axis=1)
        self.cal_scores = np.sort(scores)
        self.cal_scores_cpu = np.sort(res_cal[:, 0])
        self.cal_scores_gpu = np.sort(res_cal[:, 1])
        m = len(scores)
        level = min(1.0, np.ceil((m + 1) * (1.0 - self.epsilon)) / m)
        method = "higher" if hasattr(np, "quantile") else "linear"
        self.base_q = float(np.quantile(self.cal_scores, level, method=method))
        self.base_q_cpu = float(np.quantile(self.cal_scores_cpu, level, method=method))
        self.base_q_gpu = float(np.quantile(self.cal_scores_gpu, level, method=method))
        return self

    def predict_series(
        self,
        w_cpu: np.ndarray,
        w_gpu: np.ndarray,
        p_hr: np.ndarray,
        adaptive: bool = True,
        gamma: float = 0.04,
        per_resource: bool = True,
        aci_only: bool = False,
        joint_calib: bool = True,
    ):
        """Predict point + calibrated upper bounds over a trace, returning per-step dict list."""
        assert self.model is not None and self.cal_scores is not None
        assert self.y_mean is not None and self.y_std is not None
        X, Y, idxs = build_features_and_targets(w_cpu, w_gpu, p_hr, lag=self.lag, horizon=self.horizon)
        anchor = X[:, [0, 7]]
        Xn = torch.tensor(np.clip((X - self.x_mean) / self.x_std, -4.0, 4.0), dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            med, up = self.model(Xn)
        med_np = anchor + med.numpy() * self.y_std + self.y_mean
        up_np = anchor + up.numpy() * self.y_std + self.y_mean
        scale = np.maximum(up_np - med_np, 0.25 * self.y_std)

        alpha_t = self.epsilon
        q_cpu_pid = 0.0
        q_gpu_pid = 0.0
        online_scores: list[float] = []
        results = []
        recent_err = []
        method = "higher" if hasattr(np, "quantile") else "linear"
        for i in range(len(X)):
            if adaptive:
                pool_scores = (
                    np.concatenate([self.cal_scores, np.asarray(online_scores, dtype=np.float32)])
                    if online_scores
                    else self.cal_scores
                )
                m_pool = len(pool_scores)
                target_level = float(np.clip(np.ceil((m_pool + 1) * (1.0 - alpha_t)) / m_pool, 0.50, 1.0))
                q_base = float(np.quantile(pool_scores, target_level, method=method))
                q_cpu_t = q_base + (0.0 if aci_only else q_cpu_pid)
                q_gpu_t = q_base + (0.0 if aci_only else q_gpu_pid)
            elif not joint_calib:
                q_cpu_t = self.base_q_cpu
                q_gpu_t = self.base_q_gpu
            else:
                q_cpu_t = self.base_q
                q_gpu_t = self.base_q

            point_cpu = float(max(0.0, med_np[i, 0]))
            point_gpu = float(max(0.0, med_np[i, 1]))
            u_cpu = float(max(point_cpu, up_np[i, 0] + q_cpu_t * scale[i, 0]))
            u_gpu = float(max(point_gpu, up_np[i, 1] + q_gpu_t * scale[i, 1]))
            y_cpu = float(Y[i, 0])
            y_gpu = float(Y[i, 1])

            err_cpu = 0.0 if y_cpu <= u_cpu else 1.0
            err_gpu = 0.0 if y_gpu <= u_gpu else 1.0
            covered = (err_cpu == 0.0) and (err_gpu == 0.0)
            err = 0.0 if covered else 1.0
            recent_err.append(err)
            if len(recent_err) > 10:
                recent_err.pop(0)

            if adaptive:
                sc_cpu = float((y_cpu - up_np[i, 0]) / scale[i, 0])
                sc_gpu = float((y_gpu - up_np[i, 1]) / scale[i, 1])
                score_i = max(sc_cpu, sc_gpu)
                online_scores.append(score_i)
                if len(online_scores) > 40:
                    online_scores.pop(0)

                burst_boost = 0.0 if aci_only else (0.03 if np.mean(recent_err) > 1.5 * self.epsilon else 0.0)
                alpha_t = float(np.clip(alpha_t + gamma * (self.epsilon - err) - burst_boost, 0.001, 0.25))

                if not aci_only:
                    if per_resource:
                        if err_cpu > 0.0:
                            q_cpu_pid = min(3.5, q_cpu_pid + 0.50 * max(0.25, sc_cpu - q_cpu_t))
                        else:
                            q_cpu_pid = max(0.0, q_cpu_pid * 0.92 - 0.01)
                        if err_gpu > 0.0:
                            q_gpu_pid = min(3.5, q_gpu_pid + 0.50 * max(0.25, sc_gpu - q_gpu_t))
                        else:
                            q_gpu_pid = max(0.0, q_gpu_pid * 0.92 - 0.01)
                    else:
                        if err > 0.0:
                            inc = 0.50 * max(0.25, score_i - max(q_cpu_t, q_gpu_t))
                            q_cpu_pid = min(3.5, q_cpu_pid + inc)
                            q_gpu_pid = min(3.5, q_gpu_pid + inc)
                        else:
                            q_cpu_pid = max(0.0, q_cpu_pid * 0.92 - 0.01)
                            q_gpu_pid = max(0.0, q_gpu_pid * 0.92 - 0.01)

            results.append({
                "target_t": int(idxs[i]),
                "actual_cpu": round(y_cpu, 3),
                "actual_gpu": round(y_gpu, 3),
                "point_cpu": round(point_cpu, 3),
                "point_gpu": round(point_gpu, 3),
                "uncal_up_cpu": round(float(max(0.0, up_np[i, 0])), 3),
                "uncal_up_gpu": round(float(max(0.0, up_np[i, 1])), 3),
                "upper_cpu": round(u_cpu, 3),
                "upper_gpu": round(u_gpu, 3),
                "joint_covered": int(covered),
                "alpha_eff": round(alpha_t, 4),
                "q_cpu_eff": round(q_cpu_t, 3),
                "q_gpu_eff": round(q_gpu_t, 3),
            })
        return results


def load_trace_arrays(trace_csv: str):
    with open(trace_csv, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    w_cpu = np.array([float(r["w_cpu_units"]) for r in rows], dtype=np.float32)
    w_gpu = np.array([float(r["w_gpu_units"]) for r in rows], dtype=np.float32)
    p_hr = np.array([float(r["p_highres"]) for r in rows], dtype=np.float32)
    return w_cpu, w_gpu, p_hr, rows


def evaluate_forecaster(
    trace_paths: dict[str, str],
    out_csv: str,
    epsilon: float = 0.05,
    horizons: list[tuple[str, int]] | None = None,
    source_labels: dict[str, str] | None = None,
):
    """Train on first half of traces and evaluate point error, quantile loss, coverage & width on held-out half."""
    horizons = horizons or [("slow_Lg_6s", 6), ("fast_Lc_2s", 2)]
    source_labels = source_labels or {}
    eval_rows = []
    for name, path in trace_paths.items():
        w_cpu, w_gpu, p_hr, _ = load_trace_arrays(path)
        mid = len(w_cpu) // 2
        for horizon_label, horizon in horizons:
            for adaptive in (False, True):
                fc = JointConformalForecaster(horizon=horizon, lag=10, epsilon=epsilon)
                fc.fit(w_cpu[:mid], w_gpu[:mid], p_hr[:mid])
                preds = fc.predict_series(w_cpu[mid:], w_gpu[mid:], p_hr[mid:], adaptive=adaptive)

                act_c = np.array([p["actual_cpu"] for p in preds], dtype=np.float64)
                act_g = np.array([p["actual_gpu"] for p in preds], dtype=np.float64)
                pt_c = np.array([p["point_cpu"] for p in preds], dtype=np.float64)
                pt_g = np.array([p["point_gpu"] for p in preds], dtype=np.float64)
                up_c = np.array([p["upper_cpu"] for p in preds], dtype=np.float64)
                up_g = np.array([p["upper_gpu"] for p in preds], dtype=np.float64)
                uncal_c = np.array([p["uncal_up_cpu"] for p in preds], dtype=np.float64)
                uncal_g = np.array([p["uncal_up_gpu"] for p in preds], dtype=np.float64)

                mae_cpu = float(np.mean(np.abs(act_c - pt_c)))
                rmse_cpu = float(np.sqrt(np.mean((act_c - pt_c) ** 2)))
                mae_gpu = float(np.mean(np.abs(act_g - pt_g)))
                rmse_gpu = float(np.sqrt(np.mean((act_g - pt_g) ** 2)))

                q = 1.0 - epsilon
                err_uc = act_c - uncal_c
                err_ug = act_g - uncal_g
                pinball_cpu = float(np.mean(np.maximum(q * err_uc, (q - 1.0) * err_uc)))
                pinball_gpu = float(np.mean(np.maximum(q * err_ug, (q - 1.0) * err_ug)))

                joint_cov = float(np.mean([p["joint_covered"] for p in preds]))
                uncal_cov = float(np.mean((act_c <= uncal_c) & (act_g <= uncal_g)))
                width_cpu = float(np.mean(up_c - pt_c))
                width_gpu = float(np.mean(up_g - pt_g))
                eval_rows.append({
                    "trace": name,
                    "trace_source": source_labels.get(name, "synthetic"),
                    "horizon": horizon_label,
                    "mode": "adaptive_conformal" if adaptive else "static_conformal",
                    "target_coverage": round(1.0 - epsilon, 3),
                    "mae_cpu": round(mae_cpu, 3),
                    "rmse_cpu": round(rmse_cpu, 3),
                    "mae_gpu": round(mae_gpu, 3),
                    "rmse_gpu": round(rmse_gpu, 3),
                    "pinball_cpu": round(pinball_cpu, 3),
                    "pinball_gpu": round(pinball_gpu, 3),
                    "uncalibrated_coverage": round(uncal_cov, 4),
                    "calibrated_coverage": round(joint_cov, 4),
                    "mean_width_cpu": round(width_cpu, 3),
                    "mean_width_gpu": round(width_gpu, 3),
                })

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(eval_rows)
    return eval_rows


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="Evaluate JointConformalForecaster.")
    parser.add_argument("--workloads-dir", default=os.path.join(root, "data", "workloads"))
    parser.add_argument("--out", default=os.path.join(root, "results", "forecaster_eval.csv"))
    parser.add_argument("--hardware-trace", default=None, help="Optional actual hardware trace CSV")
    args = parser.parse_args()

    traces = {
        k: os.path.join(args.workloads_dir, f"{k}_trace.csv")
        for k in ("azure_like", "burst", "ramp")
        if os.path.isfile(os.path.join(args.workloads_dir, f"{k}_trace.csv"))
    }
    labels = {k: "synthetic" for k in traces}
    if args.hardware_trace and os.path.isfile(args.hardware_trace):
        traces["rtx5060ti_live_replay"] = args.hardware_trace
        labels["rtx5060ti_live_replay"] = "hardware_trace"

    rows = evaluate_forecaster(traces, args.out, source_labels=labels)
    for r in rows:
        print(r)
