"""Two-timescale, uncertainty-aware joint CPU-GPU autoscaling controller (RQ2 & RQ3)."""

from dataclasses import dataclass
import math


@dataclass
class ClusterSpec:
    mu_c: float = 65.0  # CPU-stage throughput per replica (standard 447-eq req/s)
    mu_g_table: tuple[float, ...] = (0.0, 62.83, 96.71, 100.72)  # Measured RTX 2050 curve
    gpu_inf_ms_table: tuple[float, ...] = (0.0, 13.56, 17.42, 23.74)
    c_max: int = 8
    g_max: int = 3
    m_model_gb: float = 0.231
    m_runtime_gb: float = 0.233
    gpu_mem_limit_gb: float = 4.0
    l_g_sec: int = 6
    l_c_sec: int = 2
    slo_ms: float = 150.0
    # Cost weights in objective: w_E * E(g,c) + w_C * c + w_M * g * m_model + w_S * Pen_SLO
    w_energy: float = 1.0
    w_cpu: float = 0.45
    w_mem: float = 0.35
    w_slo: float = 12.0

    def max_feasible_g(self) -> int:
        fit = int((self.gpu_mem_limit_gb - self.m_runtime_gb) // self.m_model_gb)
        return max(1, min(self.g_max, len(self.mu_g_table) - 1, fit))

    def mu_g(self, g: int) -> float:
        g_clamped = max(0, min(g, len(self.mu_g_table) - 1))
        return self.mu_g_table[g_clamped]

    def expected_power_w(self, g: int, c: int, w_gpu: float) -> float:
        # Calibrated from RTX 2050 telemetry: ~1.6W idle + active compute/replica draw
        util = min(1.0, w_gpu / max(self.mu_g(g), 1e-6)) if g > 0 else 0.0
        return 1.6 + 0.65 * g + 4.2 * util + 0.12 * c


class TwoTimescaleJointController:
    """Stage 1 slow GPU decision + Stage 2 fast CPU correction with chance constraint."""

    def __init__(self, spec: ClusterSpec, epsilon: float = 0.05):
        self.spec = spec
        self.epsilon = epsilon

    def _slo_penalty(self, w_cpu: float, w_gpu: float, c: int, g: int) -> float:
        cap_c = max(self.spec.mu_c * c, 1e-6)
        cap_g = max(self.spec.mu_g(g), 1e-6)
        over_c = max(0.0, (w_cpu - cap_c) / cap_c)
        over_g = max(0.0, (w_gpu - cap_g) / cap_g)
        return over_c + over_g

    def decide_stage1_gpu(
        self,
        point_cpu: float,
        point_gpu: float,
        upper_cpu: float,
        upper_gpu: float,
        current_g: int,
    ) -> int:
        """Choose GPU replicas g from calibrated joint forecast at t + L_g."""
        g_limit = self.spec.max_feasible_g()
        best_g = g_limit
        best_cost = math.inf

        for g in range(1, g_limit + 1):
            cap_g = self.spec.mu_g(g)
            # Enforce GPU side of joint chance constraint on upper bound
            if upper_gpu > cap_g:
                continue
            # Minimum CPU replicas needed for the Stage-1 upper bound
            c_req = max(1, min(self.spec.c_max, math.ceil(upper_cpu / self.spec.mu_c)))
            e_cost = self.spec.expected_power_w(g, c_req, point_gpu)
            pen = self._slo_penalty(point_cpu, point_gpu, c_req, g)
            # Small hysteresis against frequent GPU flapping (startup takes L_g)
            switch_cost = 0.25 * abs(g - current_g)
            cost = (
                self.spec.w_energy * e_cost
                + self.spec.w_cpu * c_req
                + self.spec.w_mem * g * self.spec.m_model_gb
                + self.spec.w_slo * pen
                + switch_cost
            )
            if cost < best_cost:
                best_cost = cost
                best_g = g

        # If upper_gpu exceeds all feasible capacities, pick max feasible g
        return best_g

    def decide_stage2_cpu(
        self,
        active_or_committed_g: int,
        point_cpu_fast: float,
        point_gpu_fast: float,
        upper_cpu_fast: float,
    ) -> int:
        """Choose CPU replicas c given g using the tighter updated forecast for t + L_c."""
        best_c = self.spec.c_max
        best_cost = math.inf

        for c in range(1, self.spec.c_max + 1):
            if upper_cpu_fast > self.spec.mu_c * c:
                continue
            e_cost = self.spec.expected_power_w(active_or_committed_g, c, point_gpu_fast)
            pen = self._slo_penalty(point_cpu_fast, point_gpu_fast, c, active_or_committed_g)
            cost = (
                self.spec.w_energy * e_cost
                + self.spec.w_cpu * c
                + self.spec.w_slo * pen
            )
            if cost < best_cost:
                best_cost = cost
                best_c = c

        return best_c
