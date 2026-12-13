"""Two-timescale, uncertainty-aware joint CPU-GPU autoscaling controller (RQ2 & RQ3)."""

from dataclasses import dataclass
import math


@dataclass
class ClusterSpec:
    profile_name: str = "rtx2050"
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
    cpu_lowres_ms: float = 5.3
    cpu_highres_ms: float = 35.7
    base_overhead_ms: float = 14.0
    power_idle_w: float = 1.6
    power_per_g_w: float = 0.65
    power_active_w: float = 4.2
    power_per_c_w: float = 0.12
    # Multi-node cluster simulation settings (default max_nodes=1 preserves single-node behavior)
    max_nodes: int = 1
    node_provision_sec: int = 30
    # Cost weights in objective: w_E * E(g,c) + w_C * c + w_M * g * m_model + w_S * Pen_SLO
    w_energy: float = 1.0
    w_cpu: float = 0.45
    w_mem: float = 0.35
    w_slo: float = 12.0

    @classmethod
    def rtx5060ti(
        cls,
        l_g_sec: int = 3,
        slo_ms: float = 150.0,
        max_nodes: int = 1,
        node_provision_sec: int = 30,
    ) -> "ClusterSpec":
        """Hardware-calibrated profile from RTX 5060 Ti + i5-13400 Phase 5 measurements."""
        return cls(
            profile_name="rtx5060ti",
            mu_c=686.5,
            mu_g_table=(0.0, 268.36, 301.41, 367.70, 391.13, 394.81, 389.32),
            gpu_inf_ms_table=(0.0, 2.956, 4.203, 5.437, 6.480, 7.853, 9.495),
            c_max=8,
            g_max=6,
            m_model_gb=0.312,
            m_runtime_gb=0.123,
            gpu_mem_limit_gb=15.47,
            l_g_sec=l_g_sec,
            l_c_sec=2,
            slo_ms=slo_ms,
            cpu_lowres_ms=2.31,
            cpu_highres_ms=18.02,
            base_overhead_ms=4.0,
            power_idle_w=15.74,
            power_per_g_w=1.452,
            power_active_w=80.497,
            power_per_c_w=0.50,
            max_nodes=max_nodes,
            node_provision_sec=node_provision_sec,
            # Scale energy weight to keep W-magnitude comparable to replica/SLO terms
            w_energy=0.10,
            w_cpu=0.45,
            w_mem=0.35,
            w_slo=12.0,
        )

    def max_feasible_g(self) -> int:
        fit = int((self.gpu_mem_limit_gb - self.m_runtime_gb) // self.m_model_gb)
        return max(1, min(self.g_max, len(self.mu_g_table) - 1, fit))

    def max_cluster_g(self, nodes: int | None = None) -> int:
        n = self.max_nodes if nodes is None else max(1, min(nodes, self.max_nodes))
        return n * self.max_feasible_g()

    def max_cluster_c(self, nodes: int | None = None) -> int:
        n = self.max_nodes if nodes is None else max(1, min(nodes, self.max_nodes))
        return n * self.c_max

    def min_nodes_for_g(self, g_total: int) -> int:
        if g_total <= 0:
            return 1
        return max(1, min(self.max_nodes, math.ceil(g_total / self.max_feasible_g())))

    def mu_g(self, g: int) -> float:
        g_clamped = max(0, min(g, len(self.mu_g_table) - 1))
        return self.mu_g_table[g_clamped]

    def cluster_mu_g(self, g_total: int, nodes: int = 1) -> float:
        """Total GPU throughput when g_total replicas are load-balanced across `nodes` GPUs."""
        if g_total <= 0:
            return 0.0
        n = max(1, min(nodes, self.max_nodes))
        if n == 1:
            return self.mu_g(g_total)
        per_node_cap = self.max_feasible_g()
        g_eff = min(g_total, n * per_node_cap)
        base, rem = divmod(g_eff, n)
        return rem * self.mu_g(base + 1) + (n - rem) * self.mu_g(base)

    def cluster_gpu_inf_ms(self, g_total: int, nodes: int = 1) -> float:
        if g_total <= 0:
            return self.gpu_inf_ms_table[0]
        n = max(1, min(nodes, self.max_nodes))
        local_g = min(len(self.gpu_inf_ms_table) - 1, max(1, math.ceil(g_total / n)))
        return self.gpu_inf_ms_table[local_g]

    def expected_power_w(self, g: int, c: int, w_gpu: float, nodes: int = 1) -> float:
        n = max(1, min(nodes, self.max_nodes))
        cap_g = self.cluster_mu_g(g, n)
        util = min(1.0, w_gpu / max(cap_g, 1e-6)) if g > 0 else 0.0
        return (
            n * self.power_idle_w
            + self.power_per_g_w * g
            + n * self.power_active_w * util
            + self.power_per_c_w * c
        )


class TwoTimescaleJointController:
    """Stage 1 slow GPU decision + Stage 2 fast CPU correction with chance constraint."""

    def __init__(self, spec: ClusterSpec, epsilon: float = 0.05):
        self.spec = spec
        self.epsilon = epsilon

    def _slo_penalty(self, w_cpu: float, w_gpu: float, c: int, g: int, nodes: int = 1) -> float:
        cap_c = max(self.spec.mu_c * c, 1e-6)
        cap_g = max(self.spec.cluster_mu_g(g, nodes), 1e-6)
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
        g_limit = self.spec.max_cluster_g()
        c_limit = self.spec.max_cluster_c()
        best_g = g_limit
        best_cost = math.inf

        for g in range(1, g_limit + 1):
            nodes = self.spec.min_nodes_for_g(g)
            cap_g = self.spec.cluster_mu_g(g, nodes)
            # Enforce GPU side of joint chance constraint on upper bound
            if upper_gpu > cap_g:
                continue
            # Minimum CPU replicas needed for the Stage-1 upper bound
            c_req = max(1, min(c_limit, math.ceil(upper_cpu / self.spec.mu_c)))
            e_cost = self.spec.expected_power_w(g, c_req, point_gpu, nodes=nodes)
            pen = self._slo_penalty(point_cpu, point_gpu, c_req, g, nodes=nodes)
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
        c_limit = self.spec.max_cluster_c()
        nodes = self.spec.min_nodes_for_g(active_or_committed_g)
        best_c = c_limit
        best_cost = math.inf

        for c in range(1, c_limit + 1):
            if upper_cpu_fast > self.spec.mu_c * c:
                continue
            e_cost = self.spec.expected_power_w(active_or_committed_g, c, point_gpu_fast, nodes=nodes)
            pen = self._slo_penalty(point_cpu_fast, point_gpu_fast, c, active_or_committed_g, nodes=nodes)
            cost = (
                self.spec.w_energy * e_cost
                + self.spec.w_cpu * c
                + self.spec.w_slo * pen
            )
            if cost < best_cost:
                best_cost = cost
                best_c = c

        return best_c
