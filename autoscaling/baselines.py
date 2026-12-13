"""Baseline autoscaling policies for evaluation (HPA, KEDA, PointHeadroom, IndependentQuantile, MagicScalerStyle)."""

import math
from autoscaling.controller import ClusterSpec


def _min_g_for_demand(spec: ClusterSpec, req_rps: float, util_factor: float = 1.0) -> int:
    """Smallest replica count g meeting req_rps under single- or multi-node capacity."""
    g_limit = spec.max_cluster_g()
    for g in range(1, g_limit + 1):
        nodes = spec.min_nodes_for_g(g)
        if spec.cluster_mu_g(g, nodes) * util_factor >= req_rps:
            return g
    return g_limit


class BasePolicy:
    name: str = "base"

    def __init__(self, spec: ClusterSpec):
        self.spec = spec

    def step(self, state: dict) -> tuple[int, int]:
        raise NotImplementedError


class ReactiveHPAPolicy(BasePolicy):
    """Kubernetes HPA-style independent per-resource utilization scaling (target ~70%)."""

    name = "HPA"

    def __init__(self, spec: ClusterSpec, target_util: float = 0.70):
        super().__init__(spec)
        self.target_util = target_util

    def step(self, state: dict) -> tuple[int, int]:
        cur_g = state["cur_g"]
        cur_c = state["cur_c"]
        cur_nodes = self.spec.min_nodes_for_g(cur_g)
        util_g = state["obs_gpu"] / max(self.spec.cluster_mu_g(cur_g, cur_nodes), 1e-6)
        util_c = state["obs_cpu"] / max(self.spec.mu_c * cur_c, 1e-6)

        # Notice HPA pitfall from PDF: when CPU bottlenecks, obs_gpu drops and HPA may scale GPU down
        new_g = cur_g
        if util_g > self.target_util * 1.1:
            new_g = min(self.spec.max_cluster_g(), cur_g + 1)
        elif util_g < self.target_util * 0.6 and cur_g > 1:
            new_g = cur_g - 1

        desired_c = math.ceil(cur_c * (util_c / self.target_util))
        new_c = max(1, min(self.spec.max_cluster_c(), desired_c))
        return new_g, new_c


class KEDAPolicy(BasePolicy):
    """Reactive rate/queue scaler using recent observed RPS and queue length."""

    name = "KEDA"

    def step(self, state: dict) -> tuple[int, int]:
        obs_rps = state["obs_gpu"] + 0.5 * state["queue_len"]
        new_g = _min_g_for_demand(self.spec, obs_rps, util_factor=0.80)
        # Assumes uniform CPU work per RPS (misses resolution shifts)
        new_c = max(1, min(self.spec.max_cluster_c(), math.ceil((obs_rps * 1.8) / self.spec.mu_c)))
        return new_g, new_c


class PointHeadroomPolicy(BasePolicy):
    """Point forecast + fixed 20% safety headroom on each resource."""

    name = "PointHeadroom"

    def __init__(self, spec: ClusterSpec, headroom: float = 1.20):
        super().__init__(spec)
        self.headroom = headroom

    def step(self, state: dict) -> tuple[int, int]:
        req_g = state["point_gpu_slow"] * self.headroom
        req_c = state["point_cpu_fast"] * self.headroom
        new_g = _min_g_for_demand(self.spec, req_g)
        new_c = max(1, min(self.spec.max_cluster_c(), math.ceil(req_c / self.spec.mu_c)))
        return new_g, new_c


class IndependentQuantilePolicy(BasePolicy):
    """Uncalibrated independent per-resource quantile scaling (ignores joint calibration & coupling)."""

    name = "IndependentQuantile"

    def step(self, state: dict) -> tuple[int, int]:
        req_g = state["uncal_up_gpu_slow"]
        req_c = state["uncal_up_cpu_slow"]
        new_g = _min_g_for_demand(self.spec, req_g)
        new_c = max(1, min(self.spec.max_cluster_c(), math.ceil(req_c / self.spec.mu_c)))
        return new_g, new_c


class MagicScalerStylePolicy(BasePolicy):
    """Single-resource uncertainty-aware scaling on GPU demand only; reactive CPU."""

    name = "MagicScalerStyle"

    def step(self, state: dict) -> tuple[int, int]:
        req_g = state["upper_gpu_slow"]
        new_g = _min_g_for_demand(self.spec, req_g)
        # Reactive CPU scaling only (ignores forecast CPU spikes)
        new_c = max(1, min(self.spec.max_cluster_c(), math.ceil((state["obs_cpu"] * 1.15) / self.spec.mu_c)))
        return new_g, new_c
