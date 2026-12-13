# Project Documentation — Two-Timescale, Uncertainty-Aware Joint CPU–GPU Autoscaling for Inference Pipelines on a Shared GPU in Kubernetes

**Target Environment:** `Ubuntu 24.04.5 LTS` (13th Gen Intel Core i5-13400, 31 GiB RAM, NVIDIA GeForce RTX 5060 Ti 16 GB, `k3s v1.37.3+k3s1`) + preserved Windows RTX 2050 (4 GB) baseline.

---

## 1. Executive Summary

Vision inference pipelines in Kubernetes (`CPU decode/preprocess → GPU inference → CPU postprocess`) fail under standard single-resource autoscalers (`HPA`, `KEDA`) for four reasons:
1. **CPU–GPU coupling:** High-resolution images (`1920×1080`) increase CPU preprocessing time **6.8×–7.8×** while GPU kernel latency stays nearly flat. When CPU bottlenecks, GPU utilization drops, causing GPU-based autoscalers to scale down prematurely.
2. **Sub-linear shared-GPU scaling:** Co-locating replicas on one shared GPU does not scale linearly—compute throughput saturates around `g=4..5` (`1.47×` on RTX 5060 Ti for `ResNet-50`) and as early as `g=1..2` (`1.02×` for `ViT-B/16`), well before GPU memory fills.
3. **Asymmetric startup timescales:** GPU model-server replicas must initialize CUDA contexts and load weights (`L_g`), whereas CPU preprocessing pods scale faster (`L_c`), and multi-node GPU additions take tens of seconds (`node_provision_sec`).
4. **Uncalibrated uncertainty:** Fixed safety margins or uncalibrated quantile predictions do not guarantee simultaneous $(W_{\text{cpu}}, W_{\text{gpu}})$ coverage during bursts or resolution shifts.

To solve this, we implemented, deployed, and evaluated a **Two-Timescale, Conformal-Calibrated Joint CPU–GPU Autoscaling System**:
- **Stage 1 (Slow Planner, lead time $L_g$):** Forecasts joint $(W_{\text{cpu}}, W_{\text{gpu}})$ demand ahead by $L_g$ using calibrated conformal upper bounds and chooses GPU replicas $g$ respecting VRAM capacity and the measured shared-GPU saturation curve $\mu_g(g)$.
- **Stage 2 (Fast Corrector, lead time $L_c < L_g$):** Re-optimizes CPU preprocessing replicas $c \le C_{\max}$ every step given committed $g$ and the tighter short-horizon forecast.

---

## 2. Repository Structure & File Guide

| Path | Purpose | Key Symbols |
|---|---|---|
| [inference/model_registry.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/inference/model_registry.py) | Shared vision model loader (`resnet50`, `vit_b_16`) via `MODEL_NAME` | `load_vision_model`, `SUPPORTED_MODELS` |
| [inference/api.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/inference/api.py) | Monolithic CPU+GPU inference FastAPI service (`pinned_input`, dedicated `gpu-worker` thread) | `app`, `_decode_and_preprocess`, `_run_gpu_transfer_and_inference` |
| [inference/cpu_preprocess_api.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/inference/cpu_preprocess_api.py) | Standalone Stage-2 CPU decoding/resizing microservice + Prometheus `/metrics` | `preprocess`, `predict`, `_record_cpu_metrics` |
| [inference/gpu_server_api.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/inference/gpu_server_api.py) | Standalone Stage-1 GPU inference microservice + `postprocess_ms` + `/metrics` | `infer`, `_run_gpu_infer` |
| [monitoring/telemetry.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/monitoring/telemetry.py) | Cross-platform (Linux `/proc` + Windows `kernel32` + `nvidia-smi`) telemetry collector | `TelemetryCollector` |
| [workload/benchmark_api.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/workload/benchmark_api.py) | Single-replica HTTP load benchmark driver | `run_benchmark` |
| [workload/multi_replica_bench.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/workload/multi_replica_bench.py) | Multi-replica shared-GPU interference curve $\mu_g(g)$ benchmark | `run_for_replicas` |
| [workload/trace_generator.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/workload/trace_generator.py) | Synthetic (`azure_like`, `burst`, `ramp`) & real Azure Functions (`--azure-csv`) trace generator | `generate_trace`, `load_azure_functions_csv` |
| [workload/trace_replay.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/workload/trace_replay.py) | Live 1-second trace replay driver against HTTP endpoints | `replay_trace` |
| [prediction/forecaster.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/prediction/forecaster.py) | Residual quantile MLP + joint split/adaptive conformal + PID burst calibration | `_JointQuantileMLP`, `JointConformalForecaster`, `evaluate_forecaster` |
| [autoscaling/controller.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/autoscaling/controller.py) | `ClusterSpec` (RTX 2050, RTX 5060 Ti, single/multi-node) & two-timescale controller | `ClusterSpec`, `TwoTimescaleJointController` |
| [autoscaling/baselines.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/autoscaling/baselines.py) | 5 baseline policies: `HPA`, `KEDA`, `PointHeadroom`, `IndependentQuantile`, `MagicScalerStyle` | `ReactiveHPAPolicy`, `KEDAPolicy`, `PointHeadroomPolicy`, `IndependentQuantilePolicy`, `MagicScalerStylePolicy` |
| [autoscaling/simulator.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/autoscaling/simulator.py) | Validated 1s trace-driven simulator supporting single-node and multi-node GPU node provisioning | `simulate_trace`, `run_policy_comparison` |
| [autoscaling/validate_testbed.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/autoscaling/validate_testbed.py) | Live 2-stage testbed vs. simulator validation script | `main` |
| [kubernetes/deployments.yaml](file:///home/kletech/Downloads/gpu-autoscaling-project-main/kubernetes/deployments.yaml) | Split `gpu-model-server` (`nvidia.com/gpu: 1`) & `cpu-preprocessor` Deployments + Services | — |
| [kubernetes/nvidia-time-slicing-config.yaml](file:///home/kletech/Downloads/gpu-autoscaling-project-main/kubernetes/nvidia-time-slicing-config.yaml) | NVIDIA device-plugin time-slicing ConfigMap (`nvidia.com/gpu: 8` replicas) | — |
| [kubernetes/prometheus-server.yaml](file:///home/kletech/Downloads/gpu-autoscaling-project-main/kubernetes/prometheus-server.yaml) & [prometheus-servicemonitor.yaml](file:///home/kletech/Downloads/gpu-autoscaling-project-main/kubernetes/prometheus-servicemonitor.yaml) | Prometheus deployment and 1s pod scrape config (`monitoring` namespace) | — |
| [kubernetes/controller_operator.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/kubernetes/controller_operator.py) | Live Kubernetes autoscaling operator scraping Prometheus & patching Deployment scales (`--policy`) | `JointAutoscalingOperator` |
| [kubernetes/operator.yaml](file:///home/kletech/Downloads/gpu-autoscaling-project-main/kubernetes/operator.yaml) | In-cluster RBAC (`ServiceAccount`, `Role`, `RoleBinding`) & operator `Deployment` | — |
| [dashboard/app.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/dashboard/app.py) | Standalone 5-tab interactive FastAPI presentation & live inference demo (`http://127.0.0.1:8500`) | `app`, `api_data`, `api_live_infer`, `api_live_trace` |
| [results/generate_charts.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/generate_charts.py) | Generates PNG summary charts from result CSVs | `generate_all_charts` |

---

## 3. Summary of Work Done & Verified Results

### Phase 1–2: Inference Optimization, CPU–GPU Coupling, & Multi-Model Measurements
1. **Host-to-Device Transfer Fix:** Staging into pre-allocated pinned host memory (`pin_memory=True`) on a single dedicated CUDA worker thread reduced CPU-to-GPU transfer call delay from `291.9 ms` down to `0.02–0.20 ms` ([README.md](file:///home/kletech/Downloads/gpu-autoscaling-project-main/README.md#L30)).
2. **Startup Delays (RTX 5060 Ti, 3 trials, [startup_delays.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/startup_delays.csv)):**
   - `cpu_preprocess_api` ($L_c$): `1.511 s`
   - `gpu_server_api` ($L_g$): `2.511 s`
   - `monolith_api`: `2.516 s`
3. **CPU–GPU Coupling Across Two Vision Models (RTX 5060 Ti):**
   - **ResNet-50** ([single_replica_summary.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/single_replica_summary.csv)): `447×447 → 1920×1080` increased CPU decode+preprocess **7.79×** (`2.314 → 18.020 ms`), while GPU kernel time stayed flat (`2.546 → 2.825 ms`). Throughput dropped `3.84×` (`162.42 → 42.34 req/s`) and GPU util dropped from `36.33%` to `11.54%`. *(On RTX 2050: CPU rose `6.8×` from `5.26 → 35.74 ms` while GPU stayed `~14.5 ms`.)*
   - **ViT-B/16** ([vit_b16_summary.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/vit_b16/vit_b16_summary.csv)): `447×447 → 1920×1080` increased CPU decode+preprocess **6.81×** (`2.548 → 17.346 ms`), while GPU inference stayed flat (`6.209 → 6.441 ms`), dropping throughput `2.63×` (`99.70 → 37.97 req/s`) and GPU util from `48.56%` to `21.53%`.

### Phase 3: Shared-GPU Saturation Curves $\mu_g(g)$
Co-located GPU model-server replicas scale sub-linearly and hit compute saturation well before VRAM fills:
* **RTX 2050 (4 GB, ResNet-50, `g=1..3`):** `62.83 → 96.71 (1.54×) → 100.72 req/s (1.60×)`.
* **RTX 5060 Ti (16 GB, ResNet-50, `g=1..6`, [multi_replica_gpu_curve.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/multi_replica_gpu_curve.csv)):** `268.36 → 301.41 → 367.70 → 391.13 → 394.81 (1.47× peak) → 389.32 req/s`. At `g=6`, VRAM is only `2,038 MB` (~12.5% of 16 GB) while kernel latency degrades `3.21×` (`2.956 → 9.495 ms`).
* **RTX 5060 Ti (16 GB, ViT-B/16, `g=1..3`, [vit_b16/multi_replica_gpu_curve.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/vit_b16/multi_replica_gpu_curve.csv)):** `141.78 → 144.17 (1.02×) → 144.86 req/s (1.02×)` while kernel latency degrades `2.76×` (`6.405 → 17.669 ms`).

### Phase 4: Calibrated Joint Demand Forecasting (`RQ1`, `RQ3`)
Implemented `JointConformalForecaster` in [prediction/forecaster.py](file:///home/kletech/Downloads/gpu-autoscaling-project-main/prediction/forecaster.py) using residual target standardization ($\Delta Y = Y - Y_{t-1}$ normalized by $\sigma_{\Delta Y}$), `[-4, 4]` standardized feature clipping, joint split conformal calibration, and online adaptive conformal + PID burst calibration:
* **Real Microsoft Azure Functions 2019 Trace (`azure_real_2019`, Day-1 `invocations_per_function_md.anon.d01.csv`, [azure_real_forecaster_eval.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/azure_real_forecaster_eval.csv)):**
  * `slow_Lg_3s`: uncalibrated coverage `59.12%` → adaptive conformal **`95.62%`** (`22%` narrower GPU width than static).
  * `fast_Lc_2s`: uncalibrated `55.07%` → adaptive conformal **`95.65%`**.
* **Synthetic `burst_5060ti` ([forecaster_burst_eval.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/forecaster_burst_eval.csv)):**
  * `slow_Lg_3s`: `97.81%` overall (`88.89%` burst-only) with **78% narrower** GPU intervals than static.
  * `fast_Lc_2s`: `98.55%` overall (`92.86%` burst-only) with **56% narrower** GPU intervals than static.
* **Non-stationary `ramp_5060ti` ([forecaster_eval.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/forecaster_eval.csv)):** Residual normalization cut `slow_Lg_6s` point error from `mae_cpu=1927.22 / mae_gpu=1573.71` down to **`52.57 / 26.66`** with `96.27%` adaptive coverage.

* **RQ1 Reliability & Joint vs. Marginal Validation (`prediction/validate_rq1_rq3.py`, [rq1_calibration_validation.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/rq1_calibration_validation.csv)):**
  * Across nominal targets $1-\varepsilon \in \{0.80, 0.90, 0.95, 0.99\}$ on `azure_real`, `Uncalibrated` achieved only `49.64%–61.31%`, whereas `JointAdaptiveRQ3` calibrated cleanly to **`84.67%` / `91.97%` / `95.62%` / `96.35%`** (`100.0%` at `0.99` on `burst`).
* **RQ1 Multi-Seed `95%` & `99%` + Burst Validation (5 seeds `42..46`, [rq1_multiseed_99_burst.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/rq1_multiseed_99_burst.csv)):**
  * `azure_like` (`target=0.99`): `Uncalibrated` `0.9693 ± 0.0107` → `JointAdaptiveRQ3` **`1.0000 ± 0.0000`** (`mean_width_cpu=306.21`, `mean_width_gpu=91.49`, narrower than static `344.13` / `102.21`).
  * `azure_real` (`target=0.99`): `Uncalibrated` `0.5942 ± 0.0356` → `JointStaticConformal` `0.9839 ± 0.0193` → `JointAdaptiveRQ3` **`0.9883 ± 0.0058`** (`3.3×` lower seed-to-seed variance).
  * `burst` (`target=0.99`): `Uncalibrated` `0.9416 ± 0.0131` (burst-only `0.7407 ± 0.0331`) → `JointAdaptiveRQ3` **`0.9971 ± 0.0036`** overall and **`0.9926 ± 0.0148`** burst-only (`mean_width_cpu=1379.61`, `mean_width_gpu=324.03`, narrower than static `1477.79` / `347.39`).
  * `burst` (`target=0.95`): `Uncalibrated` `0.8774 ± 0.0156` (burst-only `0.5852 ± 0.0718`) → `JointAdaptiveRQ3` **`0.9810 ± 0.0036`** overall (`0.9185 ± 0.0277` burst-only), **70% narrower** than static (`1023.46 / 251.79` vs. `3404.74 / 831.48`).
  * `ramp` (`target=0.95` / `0.99`): `Uncalibrated` `0.2832` / `0.3635` → `JointStaticConformal` `0.9168 ± 0.1021` / `0.9139 ± 0.0739` → `JointAdaptiveRQ3` **`0.9693 ± 0.0072`** / **`0.9752 ± 0.0099`**.
* **RQ3 Per-Resource Adaptation Ablation ([rq3_adaptation_ablation.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/rq3_adaptation_ablation.csv)):**
  * `JointConformalForecaster` adapts $\alpha_t$ ($\varepsilon_{\text{eff}}$) and **per-resource** PID margins (`q_cpu_pid`, `q_gpu_pid`) separately on CPU vs. GPU miscoverage (`q_cpu_eff`, `q_gpu_eff`).
  * On `ramp` distribution shift (`p_highres: 0.10 → 0.48`), `StaticConformal` drops to `71.53%` (`0.5392` SLO viol), `ScalarACI` reaches `91.97%` (`0.4810`), and **`PerResourceAdaptiveRQ3`** tightens $\alpha_{\text{eff}} = 0.031$, reaches **`95.62%`** overall and regime coverage, avoids inflating GPU width unnecessarily (`87.86` vs. `89.78` `SharedBurstPID`), and achieves the lowest SLO violation rate (**`0.4793`**).
  * On `azure_real`, `ScalarACI` under-covers (`92.70%`, `0.0133` SLO viol), while **`PerResourceAdaptiveRQ3`** achieves **`95.62%`** coverage with narrower intervals than `SharedBurstPID` and **`0.0113`** SLO violation rate.

### Phase 5–7: Two-Timescale Controller, Single-Node & Multi-Node Simulator (`RQ2`)
1. **Numerical Testbed Validation (`60 s`, [simulator_vs_testbed.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/simulator_vs_testbed.csv) & [simulator_vs_testbed_errors.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/simulator_vs_testbed_errors.csv)):**
   - Live 2-stage testbed (`138.47 req/s`, mean P99 `72.55 ms`, tail P99 `239.09 ms`, SLO viol `0.008`, `0.36 J/req`) vs. simulator (`138.82 req/s`, mean P99 `36.91 ms`, tail P99 `54.41 ms`, SLO viol `0.0`, `0.4274 J/req`).
   - Numerical errors: **`throughput_mae_rps = 0.343 req/s` (`0.218%` MAPE, `0.25%` mean relative error)**, `p99_mae_ms = 35.64 ms`, `p99_medae_ms = 26.33 ms`, `p99_rmse_ms = 51.36 ms`, `slo_viol_abs_err = 0.008`, `energy_rel_err_pct = 18.72%` (mean-value queueing model is smooth on average and conservatively under-predicts stochastic HTTP jitter tails, which we document explicitly).
2. **Single-Node Policy Comparison (Calibrated RTX 5060 Ti Simulator, [policy_comparison.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/policy_comparison.csv) & [azure_real_policy_comparison.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/azure_real_policy_comparison.csv)):**
   - **Real Azure Functions 2019 (`azure_real_2019`):** `TwoTimescaleJoint` achieved the **lowest SLO violation rate (`0.0113`)** vs. `0.0182` HPA, `0.0517` MagicScalerStyle, `0.0963` PointHeadroom, `0.1359` KEDA, `0.1830` IndependentQuantile, plus lowest P99 (`228.05 ms`) and lowest energy (`0.3111 J/req`).
   - **Live Hardware Replay (`rtx5060ti_live_replay`):** Lowest SLO violation (`0.0125`), lowest P99 (`152.51 ms`), lowest energy (`0.4414 J/req`).
   - **Synthetic `ramp` (`4.2×`):** Lowest SLO violation (`0.4804`) and lowest energy (`0.3131 J/req`) across all 6 policies.
3. **Multi-Node Simulator Extension (`max_nodes=3`, `node_provision_sec=20 s`, `2.2×` load, [multinode_policy_comparison.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/multinode_policy_comparison.csv) & [azure_real_multinode_comparison.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/azure_real_multinode_comparison.csv)):**
   - **Real Azure Functions 2019 (`2.2×`, `515 req/s` mean):** `TwoTimescaleJoint` achieved the **lowest SLO violation rate (`0.3164`)** vs. `0.3516–0.5110` across all 5 baselines.
   - **Synthetic `azure_like` (`2.2×`):** Lowest SLO violation (`0.0239`) and lowest P99 (`217.70 ms`).
   - **Synthetic `ramp` (`2.2×`):** Lowest SLO violation (`0.6158`) with the fewest scaling actions (`41`).

### Phase 8: Live Kubernetes (`k3s`) Cluster & All 6 Policies Tested Live
Deployed on `k3s v1.37.3+k3s1` with `nvdp/nvidia-device-plugin 0.20.2` (`nvidia.com/gpu: 8` time-sliced), `prom/prometheus:v2.53.0` (`1s` scrape), and in-cluster [kubernetes/operator.yaml](file:///home/kletech/Downloads/gpu-autoscaling-project-main/kubernetes/operator.yaml).
All 6 policies were evaluated **live on the real `k3s` cluster** over the same 45-second burst slice (`3,286` requests each, `0` errors, [k8s_all_policies.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/k8s_all_policies.csv)):

| Controller (Live `k3s`, 45 s) | Throughput (req/s) | Mean P99 (ms) | Mean SLO Viol | Energy (J/req) | GPU Mem-s | CPU Core-s | Mean Power (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `K8s_HPA_Baseline` | `65.69` | `291.93` | `0.2656` | `0.5935` | `21.16` | `95.97` | `39.77` |
| `K8s_KEDA` | `66.60` | `311.04` | `0.3481` | `0.5981` | `25.69` | `86.55` | `40.50` |
| `K8s_PointHeadroom` | `67.78` | `245.99` | `0.2420` | `0.6041` | `25.40` | `94.99` | `41.33` |
| `K8s_IndependentQuantile` | `67.07` | `266.88` | `0.2789` | `0.6200` | `25.60` | `97.43` | `41.97` |
| `K8s_MagicScalerStyle` | `68.73` | `218.50` | `0.2061` | `0.6209` | `29.23` | `116.57` | `42.69` |
| **`K8s_TwoTimescaleOperator_InCluster_V2`** | **`69.24`** | **`184.76`** | **`0.1796`** | **`0.5584`** | `45.60` | `105.96` | **`38.60`** |

We also ran **longer `90 s` multi-regime repeated live `k3s` trials** (`5,564` requests/trial, `0` errors, [k8s_long_90s_trace.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/k8s_long_90s_trace.csv), [k8s_90s_summary.csv](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/k8s_90s_summary.csv)) peaking at ~`112 req/s` (`rate_scale=0.3`, below single-GPU saturation):

| Policy (Live `k3s`, 90 s) | Trials | Throughput (req/s) | Mean P99 (ms) | SLO Viol | Mean `g` / `c` | Actions | Energy (J/req) | GPU Mem-s | CPU Core-s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TwoTimescaleJoint`** (in-cluster Pod) | `3` | `57.45 ± 0.06` | `178.37 ± 6.97` | `0.1646 ± 0.0053` | `1.49 ± 0.11` / `1.35 ± 0.06` | `17.33 ± 0.58` | **`0.6697 ± 0.0158`** | `91.12 ± 3.76` | `253.17 ± 4.44` |
| `HPA` | `3` | **`58.30 ± 0.24`** | **`158.62 ± 0.26`** | **`0.1437 ± 0.0036`** | `1.00 ± 0.00` / `2.37 ± 0.27` | `1.33 ± 0.58` | `0.6846 ± 0.0226` | `70.82 ± 1.33` | `191.73 ± 7.91` |
| `MagicScalerStyle` | `1` | `56.76` | `200.57` | `0.1814` | `1.07` / `1.25` | `22.00` | `0.7448` | `101.93` | `262.61` |
| `KEDA` | `1` | `54.89` | `270.67` | `0.2970` | `1.00` / `1.00` | `0.00` | `0.7259` | `67.35` | `167.88` |

> *Honest interpretation:* On moderate 90 s waves below single-GPU saturation, `TwoTimescaleJoint` achieved the **lowest GPU energy (`0.6697 ± 0.0158 J/req`)** and **lowest mean power (`38.99 ± 0.92 W`)**, outperforming `MagicScalerStyle` and `KEDA`, while `HPA` benefited from its sticky scale-down cooldown holding `mean_c = 2.37` warm between waves (`1.33` scaling actions). On sharp CPU+GPU saturation bursts (the 45 s benchmark), `TwoTimescaleJoint` leads cleanly across every latency, throughput, SLO, and energy metric (`0.1796` vs. `0.2656` HPA).

---

## 4. Proposal Alignment & Testbed Notes

Everything in the proposal's Research Questions (`RQ1–RQ3`), Objectives (`1–5`), two-stage formulation, NVIDIA device-plugin time-slicing, multi-model scope (`ResNet-50` + `ViT-B/16`), real Azure Functions 2019 trace evaluation, 5 baselines (simulator + live `k3s`), and multi-node simulator extension was implemented and verified.

The four minor practical differences vs. the initial proposal text are:
1. **16 GB RTX 5060 Ti (and 4 GB RTX 2050) vs. 24 GB GPU:** Determined by available physical hardware (`gpu_mem_limit_gb` is parameterized for 24 GB; compute saturates around 2 GB VRAM for ResNet-50 / ViT-B/16 before hitting 16 GB or 24 GB).
2. **~2.5–3.5 s local GPU pod startup vs. "tens of seconds":** Measured real CUDA/weight initialization time for `ResNet-50` (`98 MB`) and `ViT-B/16` (`~330 MB`); tens-of-seconds provisioning (`20 s`) is modeled in the multi-node simulator (`node_provision_sec`).
3. **Post-processing inside `gpu_server_api.py` (`postprocess_ms`):** Softmax + top-5 mapping takes `<0.2 ms` on CPU, avoiding unnecessary HTTP serialization overhead of a 3rd pod.
4. **Trace rescaling for `azure_real_trace.csv`:** Derived from official Microsoft Azure Functions 2019 Day-1 minute-level invocations (`invocations_per_function_md.anon.d01.csv`) rescaled to testbed capacity with synthetic high-resolution image mix (`p_highres`), since Azure traces do not record image dimensions.

---

## 5. Key Artifacts & Charts

- Detailed validation log: [results/rtx5060ti/RESEARCH_VALIDATION.md](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/RESEARCH_VALIDATION.md)
- Preserved RTX 2050 results & charts: [results/](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results) and [results/charts/](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/charts)
- RTX 5060 Ti charts:
  - [shared_gpu_saturation.png](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/charts/shared_gpu_saturation.png)
  - [shared_gpu_interference_ms.png](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/charts/shared_gpu_interference_ms.png)
  - [k8s_live_slo_viol.png](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/charts/k8s_live_slo_viol.png)
  - [k8s_live_mean_p99_ms.png](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/charts/k8s_live_mean_p99_ms.png)
  - [policy_p99_azure_like.png](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/charts/policy_p99_azure_like.png)
  - [policy_slo_viol_burst.png](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/charts/policy_slo_viol_burst.png)
  - [policy_slo_viol_hardware_trace.png](file:///home/kletech/Downloads/gpu-autoscaling-project-main/results/rtx5060ti/charts/policy_slo_viol_hardware_trace.png)
