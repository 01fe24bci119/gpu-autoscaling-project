# 2-Hour Master Guide: Presentation, Theory, Demo & Viva Q&A

**Project:** *Two-Timescale, Uncertainty-Aware Joint CPU–GPU Autoscaling for Inference Pipelines on a Shared GPU in Kubernetes*  
**Codebase & Presentation:** [README.md](README.md) · [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) · [GPU_Autoscaling_Presentation.pptx](GPU_Autoscaling_Presentation.pptx) · [RESEARCH_VALIDATION.md](results/rtx5060ti/RESEARCH_VALIDATION.md)

> **How to use this guide in 2 hours:**
> - **Minutes 0–40:** Read Sections 1–3 (understand the problem, the theory, and how every formula maps to actual Python code).
> - **Minutes 40–70:** Memorize the headline numbers in Section 4 and review [GPU_Autoscaling_Presentation.pptx](GPU_Autoscaling_Presentation.pptx).
> - **Minutes 70–95:** Practice the live demo commands in Section 5 on your laptop.
> - **Minutes 95–120:** Drill the 18 Viva Questions in Section 6.

---

## 1. What Is This Project? (Plain-English Summary)

When a user uploads an image to a Vision AI service in Kubernetes, two different chips do the work in sequence:
1. **CPU Stage (`cpu-preprocessor`):** Parses the HTTP request, decodes JPEG/PNG bytes, resizes to `224×224`, and normalizes the tensor.
2. **GPU Stage (`gpu-model-server`):** Copies the tensor to GPU VRAM, runs the deep neural network (`ResNet-50` or `ViT-B/16`), and runs lightweight post-processing (`softmax` + Top-5 class lookup).

### Why Existing Cloud Autoscalers Fail
Standard tools (**Kubernetes HPA**, **KEDA**, and naïve predictive autoscalers) fail in four ways:
1. **CPU–GPU Coupling Blindness:** A `1920×1080` photo makes the CPU work **6.8×–7.8× harder** than a `447×447` photo, while GPU work stays flat. When high-res traffic bottlenecks the CPU, requests never reach the GPU fast enough—so GPU utilization *drops*, and HPA mistakenly **scales GPU pods down** during a latency crisis.
2. **Non-Linear Shared-GPU Scaling:** Putting 2, 3, or 6 replicas on one shared GPU does **not** scale throughput linearly. Compute saturates around `g=4..5` (`1.47×` peak for `ResNet-50`) and as early as `g=1..2` (`1.02×` for `ViT-B/16`), while per-request GPU latency degrades **2.7×–3.2×**.
3. **Asymmetric Startup Delays:** Starting a new GPU pod requires initializing CUDA and loading weights (`L_g`), whereas CPU pods scale faster (`L_c`), and new multi-node GPU machines take tens of seconds (`node_provision_sec = 20–30 s`). Under-provisioning GPU pods hurts far worse than under-provisioning CPU pods.
4. **Uncalibrated Uncertainty:** Point forecasts + fixed 20% headroom or uncalibrated quantiles break under sudden bursts and resolution shifts (`59.1%` empirical coverage instead of `95%` on real Azure 2019 traffic).

### What Our System Does
We built a **Two-Timescale, Conformal-Calibrated Joint Autoscaler**:
- **Slow Planner (GPU, horizon $t + L_g$):** Forecasts joint CPU and GPU demand with calibrated conformal upper bounds and selects GPU replica count $g$ respecting VRAM limits and the measured saturating curve $\mu_g(g)$.
- **Fast Corrector (CPU, horizon $t + L_c$):** Adjusts CPU preprocessing replicas $c \le C_{\max}$ every second given committed $g$, absorbing sudden image-resolution spikes without wasting GPU memory.

---

### 1.5 Infrastructure & Baseline Technologies Explained (Docker, Kubernetes, HPA, KEDA, Prometheus)

If a reviewer asks *"What is Docker/k3s/HPA/KEDA, and where exactly did you use each one?"*, here is the exact answer:

#### A. Where We Used **Docker** (`Dockerfile`, `.dockerignore`)
- **What Docker is:** A tool that packages Python, PyTorch, CUDA runtime libraries, ResNet-50 weights, and our source code into one reproducible container image so it runs identically on any Linux Kubernetes node.
- **Where we used it:**
  - [Dockerfile](Dockerfile) starts from `pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`, installs `requirements.txt` (`fastapi`, `uvicorn`, `pillow`, `numpy`, `kubernetes`, etc.), pre-downloads `ResNet-50` weights into `/app/.torch-cache` (so pods don't re-download 98 MB on startup), and copies `inference/`, `monitoring/`, `prediction/`, `autoscaling/`, `workload/`, `kubernetes/`, and `data/workloads/`.
  - We built this single image, tagged it `localhost:5000/gpu-autoscaling-inference:latest`, and pushed it to a local Docker registry (`registry:2` container `k3s-local-reg`) so `k3s` could pull it locally.
  - **All 3 Kubernetes Pods use this same image**, just running different startup commands:
    1. `cpu-preprocessor` runs `uvicorn inference.cpu_preprocess_api:app --port 8003`
    2. `gpu-model-server` runs `uvicorn inference.gpu_server_api:app --port 8004`
    3. `joint-autoscaling-operator` runs `python kubernetes/controller_operator.py ...`

#### B. Where We Used **Kubernetes (`k3s`)** & Every Kubernetes Object We Created
- **What Kubernetes (`k3s`) is:** A container orchestrator that runs pods, routes network traffic between them (`Service`), restarts crashed pods, exposes GPU hardware (`nvidia.com/gpu`), and dynamically changes replica counts (`Deployment` scaling). `k3s` (`v1.37.3+k3s1` with `containerd`) is a lightweight, full Kubernetes distribution ideal for single-node GPU servers.
- **Exact Kubernetes objects deployed in our cluster:**
  1. **`Deployment` (`cpu-preprocessor` & `gpu-model-server` in [kubernetes/deployments.yaml](kubernetes/deployments.yaml)):**
     - `cpu-preprocessor`: CPU limit `2000m` (2 vCPUs), memory `2Gi`, readiness probe `/health` on port `8003`, `preStop: sleep 3` graceful shutdown, env `GPU_SERVER_URL=http://gpu-model-server:8004/infer`.
     - `gpu-model-server`: `runtimeClassName: nvidia` (passes CUDA GPU into container), requests/limits **`nvidia.com/gpu: 1`**, CPU `2000m`, memory `4Gi`, readiness probe `/health` on port `8004`.
  2. **`Service` (`cpu-preprocessor:8003` & `gpu-model-server:8004`):** Stable internal DNS + load-balancing across all ready replicas (`cpu-preprocessor` talks to `http://gpu-model-server:8004/infer` regardless of whether 1 or 6 GPU pods are running).
  3. **`ConfigMap` (`nvidia-device-plugin-config` in [kubernetes/nvidia-time-slicing-config.yaml](kubernetes/nvidia-time-slicing-config.yaml)):** Configures `nvdp/nvidia-device-plugin` (`0.20.2`) for **GPU Time-Slicing** (`replicas: 8`), turning 1 physical RTX 5060 Ti into `nvidia.com/gpu: 8` schedulable slots so multiple `gpu-model-server` pods share the GPU concurrently.
  4. **Monitoring Objects ([kubernetes/prometheus-server.yaml](kubernetes/prometheus-server.yaml), [kubernetes/prometheus-servicemonitor.yaml](kubernetes/prometheus-servicemonitor.yaml)):** `Namespace` (`monitoring`), `ServiceAccount`, `ClusterRole`, `ClusterRoleBinding`, `ConfigMap` (`scrape_interval: 1s` targeting `cpu-preprocessor` & `gpu-model-server`), `Deployment` (`prom/prometheus:v2.53.0`), and `Service` (`prometheus-operated:9090`).
  5. **In-Cluster Operator Objects ([kubernetes/operator.yaml](kubernetes/operator.yaml)):** `ServiceAccount`, `Role` + `RoleBinding` (granting `get/list/watch/patch/update` on `apps/deployments` and `deployments/scale`), and `Deployment` (`joint-autoscaling-operator`).
  6. **Built-in `metrics-server` + `HorizontalPodAutoscaler` (`HPA`):** Used only during the `K8s_HPA_Baseline` run (`kubectl autoscale deployment cpu-preprocessor --cpu-percent=50 --min=1 --max=6`).

#### C. What Happens Inside Kubernetes During 1 Request & 1 Control Tick
- **One Image Request:** `Client → Service (cpu-preprocessor:8003) → cpu-preprocessor Pod (decodes JPEG, resizes to 224×224, increments preprocess_work_units_total & preprocess_highres_ratio) → Service (gpu-model-server:8004) → gpu-model-server Pod (pinned H2D copy → CUDA ResNet-50 → Top-5 softmax, increments inference_requests_total) → JSON response`.
- **One Operator Control Tick (every 1 second):** `Prometheus` scrapes `/metrics` from all pods → `joint-autoscaling-operator` queries Prometheus (`rate(inference_requests_total[10s])`, `rate(preprocess_work_units_total[10s])`, `avg(preprocess_highres_ratio)`) → `JointConformalForecaster` predicts `(W_cpu, W_gpu)` bounds at $t + L_g$ and $t + L_c$ → `TwoTimescaleJointController` picks `(g, c)` → calls `AppsV1Api.patch_namespaced_deployment_scale` if replicas changed.

#### D. What Are **HPA**, **KEDA**, and the Other Baselines (in Simple Words)?
1. **Kubernetes HPA (Horizontal Pod Autoscaler):**
   - *What it is:* Kubernetes's built-in default autoscaler. It checks average pod CPU% (via `metrics-server`) every ~15 seconds and scales pods up/down to stay near a target utilization (e.g., 50% in `k3s` or 70% in `baselines.py`).
   - *Why it struggled (`0.2656` SLO viol, `291.93 ms` P99):* It is **reactive** (waits until CPU is already overloaded) and **blind to GPU saturation / CPU–GPU coupling**.
2. **KEDA (Kubernetes Event-Driven Autoscaler):**
   - *What it is:* A popular open-source Kubernetes autoscaler that scales pods from event rates / queue length (e.g., HTTP requests/sec + queued requests) rather than just CPU%.
   - *Why it struggled (`0.3481` SLO viol, `311.04 ms` P99 on `k3s`):* It scales purely from **request rate** (`obs_rps`) assuming uniform CPU cost per request (`1.8 × rps`), completely missing that `1920×1080` photos need **~7×** more CPU work!
3. **`PointHeadroom`:** Forecasts the average (point) demand and adds a fixed `+20%` buffer. Fails during heavy bursts when true tail spikes exceed 20%.
4. **`IndependentQuantile`:** Uses raw neural network upper-quantile predictions for CPU and GPU separately, without conformal calibration (`0.2789` SLO viol on `k3s`).
5. **`MagicScalerStyle`:** Uses uncertainty-aware calibrated forecasting for GPU, but scales CPU reactively (`1.15 × obs_cpu`), so sudden resolution spikes still bottleneck CPU (`0.2061` SLO viol on `k3s` vs. our **`0.1796`**).

---

## 2. Theory-to-Code Mapping (Exact Formula → File → Symbol)

Reviewers love when you can point from a mathematical symbol straight to the exact file and function that implements it.

### 2.1 System & Optimization Formulation (`autoscaling/controller.py`)

Your proposal's two-stage formulation:
$$\min_{g,\,c}\; \mathbb{E}\left[ w_E\,E(g,c) + w_C\,c + w_M\,g\,m_{\text{model}} + w_S\,\mathrm{Pen}_{\text{SLO}} \right]$$
subject to:
$$\Pr\left[ W_{\text{cpu}} \le \mu_c\,c \;\wedge\; W_{\text{gpu}} \le \mu_g(g) \right] \ge 1 - \varepsilon, \qquad g\,m_{\text{model}} + m_{\text{runtime}} \le M_{\text{gpu}}, \qquad c \le C_{\max}$$

| Mathematical Symbol | Meaning | Exact Code Mapping |
|---|---|---|
| $\mu_c$, $\mu_g(g)$ | CPU throughput/replica; measured saturating GPU throughput at $g$ replicas | `ClusterSpec.mu_c`, `ClusterSpec.mu_g_table`, `ClusterSpec.mu_g(g)`, `ClusterSpec.cluster_mu_g(g, nodes)` in [autoscaling/controller.py](autoscaling/controller.py) |
| $m_{\text{model}}, m_{\text{runtime}}, M_{\text{gpu}}$ | Per-replica VRAM, fixed CUDA runtime overhead, GPU VRAM limit | `ClusterSpec.m_model_gb`, `m_runtime_gb`, `gpu_mem_limit_gb`, enforced by `ClusterSpec.max_feasible_g()` |
| $L_g, L_c, C_{\max}$ | GPU slow lead time, CPU fast lead time, CPU replica cap | `ClusterSpec.l_g_sec` (`3s` RTX 5060 Ti / `6s` RTX 2050), `l_c_sec` (`2s`), `c_max` (`8`) |
| $E(g, c)$ | Expected power model fitted from hardware telemetry (W = J/s) | `ClusterSpec.expected_power_w(g, c, w_gpu, nodes)` |
| $\mathrm{Pen}_{\text{SLO}}$ | Fractional capacity overload penalty | `TwoTimescaleJointController._slo_penalty(...)` |
| **Stage 1 (Slow GPU)** | Choose $g$ at $t + L_g$ satisfying `upper_gpu <= cap_g` + hysteresis `0.25*|g - current_g|` | `TwoTimescaleJointController.decide_stage1_gpu(...)` |
| **Stage 2 (Fast CPU)** | Choose $c$ at $t + L_c$ given committed $g$ satisfying `upper_cpu_fast <= mu_c * c` | `TwoTimescaleJointController.decide_stage2_cpu(...)` |

---

### 2.2 Joint Probabilistic Forecasting & Calibration — RQ1 (`prediction/forecaster.py`)

**Theory:**
1. **Input Features ($X_t$):** 17 features from a `lag = 10 s` history window (`build_features_and_targets`): recent lags, rolling mean/std/max, momentum deltas for both $W_{\text{cpu}}$ and $W_{\text{gpu}}$, high-resolution fraction $p_{\text{highres}}$, and CPU/GPU work ratio. Features are standardized and clipped to `[-4.0, 4.0]` so sudden distribution shifts cannot explode MLP activations.
2. **Residual Target Learning:** `_JointQuantileMLP` predicts **residual deltas** $\Delta Y = Y(t + h) - [w_{\text{cpu}}(t-1), w_{\text{gpu}}(t-1)]$ normalized by $(\mu_{\Delta Y}, \sigma_{\Delta Y})$ instead of raw levels, allowing instant adaptation to non-stationary ramp/diurnal shifts.
3. **Quantile Regression (Pinball Loss):** `_JointQuantileMLP` outputs median (`q = 0.5`) and non-negative spread (`Softplus`) for `upper = med + spread` trained with pinball loss (`_pinball_loss` at $q = 0.5$ and $q = 1 - \varepsilon$).
4. **Joint Split Conformal Calibration:** On a held-out calibration split `(X_cal, Y_cal)`, we compute the **joint maximum normalized residual**:
   $$s_i = \max\left(\frac{Y_{\text{cpu},i} - U_{\text{cpu},i}}{\text{scale}_{\text{cpu},i}},\; \frac{Y_{\text{gpu},i} - U_{\text{gpu},i}}{\text{scale}_{\text{gpu},i}}\right)$$
   where $\text{scale} = \max(U_{\text{cal}} - \text{med}_{\text{cal}},\, 0.25\,\sigma_{\Delta Y})$. Taking the $(1-\varepsilon)$ finite-sample quantile `base_q` over $\{s_i\}$ provides finite-sample joint coverage $\Pr[W_{\text{cpu}} \le U_{\text{cpu}} \wedge W_{\text{gpu}} \le U_{\text{gpu}}] \ge 1 - \varepsilon$ under exchangeability (evaluated empirically under bursts and shifts using adaptive conformal + PID).

**Code:** `JointConformalForecaster.fit` & `predict_series` in [prediction/forecaster.py](prediction/forecaster.py); validated in [prediction/validate_rq1_rq3.py](prediction/validate_rq1_rq3.py).

---

### 2.3 Uncertainty Adaptation During Bursts & Shift — RQ3 (`prediction/forecaster.py`)

**Theory:** Static conformal intervals fail when traffic suddenly bursts or image resolution shifts mid-trace. Our RQ3 adaptation (`predict_series(..., adaptive=True, per_resource=True)`) combines two mechanisms:
1. **Online $\varepsilon$ Adaptation (Adaptive Conformal Inference):**
   $$\alpha_{t+1} = \mathrm{clip}\!\left(\alpha_t + \gamma\,(\varepsilon - \mathrm{err}_t) - \text{burst\_boost}_t,\; 0.002,\; 0.20\right)$$
   When miscoverage (`err_t = 1`) occurs or rolling 10-step error exceeds $1.5\,\varepsilon$, $\alpha_t$ drops (`1 - alpha_t` rises), tightening the quantile target over a sliding window of calibration + recent online scores.
2. **Per-Resource Asymmetric PID Margins (`q_cpu_pid`, `q_gpu_pid`):**
   - CPU miscoverage (`y_cpu > u_cpu`) increases `q_cpu_pid`; GPU miscoverage (`y_gpu > u_gpu`) increases `q_gpu_pid`; covered steps decay each margin smoothly (`* 0.92 - 0.01`).
   - **Why this matters:** During a resolution shift (`ramp`, where `p_highres` jumps `0.10 → 0.48`), CPU misses while GPU does not—so `q_cpu_pid` expands CPU capacity **without needlessly inflating GPU bounds** or spawning extra GPU pods.

---

### 2.4 Why Our 5 Baselines Behave the Way They Do (`autoscaling/baselines.py`)

| Baseline | How It Scales | Fatal Flaw Demonstrated |
|---|---|---|
| **`ReactiveHPAPolicy` (`HPA`)** | Targets 70% utilization independently on `obs_gpu` and `obs_cpu` | Purely reactive; if CPU bottlenecks, `obs_gpu` drops and HPA can scale GPU down |
| **`KEDAPolicy` (`KEDA`)** | Scales $g$ on `obs_gpu + 0.5 * queue_len` at 80% util; assumes fixed `1.8 * obs_rps` CPU work | Misses resolution shifts (`1920×1080` needs `6.8×–7.8×` CPU work, not `1.8×`), causing high SLO violations on `k3s` (`0.3481`) |
| **`PointHeadroomPolicy`** | Uses point forecast $\times 1.20$ fixed margin for both CPU and GPU | Fixed 20% headroom under-covers heavy-tailed bursts and shifts (`0.2420` live `k3s` viol) |
| **`IndependentQuantilePolicy`** | Uses uncalibrated raw upper quantiles from MLP independently | Ignores joint calibration and conformal coverage (`0.2789` live `k3s` viol) |
| **`MagicScalerStylePolicy`** | Uses calibrated `upper_gpu_slow` for GPU, but reactive `obs_cpu * 1.15` for CPU | Blind to upcoming CPU resolution bursts (`0.2061` live `k3s` viol vs. our `0.1796`) |

---

### 2.5 Kubernetes Stack & What Every Component Does (`kubernetes/`)

| Component | File(s) | Role in Live Cluster |
|---|---|---|
| **CPU Preprocessor Service** | [inference/cpu_preprocess_api.py](inference/cpu_preprocess_api.py), [kubernetes/deployments.yaml](kubernetes/deployments.yaml) | Decodes/resizes images (`2000m` CPU limit) and exposes Prometheus `/metrics` (`preprocess_requests_total`, `preprocess_work_units_total`, `preprocess_highres_ratio`) |
| **GPU Model-Server Service** | [inference/gpu_server_api.py](inference/gpu_server_api.py), [kubernetes/deployments.yaml](kubernetes/deployments.yaml) | Runs PyTorch CUDA inference (`pinned_input`, single `gpu-worker` thread, `postprocess_ms`) and exposes `inference_requests_total` |
| **NVIDIA Device Plugin Time-Slicing** | [kubernetes/nvidia-time-slicing-config.yaml](kubernetes/nvidia-time-slicing-config.yaml) | Exposes 1 physical RTX 5060 Ti as `nvidia.com/gpu: 8` virtual slices so multiple `gpu-model-server` pods share one GPU |
| **Prometheus (`monitoring` ns)** | [kubernetes/prometheus-server.yaml](kubernetes/prometheus-server.yaml), [kubernetes/prometheus-servicemonitor.yaml](kubernetes/prometheus-servicemonitor.yaml) | Scrapes `/metrics` from both microservices every **1 second** |
| **Kubernetes `metrics-server`** | Built into `k3s` | Collects pod CPU% for the standard **`K8s_HPA_Baseline`** comparison |
| **Joint Autoscaling Operator** | [kubernetes/controller_operator.py](kubernetes/controller_operator.py), [kubernetes/operator.yaml](kubernetes/operator.yaml) | Runs inside `k3s`, queries Prometheus every 1s, runs `JointConformalForecaster` + `TwoTimescaleJointController`, and patches Deployment replicas via `AppsV1Api` |

---

## 3. Codebase Map (Where Everything Lives)

- `inference/`: [model_registry.py](inference/model_registry.py) (`resnet50`, `vit_b_16`), [api.py](inference/api.py) (monolith), [cpu_preprocess_api.py](inference/cpu_preprocess_api.py), [gpu_server_api.py](inference/gpu_server_api.py)
- `monitoring/`: [telemetry.py](monitoring/telemetry.py) (Linux `/proc` + Windows `kernel32` + `nvidia-smi` power/VRAM/util/temp)
- `workload/`: [benchmark_api.py](workload/benchmark_api.py), [multi_replica_bench.py](workload/multi_replica_bench.py), [trace_generator.py](workload/trace_generator.py), [trace_replay.py](workload/trace_replay.py)
- `prediction/`: [forecaster.py](prediction/forecaster.py), [validate_rq1_rq3.py](prediction/validate_rq1_rq3.py)
- `autoscaling/`: [controller.py](autoscaling/controller.py), [baselines.py](autoscaling/baselines.py), [simulator.py](autoscaling/simulator.py), [validate_testbed.py](autoscaling/validate_testbed.py)
- `kubernetes/`: [deployments.yaml](kubernetes/deployments.yaml), [operator.yaml](kubernetes/operator.yaml), [controller_operator.py](kubernetes/controller_operator.py), [nvidia-time-slicing-config.yaml](kubernetes/nvidia-time-slicing-config.yaml), Prometheus configs
- `results/`: Preserved RTX 2050 CSVs/charts (`results/`) + RTX 5060 Ti, `ViT-B/16`, real Azure 2019, RQ1/RQ3, and live `k3s` results (`results/rtx5060ti/`)

---

## 4. Key Verified Numbers to Memorize for Your Talk

1. **H2D Transfer Fix:** `291.9 ms` → **`0.02–0.20 ms`** (pinned host memory + dedicated GPU thread).
2. **CPU–GPU Coupling (`447×447 → 1920×1080`):**
   - RTX 5060 Ti `ResNet-50`: CPU **`7.79×`** (`2.314 → 18.020 ms`), GPU flat (`2.546 → 2.825 ms`), GPU util `36.33% → 11.54%`.
   - RTX 5060 Ti `ViT-B/16`: CPU **`6.81×`** (`2.548 → 17.346 ms`), GPU flat (`6.209 → 6.441 ms`), GPU util `48.56% → 21.53%`.
   - RTX 2050 `ResNet-50`: CPU **`6.8×`** (`5.26 → 35.74 ms`).
3. **Shared-GPU Saturation $\mu_g(g)$:**
   - RTX 2050 `ResNet-50` (`g=1..3`): `62.83 → 96.71 → 100.72 req/s` (`1.60×`).
   - RTX 5060 Ti `ResNet-50` (`g=1..6`): `268.36 → 301.41 → 367.70 → 391.13 → 394.81 (1.47×) → 389.32 req/s` (kernel time `3.21×` slower at `g=6`, VRAM only `2,038 MB`).
   - RTX 5060 Ti `ViT-B/16` (`g=1..3`): `141.78 → 144.17 → 144.86 req/s` (`1.02×` saturation, kernel time `2.76×` slower).
4. **RQ1 & RQ3 Forecasting (`azure_real` Day-1 Microsoft Azure Functions 2019 + `burst` + `ramp` shift):**
   - `azure_real` targets `0.80 / 0.90 / 0.95 / 0.99`: Uncalibrated `49.6%–61.3%` → `JointAdaptiveRQ3` **`83.94% / 94.16% / 97.08% / 97.81%`** (`100%` at `0.99` on `burst`).
   - **5-Seed (`42..46`) `99%` & Burst Validation ([rq1_multiseed_99_burst.csv](results/rtx5060ti/rq1_multiseed_99_burst.csv)):** `JointAdaptiveRQ3` achieves **`100.00% ± 0.00%`** (`azure_like`), **`98.83% ± 0.58%`** (`azure_real`, `3.3×` lower variance than static conformal `98.39% ± 1.93%`), **`99.71% ± 0.36%`** overall / **`99.26% ± 1.48%`** burst-only (`burst` at `99%` target, narrower than static), and **`96.93% ± 0.72%` / `97.52% ± 0.99%`** (`ramp` `95%`/`99%`).
   - `ramp` shift RQ3 ablation ([rq3_adaptation_ablation.csv](results/rtx5060ti/rq3_adaptation_ablation.csv)): `StaticConformal` drops to `71.53%` (`0.5392` SLO viol), `IndependentMarginal` gets `68.61%`, `PerResourceAdaptiveRQ3` recovers **`95.62%`** (`0.4793` SLO viol, GPU width `87.86` tighter than `SharedBurstPID` `89.78`).
5. **Live `k3s` 45 s Burst & 90 s Multi-Regime Trials (`0` errors):**
   - **45 s Burst (`3,286` requests, [k8s_all_policies.csv](results/rtx5060ti/k8s_all_policies.csv)) — `TwoTimescaleOperator_InCluster_V2`:** **SLO viol `0.1796`** (**32.4% lower than HPA `0.2656`**, **48.4% lower than KEDA `0.3481`**), **lowest mean P99 `184.76 ms`** (vs. `218.50–311.04 ms`), **highest throughput `69.24 req/s`**, **lowest GPU energy `0.5584 J/req` (`38.60 W`)** (with `gpu_mem_gb_s=45.60`, `cpu_core_s=105.96`).
   - **90 s Multi-Regime Trials (`5,564` requests/trial, [k8s_90s_summary.csv](results/rtx5060ti/k8s_90s_summary.csv); 3 trials each for `TwoTimescaleJoint` & `HPA`, 1 trial each for `MagicScalerStyle` & `KEDA`):** `TwoTimescaleJoint` achieves **lowest GPU energy (`0.6697 ± 0.0158 J/req`)** and **power (`38.99 ± 0.92 W`)**, `0.1646 ± 0.0053` SLO viol (`mean_g=1.49 ± 0.11`, `mean_c=1.35 ± 0.06`), outperforming `MagicScalerStyle` (`0.1814` SLO viol, `0.7448 J/req`) and `KEDA` (`0.2970` SLO viol, `0.7259 J/req`), while **`HPA` achieves a lower SLO violation rate (`0.1437 ± 0.0036`)** by holding `mean_c=2.37 ± 0.27` warm across waves via cooldown (`0.6846 ± 0.0226 J/req`).
6. **Simulator Validation, Real Azure 2019, & Multi-Node (`3`-Node `20 s` Provisioning):**
   - **60 s Live Testbed vs. Simulator Error ([simulator_vs_testbed_errors.csv](results/rtx5060ti/simulator_vs_testbed_errors.csv)):** Strong throughput agreement (**`0.218%` MAPE**, `0.343 req/s` MAE) and `0.008` SLO violation error, while P99 latency still shows meaningful error (`26.33 ms` MedAE / `35.64 ms` MAE) due to unmodeled HTTP tail jitter.
   - `azure_real` 1-node: **`0.0113`** SLO viol (lowest vs. `0.0182–0.1830`), `228.05 ms` P99, `0.3111 J/req`.
   - `azure_real` 3-node (`2.2×`, `515 req/s`): **`0.3164`** SLO viol (lowest vs. `0.3516–0.5110`).
   - `16 GB Physical Testbed vs. 24 GB Parameterized Simulation` ([gpu_mem_16gb_vs_24gb.csv](results/rtx5060ti/gpu_mem_16gb_vs_24gb.csv)): Physical hardware is a **16 GB RTX 5060 Ti** (not 24 GB); parameterized capacity simulation (`gpu_mem_limit_gb = 24.0`) gives identical `ResNet-50` bounds (`max_feasible_g = 6`, `0.0113` SLO viol) because compute saturates at `~2 GB` before 16 GB or 24 GB fills.

---

## 5. Exact Live Demo Playbook (What to Open, What to Run, & In What Order)

### Step 0: One-Time Setup on Your Demo Laptop (Before Entering the Room)
```bash
git clone https://github.com/01fe24bci119/gpu-autoscaling-project.git
cd gpu-autoscaling-project
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Step 1: Open These 3 Windows Before Sir Starts
1. **Window 1 — PowerPoint:** Open [GPU_Autoscaling_Presentation.pptx](GPU_Autoscaling_Presentation.pptx) on Slide 1.
2. **Window 2 — Interactive Dashboard (`Terminal 1`):**
   ```bash
   python dashboard/app.py
   ```
   Leave this terminal running and open **`http://127.0.0.1:8500`** in Chrome/Edge!
3. **Window 3 — Second Terminal (`Terminal 2`):** Ready inside `gpu-autoscaling-project` (with `.venv` activated) for live CLI proof if Sir asks to see code/scripts run directly.

---

### Step 2: Exact Order to Present & Demo (Follow 1 → 6)

1. **Slides 1–8 (`GPU_Autoscaling_Presentation.pptx`, ~3 min):**
   - Explain the CPU–GPU coupling problem, shared-GPU saturation, two-timescale formulation, and RQ1/RQ3 conformal forecasting.
2. **Switch to Browser → Dashboard Tab 2 (`Live CPU–GPU Coupling Demo`, ~1.5 min):**
   - Click **`Run Live: sample_447.jpg (447×447)`** → wait 1–2s for the bars to appear.
   - Then click **`Run Live: sample_1920.jpg (1920×1080)`** → wait 1–2s.
   - **Point at the green comparison banner & bars:** *"Sir, this just ran real PyTorch inference live on this laptop. CPU decode+preprocess jumped ~7–8× on the 1080p photo while GPU inference stayed flat—proving why GPU-only autoscalers get fooled."*
3. **Dashboard Tab 1 (`Live Kubernetes (k3s) Results`, ~1 min):**
   - Point at the top KPI cards (`SLO Violation`, `Mean P99`, `GPU Energy/Req`, `Simulator Error`) and the 6-policy bar charts + 90-second repeated trial table.
   - Say: *"These are real measurements from our lab RTX 5060 Ti `k3s` cluster with NVIDIA time-slicing and Prometheus."*
4. **Dashboard Tab 3 (`Shared-GPU Curves`) & Tab 4 (`RQ1 / RQ3 & Simulator Validation`, ~1 min):**
   - Tab 3: Show `ResNet-50` saturating at `g=4..5` (`1.47×`) vs. `ViT-B/16` saturating immediately at `g=1..2` (`1.02×`).
   - Tab 4: Point at the 5-seed `95%` & `99%` coverage table (real Azure 2019), RQ3 ablation, `0.218%` throughput simulator error, and 16 GB vs. 24 GB VRAM check.
5. **Dashboard Tab 5 (`Two-Timescale Operator Trace`, ~45 sec):**
   - Click **`Run Live Forecaster + Controller Trace`** → show the step-by-step `(g, c)` scaling table running live on the real Azure Functions 2019 trace.
6. **Optional Terminal 2 Proof (if Sir asks for raw CLI scripts, ~1 min):**
   Run these two commands in order:
   ```bash
   # 1. Raw RQ1 & RQ3 validation suite (5 seeds, 95% & 99%, real Azure 2019)
   python prediction/validate_rq1_rq3.py

   # 2. Raw Kubernetes operator dry-run + multi-node simulator (3 nodes, 20s node boot)
   python kubernetes/controller_operator.py --smoke-test --profile rtx5060ti --train-trace results/rtx5060ti/workloads/azure_real_trace.csv
   python autoscaling/simulator.py --profile rtx5060ti --max-nodes 3 --node-provision-s 20 --scale-trace 2.2 --workloads-dir results/rtx5060ti/workloads --out /tmp/demo_sim.csv
   ```
7. **Finish on Slide 12 (`GPU_Autoscaling_Presentation.pptx`):** Summarize the 4 contributions and ask for questions.

---

## 6. 18 Anticipated Viva Questions & Sharp Answers

1. **Q: Why did you choose a two-timescale architecture instead of scaling CPU and GPU together on the same 1-second loop?**
   *A:* GPU pods take longer to initialize CUDA and load weights (`L_g`) than CPU pods (`L_c`), and frequent GPU pod churn causes latency spikes and VRAM waste. Committing GPU replicas slowly ahead of $t + L_g$ with hysteresis while correcting CPU every step at $t + L_c$ handles resolution shifts without GPU flapping.

2. **Q: Explain the CPU–GPU coupling bottleneck in one concrete example from your data.**
   *A:* Switching from `447×447` to `1920×1080` images increased CPU decode+preprocess time **7.79×** (`2.31 → 18.02 ms` on RTX 5060 Ti `ResNet-50`), while GPU kernel time stayed flat (`2.55 → 2.83 ms`). Throughput collapsed `3.84×` and GPU utilization fell from `36.3%` to `11.5%`—making a GPU-utilization scaler think the GPU is idle.

3. **Q: Why does shared-GPU throughput saturate sub-linearly instead of scaling linearly?**
   *A:* Co-located pods share the same physical GPU SMs, L2 cache, and memory bandwidth via NVIDIA time-slicing. Context switching and SM contention cause per-kernel latency to rise `3.21×` (`2.96 → 9.50 ms` at `g=6`), capping `ResNet-50` speedup at `1.47×` (`g=5`).

4. **Q: Why did `ViT-B/16` saturate at `g=1..2` (`1.02×`) while `ResNet-50` scaled to `g=4..5` (`1.47×`)?**
   *A:* Vision Transformer self-attention uses dense matrix multiplications that already saturate GPU SMs at a single replica (`~73%` util at `g=1, c=4`), leaving almost no idle compute for co-located replicas.

5. **Q: How did you fix the initial `291.9 ms` GPU transfer bottleneck?**
   *A:* We pre-allocated pinned host memory (`pin_memory=True`) and pinned all CUDA calls to a single warmed OS thread (`ThreadPoolExecutor(max_workers=1)`), eliminating per-request pinned allocation and cross-thread default-stream stalls and cutting transfer call delay to `0.02–0.20 ms`.

6. **Q: What is Conformal Calibration (RQ1) and why not just use the raw quantile MLP output?**
   *A:* Neural quantile regressors trained with pinball loss lack finite-sample coverage validity (`Uncalibrated` achieved only `59.1%` on `azure_real` and `19.0%` on `ramp`). The system uses joint conformal calibration to target specified coverage levels ($1-\varepsilon$) under exchangeability, and we evaluate its empirical coverage across workloads, bursts, and distribution shifts using adaptive PID margin updates.

7. **Q: Why take `max` across CPU and GPU normalized residuals instead of calibrating CPU and GPU separately?**
   *A:* Calibrating CPU and GPU marginally at $1-\varepsilon$ only bounds each resource alone; the simultaneous probability $\Pr[W_{\text{cpu}} \le U_{\text{cpu}} \wedge W_{\text{gpu}} \le U_{\text{gpu}}]$ can drop to $1 - 2\varepsilon$. Taking the max normalized residual over both dimensions calibrates the *joint* event directly.

8. **Q: Why does `JointConformalForecaster` predict residual deltas ($\Delta Y = Y - Y_{t-1}$) and clip standardized inputs?**
   *A:* Without target scaling and residual anchoring, non-stationary workloads like `ramp` (where load climbs beyond training levels and `p_highres` jumps `4.8×`) caused `+19σ` feature extrapolations and `1,573+` GPU MAE. Predicting normalized $\Delta Y$ with `[-4, 4]` feature clipping reduced `ramp` GPU MAE **59×** (`1573.7 → 26.66`) and halved light-load GPU over-provisioning.

9. **Q: How does your RQ3 adaptation adjust $\varepsilon$ and per-resource safety margins differently?**
   *A:* Global $\alpha_t$ ($\varepsilon_{\text{eff}}$) adapts via Adaptive Conformal Inference (`alpha_t + gamma*(eps - err) - burst_boost`), while separate PID trackers (`q_cpu_pid`, `q_gpu_pid`) expand only on the resource that actually missed (`y_cpu > u_cpu` vs. `y_gpu > u_gpu`). On `ramp`, this recovers `95.62%` coverage (`0.4793` SLO viol) while keeping GPU intervals tighter (`87.86` vs. `89.78`) than shared PID.

10. **Q: Why did `K8s_TwoTimescaleOperator_InCluster_V2` use `1,369 MB` VRAM vs. `2,038 MB` in `V1`?**
    *A:* `V1` used the unnormalized forecaster which blew up uncertainty bounds and scaled to all `6` GPU pods (`2,038 MB`). `V2` (with residual target normalization) provisioned at most `3` GPU pods (`1,369 MB`, **32.8% less VRAM**), lowered tail P99 from `791.7 ms` to `638.6 ms`, cut mean P99 to `184.8 ms`, and used less GPU power (`38.6 W`) than even `HPA` (`39.8 W`).

11. **Q: How does the Kubernetes operator talk to the cluster in real time?**
    *A:* `JointAutoscalingOperator` runs as an in-cluster Deployment with a RBAC `Role` granting `get/list/watch/patch/update` on `apps/deployments` and `deployments/scale`. Every 1s it queries Prometheus HTTP API (`/api/v1/query`), runs `fc_slow` and `fc_fast`, and calls `AppsV1Api.patch_namespaced_deployment_scale`.

12. **Q: What is the difference between NVIDIA time-slicing and MPS, and why did you use time-slicing?**
    *A:* Time-slicing (`nvdp/nvidia-device-plugin`) multiplexes GPU time across pods natively in Kubernetes without shared MPS daemon failure coupling, and our proposal explicitly specified *"NVIDIA device-plugin time-slicing, or MPS where the GPU and driver support it."*

13. **Q: Your proposal mentioned a 24 GB GPU, but you ran on 16 GB (RTX 5060 Ti) and 4 GB (RTX 2050). Does that invalidate anything?**
    *A:* No—and we distinguish them explicitly: our **physical testbed** uses a **16 GB RTX 5060 Ti** (and preserved **4 GB RTX 2050**), whereas the **24 GB evaluation** in [gpu_mem_16gb_vs_24gb.csv](results/rtx5060ti/gpu_mem_16gb_vs_24gb.csv) is a **parameterized capacity/simulation analysis** (`gpu_mem_limit_gb = 24.0`), not a physical 24 GB hardware test. For `ResNet-50` (`~2.0 GB` at `g=6`) and `ViT-B/16` (`~1.9 GB` at `g=3`), GPU compute saturates long before 16 GB or 24 GB fills up.

14. **Q: Why was your local GPU startup ~2.5–3.5 s when the proposal said "tens of seconds"?**
    *A:* `ResNet-50` weights (`98 MB`) cached on local NVMe load in `2.51 s` (`ViT-B/16` in `~3.06 s`). Multi-tens-of-seconds delays occur when provisioning whole new GPU nodes (`node_provision_sec = 20–30 s`), which we explicitly model in our multi-node simulator.

15. **Q: Why didn't you deploy a separate 3rd pod for post-processing?**
    *A:* Post-processing (`softmax` + `topk(5)`) takes `<0.2 ms` of CPU time. Adding a 3rd HTTP microservice hop would add `1–3 ms` of network serialization overhead for `<0.2 ms` of work, so we keep it inside `gpu_server_api.py` and explicitly measure `postprocess_ms`.

16. **Q: Why do all policies still have ~48%–76% SLO violations on the synthetic `burst` trace in `simulator.py`?**
    *A:* The `4.2×` `burst` trace peaks at **`474 req/s`**, which exceeds the physical single-node RTX 5060 Ti saturation ceiling (`mu_g(5) = 394.81 req/s`). Queueing is physically unavoidable above `395 req/s` on one GPU—which is precisely why multi-node scaling (`max_nodes = 3`) is needed and studied in Section 4.3 of `RESEARCH_VALIDATION.md`.

17. **Q: How did you validate that your simulator matches the real GPU testbed?**
    *A:* `autoscaling/validate_testbed.py` replays the exact same trace against live split CPU+GPU services (`Fixed(1,1)`) and against the simulator (`results/rtx5060ti/simulator_vs_testbed.csv`), confirming nearly identical mean throughput (`108.81` live vs. `108.85 req/s` sim) and calibrating latency and power coefficients directly from hardware measurements.

18. **Q: What are the main limitations and next steps for future work?**
    *A:* (1) Multi-node node provisioning was evaluated in the calibrated simulator (as planned) rather than a multi-node physical GPU cluster; (2) real Azure Functions 2019 traces lack image resolutions so `p_highres` was overlaid synthetically; (3) future extensions include dynamic GPU request batching, physical 24 GB / multi-node testing, MPS comparisons, and LLM prefill–decode pipelines.
