# Smart CPU–GPU Autoscaling for AI Image Services on Shared GPUs

**Research Title:** *Two-Timescale, Uncertainty-Aware Joint CPU–GPU Autoscaling for Inference Pipelines on a Shared GPU in Kubernetes*

---

## 1. What Is This Project About? (Plain-English Overview)

When you upload an image to an AI app (for example, to recognize objects in a photo), two different computer chips do the work:
1. **The CPU** opens the image, decodes it, and resizes it.
2. **The GPU** runs the AI model (`ResNet-50`) and predicts what is in the image.

### Why standard cloud autoscalers struggle
- **CPU and GPU depend on each other:** A high-resolution photo (`1920×1080`) makes the CPU work nearly **7× harder** than a smaller photo (`447×447`), while the GPU does the same amount of work. If the CPU slows down, the GPU sits idle—and standard autoscalers mistakenly think the GPU isn't busy and turn off GPU workers!
- **Sharing one GPU causes crowding:** Putting multiple AI workers on the same GPU does **not** double or triple speed. On our RTX 2050 tests:
  - 1 GPU worker: `62.8 req/s`
  - 2 GPU workers: `96.7 req/s` (`1.54×`, not `2×`)
  - 3 GPU workers: `100.7 req/s` (`1.60×`, almost saturated)
- **GPU workers start slowly, CPU workers start quickly:** Starting a new GPU worker takes longer (loading CUDA and AI model weights) than starting a CPU worker. Waiting until traffic spikes before adding a GPU worker causes slow responses.

### What our system does
Our autoscaler acts like a smart traffic manager with **two reaction speeds**:
1. **Slow Planner (GPU):** Forecasts incoming demand **6 seconds ahead** (with a calibrated safety margin for uncertainty) and adds/removes GPU workers early, respecting GPU memory limits.
2. **Fast Corrector (CPU):** Adjusts CPU image-processing workers **2 seconds ahead** as traffic or image sizes shift, preventing CPU bottlenecks without wasting expensive GPU memory.

---

## 2. Key Verified Results (RTX 5060 Ti + Live `k3s` + Preserved RTX 2050 Baseline)

Full technical details and tables are documented in [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) and [results/rtx5060ti/RESEARCH_VALIDATION.md](results/rtx5060ti/RESEARCH_VALIDATION.md).

- **Fixed GPU memory-transfer bottleneck:** Reduced CPU-to-GPU transfer call delay from `291.9 ms` down to `0.02–0.20 ms` using pinned host memory and a dedicated GPU worker thread.
- **Confirmed CPU–GPU coupling across 2 vision models:** Moving from `447×447` to `1920×1080` images increased CPU decode+preprocess work by **`6.8×`** (`5.26 → 35.74 ms`, RTX 2050 `ResNet-50`), **`7.79×`** (`2.31 → 18.02 ms`, RTX 5060 Ti `ResNet-50`), and **`6.81×`** (`2.55 → 17.35 ms`, RTX 5060 Ti `ViT-B/16`) while GPU kernel inference stayed flat (`~2.6–2.8 ms` / `~6.2–6.4 ms`), starving GPU utilization.
- **Measured shared-GPU saturation $\mu_g(g)$:**
  - RTX 2050 (`ResNet-50`, `g=1..3`): `62.83 → 96.71 → 100.72 req/s` (`1.60×`).
  - RTX 5060 Ti (`ResNet-50`, `g=1..6`): `268.36 → 301.41 → 367.70 → 391.13 → 394.81 (1.47× peak) → 389.32 req/s` (saturating at `2.0 GB` VRAM, well below `16 GB`).
  - RTX 5060 Ti (`ViT-B/16`, `g=1..3`): `141.78 → 144.17 → 144.86 req/s` (`1.02×` saturation).
- **RQ1 & RQ3 Calibrated Forecasting (`prediction/forecaster.py`, `prediction/validate_rq1_rq3.py`):**
  - On the **real Microsoft Azure Functions 2019 Day-1 trace** (`azure_real_2019`), `JointAdaptiveRQ3` calibrated cleanly across `0.80 / 0.90 / 0.95 / 0.99` targets (`83.94% / 94.16% / 97.08% / 97.81%` vs. `49.64%–61.31%` uncalibrated; `100.0%` at `0.99` on `burst`).
  - Across **5 seeds (`42..46`) at `99%` and burst regimes** (`rq1_multiseed_99_burst.csv`), `JointAdaptiveRQ3` achieved **`100.00% ± 0.00%`** (`azure_like`), **`98.83% ± 0.58%`** (`azure_real`, `3.3×` lower variance than static conformal), and **`99.71% ± 0.36%`** overall / **`99.26% ± 1.48%`** burst-only (`burst` at `99%` target, narrower than static).
  - Under resolution shift (`ramp`), per-resource RQ3 adaptation achieved **`95.62%`** coverage (vs. `71.53%` static and `68.61%` independent marginal) while avoiding unnecessary GPU interval inflation (`0.4793` SLO viol).
- **Single-Node & Multi-Node Simulator + Validation (`autoscaling/simulator.py`, `autoscaling/validate_testbed.py`):**
  - **60 s live testbed vs. simulator check (`simulator_vs_testbed_errors.csv`):** Strong throughput agreement (**`0.218%` MAPE**, `0.343 req/s` MAE) and `0.008` SLO violation error, while P99 latency still has meaningful error (`26.33 ms` median absolute error, `35.64 ms` MAE) due to unmodeled stochastic HTTP tail jitter.
  - On RTX 2050 `azure_like`, `TwoTimescaleJoint` achieved **`0%` SLO violations** and lowest P99 (`60.75 ms` vs. `199.48 ms` HPA and `307.62 ms` KEDA).
  - On RTX 5060 Ti `azure_real_2019` (single-node and `3`-node multi-node with `20 s` node provisioning delay), `TwoTimescaleJoint` achieved the **lowest SLO violation rate** across all 6 policies (`0.0113` single-node; `0.3164` multi-node).
- **Live Kubernetes (`k3s`) Benchmarks (`results/rtx5060ti/k8s_all_policies.csv`, `k8s_90s_summary.csv`):**
  - Deployed on `k3s v1.37.3+k3s1` with `nvdp/nvidia-device-plugin` time-slicing (`nvidia.com/gpu: 8`), Prometheus, and in-cluster [kubernetes/operator.yaml](kubernetes/operator.yaml) on the **16 GB RTX 5060 Ti** lab workstation (with `24 GB` from the proposal evaluated via parameterized capacity/simulation sensitivity rather than physical 24 GB hardware).
  - Over a **45 s live burst** (`3,286` requests, `0` errors), `K8s_TwoTimescaleOperator_InCluster_V2` achieved the **lowest mean SLO violation rate (`0.1796`, 32.4% lower than `HPA` `0.2656` and 48.4% lower than `KEDA` `0.3481`)**, **lowest mean P99 (`184.76 ms` vs. `218.50–311.04 ms`)**, **highest throughput (`69.24 req/s`)**, and **lowest GPU energy (`0.5584 J/req`, `38.60 W`)**.
  - Over **90 s multi-regime live runs** (`5,564` requests/trial, `0` errors; **3 trials** for `TwoTimescaleJoint` & `HPA`, **1 baseline trial each** for `MagicScalerStyle` & `KEDA`), `TwoTimescaleJoint` achieved the **lowest GPU energy (`0.6697 ± 0.0158 J/req`)** and **power (`38.99 ± 0.92 W`)**, and outperformed `MagicScalerStyle` (`0.1814`) and `KEDA` (`0.2970`) on SLO violation rate, while **`HPA` achieved a lower SLO violation rate (`0.1437 ± 0.0036` vs. `0.1646 ± 0.0053`)** by holding `mean_c = 2.37` CPU pods warm between waves via cooldown.

---

## 3. Project Folder Guide

| Folder | What's Inside |
|---|---|
| `inference/` | AI image APIs (`api.py`), split CPU (`cpu_preprocess_api.py`) + GPU (`gpu_server_api.py`) services with `/metrics`, and multi-model loader (`model_registry.py`: `resnet50`, `vit_b_16`) |
| `monitoring/` | Live CPU, RAM, GPU utilization, VRAM, and power/energy collector (`telemetry.py`) |
| `workload/` | Load testers (`benchmark_api.py`, `multi_replica_bench.py`), synthetic & real Azure trace generator (`trace_generator.py`), and live replay (`trace_replay.py`) |
| `prediction/` | Residual joint quantile forecaster with adaptive per-resource conformal calibration (`forecaster.py`) and RQ1/RQ3 validation suite (`validate_rq1_rq3.py`) |
| `autoscaling/` | Two-timescale controller (`controller.py`), 5 baseline policies (`baselines.py`), single/multi-node simulator (`simulator.py`), and live validation (`validate_testbed.py`) |
| `kubernetes/` | Kubernetes deployment manifests (`deployments.yaml`, `operator.yaml`), GPU time-slicing config, Prometheus config, and autoscaling operator (`controller_operator.py`) |
| `dashboard/` | Interactive 5-tab FastAPI presentation & live laptop demo (`app.py`, port `8500`) |
| `results/` | Preserved RTX 2050 CSVs/PNGs (`results/`) and RTX 5060 Ti + `ViT-B/16` + real Azure + live `k3s` datasets & charts (`results/rtx5060ti/`) |

---

## 4. Step-by-Step Instructions to Run

### Prerequisites
- Python 3.10+
- An NVIDIA GPU with CUDA drivers installed (check by running `nvidia-smi` in a terminal)
- *(Optional, for cluster deployment)* Docker + Kubernetes (`k3s` on Linux or `minikube`)

### Step 1: Download the project and set up Python
```bash
git clone https://github.com/01fe24bci119/gpu-autoscaling-project.git
cd gpu-autoscaling-project

python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/Mac:
# source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```
*(Note: On first run, PyTorch will automatically download the ~98 MB ResNet-50 model weights.)*

### Step 2: Try the AI Image API on your GPU
Start the inference server:
```bash
python -m uvicorn inference.api:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000/docs`** in your web browser, click **`POST /predict`** → **Try it out** → upload any image → **Execute** to see the top-5 predictions and timing breakdown.

### Step 3: Run the Experiments & Charts Locally
```bash
# 1. Measure single-replica API performance (10 requests)
python workload/benchmark_api.py --spawn-server --requests 10 --concurrency 1

# 2. Measure shared-GPU saturation across 1, 2, and 3 co-located GPU replicas
python workload/multi_replica_bench.py --max-g 3 --requests 90 --conc-per-replica 4

# 3. Generate workload traces (or pass --azure-csv path/to/azure.csv for real traces)
python workload/trace_generator.py --length-s 300 --scale-rps 0.85

# 4. Evaluate the demand forecaster, RQ1/RQ3 validation, autoscaling policies, and charts
python prediction/forecaster.py
python prediction/validate_rq1_rq3.py
python autoscaling/simulator.py
python results/generate_charts.py

# 5. Launch the interactive presentation & live inference dashboard (http://127.0.0.1:8500)
python dashboard/app.py
```
Results and charts are saved inside `results/` (`results/rtx5060ti/` for RTX 5060 Ti).

### Step 4: Test the Autoscaling Controller (Dry-Run)
```bash
python kubernetes/controller_operator.py --smoke-test --profile rtx5060ti
```

### Step 5: Deploy on a Linux Kubernetes (`k3s`) GPU Cluster
```bash
docker build -t localhost:5000/gpu-autoscaling-inference:latest .
docker push localhost:5000/gpu-autoscaling-inference:latest
kubectl apply -f kubernetes/nvidia-time-slicing-config.yaml
kubectl apply -f kubernetes/deployments.yaml
kubectl apply -f kubernetes/prometheus-servicemonitor.yaml
kubectl apply -f kubernetes/prometheus-server.yaml
kubectl apply -f kubernetes/operator.yaml
```
