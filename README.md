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

## 2. Key Results So Far (RTX 2050 Testbed + Validated Simulator)

- **Fixed GPU memory-transfer bottleneck:** Reduced CPU-to-GPU transfer call delay from `291.9 ms` down to `0.10–0.20 ms` using pinned host memory and a dedicated GPU worker thread.
- **Confirmed CPU–GPU coupling:** Moving from `447×447` to `1920×1080` images increased CPU work by `6.8×` (`5.26 ms → 35.74 ms`) while GPU model inference stayed flat (`~14.5 ms`).
- **Calibrated demand forecasting (`prediction/forecaster.py`):** Achieved `97.8%–100%` prediction coverage across smooth, ramp, and sudden-burst traffic (vs. `89.6%` without adaptive burst calibration).
- **Autoscaler vs. 5 baselines (`autoscaling/simulator.py`):** On Azure-like traffic, our `TwoTimescaleJoint` controller achieved **0% SLO latency violations** and the lowest P99 latency (`60.75 ms` vs. `199.48 ms` for Kubernetes HPA and `307.62 ms` for KEDA), and beat all baselines on sudden bursts.

---

## 3. Project Folder Guide

| Folder | What's Inside |
|---|---|
| `inference/` | AI image APIs: single-service (`api.py`) and split CPU (`cpu_preprocess_api.py`) + GPU (`gpu_server_api.py`) services with `/metrics` |
| `monitoring/` | Live CPU, RAM, GPU utilization, VRAM, and power/energy collector (`telemetry.py`) |
| `workload/` | Load testers (`benchmark_api.py`, `multi_replica_bench.py`), traffic trace generator (`trace_generator.py`), and live replay (`trace_replay.py`) |
| `prediction/` | Joint CPU–GPU demand forecaster with adaptive conformal calibration (`forecaster.py`) |
| `autoscaling/` | Two-timescale controller (`controller.py`), 5 baseline policies (`baselines.py`), simulator (`simulator.py`), and live validation (`validate_testbed.py`) |
| `kubernetes/` | Kubernetes deployment manifests (`deployments.yaml`), GPU time-slicing config, Prometheus config, and autoscaling operator (`controller_operator.py`) |
| `results/` | Collected CSV datasets and PNG charts (`results/charts/`) |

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

# 4. Evaluate the demand forecaster, autoscaling policies, and regenerate charts
python prediction/forecaster.py
python autoscaling/simulator.py
python results/generate_charts.py
```
Results and charts are saved inside `results/` and `results/charts/`.

### Step 4: Test the Autoscaling Controller (Dry-Run)
```bash
python kubernetes/controller_operator.py --smoke-test
```

### Step 5: Deploy on a Linux Kubernetes (`k3s`) GPU Cluster
```bash
docker build -t gpu-autoscaling-inference:latest .
kubectl apply -f kubernetes/nvidia-time-slicing-config.yaml
kubectl apply -f kubernetes/deployments.yaml
kubectl apply -f kubernetes/prometheus-servicemonitor.yaml

# Start the live two-timescale autoscaler (point --prom-url to your Prometheus service)
python kubernetes/controller_operator.py --prom-url http://<prometheus-host>:9090
```
