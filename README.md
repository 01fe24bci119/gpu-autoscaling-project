# Smart CPU–GPU Autoscaling for AI Image Services

**Research Title:** *Two-Timescale, Uncertainty-Aware Joint CPU–GPU Autoscaling for Inference Pipelines on a Shared GPU in Kubernetes*

> **In one sentence:** This project builds a smart "traffic manager" for AI image-recognition apps so they stay fast during sudden traffic spikes, never waste expensive GPU memory, and use less electricity—tested both in simulation and on a live Kubernetes (`k3s`) cluster.

**Detailed Technical Docs:** [Project Documentation](PROJECT_DOCUMENTATION.md) · [RTX 5060 Ti Validation Report](results/rtx5060ti/RESEARCH_VALIDATION.md)

---

## 1. What Is This Project About? (Plain-English Story)

Imagine uploading a photo to an AI app (for example, to identify an object in an image). Behind the scenes, two completely different computer chips do the work in order:

1. **The CPU (the "Prep Chef"):** Opens the image file, decodes it, and resizes it into numbers the AI can read.
2. **The GPU (the "AI Brain"):** Runs the AI model (`ResNet-50` or `ViT-B/16`) on those numbers and predicts what is in the picture.

In cloud systems (like Kubernetes), an **autoscaler** automatically adds or removes worker copies ("pods") as user traffic goes up or down.

### Why existing cloud autoscalers fail here
- **They watch the CPU and GPU separately:** A large `1920×1080` photo makes the CPU work **6.8×–7.8× harder** than a smaller `447×447` photo, while the GPU does the exact same amount of work. If the CPU gets stuck prepping big photos, the GPU sits around waiting—and standard autoscalers falsely think *"the GPU isn't busy, let's turn off GPU workers!"*, making delays even worse.
- **Sharing one GPU causes traffic jams:** Putting 2 or 3 AI workers on the same physical GPU does **not** make it 2× or 3× faster. The GPU's compute lanes get crowded long before its memory fills up.
- **GPU workers take longer to wake up than CPU workers:** Starting a GPU worker requires loading CUDA and AI model weights (`~2.5 s` locally; tens of seconds if adding a new server node), whereas CPU workers start faster (`~1.5 s`). Waiting until traffic is already overloaded guarantees slow responses.
- **Guessing traffic without a safety margin fails during bursts:** If a traffic forecast doesn't adjust its safety buffer during sudden surges or sudden shifts to high-resolution photos, the system either misses latency deadlines or wastes GPU resources.

---

## 2. Project Objectives

1. **Measure real CPU–GPU bottlenecks & GPU sharing limits** on real hardware (`RTX 5060 Ti` 16 GB + preserved `RTX 2050` 4 GB baseline) across two vision AI models (`ResNet-50` and `ViT-B/16`).
2. **Eliminate hidden data-transfer stalls** between CPU memory and GPU memory inside the inference server.
3. **Build a demand forecaster with calibrated safety margins (`RQ1` & `RQ3`)** that predicts both CPU and GPU work ahead of time and adapts automatically when traffic bursts or image sizes change.
4. **Design a Two-Timescale Joint Autoscaler (`RQ2`)** that plans slow GPU scaling early while adjusting fast CPU scaling continuously, respecting GPU memory limits and shared-GPU crowding.
5. **Validate end-to-end against 5 industry-style baselines** (`HPA`, `KEDA`, `PointHeadroom`, `IndependentQuantile`, `MagicScalerStyle`) in a calibrated simulator (1-node & 3-node) and on a **live Kubernetes (`k3s`) GPU cluster**.

---

## 3. Gaps in Existing Systems & How We Solved Them

| What Was Broken (The Gap) | Why It Hurts Users | How Our Project Fixes It | Verified Proof |
|---|---|---|---|
| **Slow CPU-to-GPU memory handoff** | Sending each image from normal CPU RAM to GPU memory stalled the server | Pre-allocated "pinned" memory + one dedicated GPU worker thread ([inference/api.py](inference/api.py)) | Transfer delay cut from **`291.9 ms`** down to **`0.02–0.20 ms`** |
| **Blindness to image-size shifts** | High-res photos (`1920×1080`) overload CPUs while starving GPUs (`6.8×–7.8×` more CPU work) | Split pipeline ([cpu_preprocess_api.py](inference/cpu_preprocess_api.py) + [gpu_server_api.py](inference/gpu_server_api.py)) tracking CPU and GPU demand separately | Prevented false GPU scale-down under high-res load |
| **Naive GPU sharing assumptions** | Standard scalers assume 3 GPU copies = 3× speed, causing severe slowdown | Measured real shared-GPU curve $\mu_g(g)$ and built it directly into the planner ([controller.py](autoscaling/controller.py)) | `ResNet-50` peaks at `1.47×` (`g=5`, `2 GB` VRAM); `ViT-B/16` saturates at `1.02×` (`g=2`) |
| **Single-speed reaction** | Reacting too late misses deadlines; reacting only on slow forecasts wastes pods | **Two-Timescale Control:** Slow Planner looks $L_g$ ahead for GPUs; Fast Corrector adjusts CPUs every step ($L_c$) | **Lowest SLO violations (`0.1796`)** and **lowest energy (`0.5584 J/req`)** in live `k3s` 45 s burst |
| **Uncalibrated / static forecasts** | Forecasts break on sudden bursts or resolution changes (`49%–71%` accuracy) | Residual normalization + **per-resource adaptive conformal & PID safety margins** ([forecaster.py](prediction/forecaster.py)) | **`97.81%–100%`** joint coverage at `0.99` target on real Azure 2019 & burst traces; **`95.62%`** on resolution shifts |
| **Simulation-only papers** | Many autoscaling ideas are never tested on real Kubernetes clusters | Built a real Kubernetes operator ([controller_operator.py](kubernetes/controller_operator.py)) with Prometheus + NVIDIA GPU time-slicing | Verified live on `k3s v1.37.3` with `0` errors across all 6 policies (`45 s` & `90 s` runs) |

---

## 4. How Our Smart Traffic Manager Works

```mermaid
flowchart LR
    Client["1. Users Upload Photos"] --> CPU["2. CPU Prep Workers (c pods)"]
    CPU -->|"Prepped Image Tensors"| GPU["3. Shared-GPU AI Workers (g pods)"]
    CPU -.->|"Live speed & queue metrics"| Prom["4. Prometheus Monitor (every 1s)"]
    GPU -.->|"Live speed & queue metrics"| Prom
    Prom -->|"Recent traffic & image sizes"| Forecaster["5. Demand Forecaster + Safety Margin"]
    Forecaster -->|"Forecast Lg seconds ahead"| Slow["6a. Slow Planner (Adds/removes GPU pods)"]
    Forecaster -->|"Forecast Lc seconds ahead"| Fast["6b. Fast Corrector (Adds/removes CPU pods)"]
    Slow -->|"Scales GPU safely within VRAM"| GPU
    Fast -->|"Prevents CPU bottlenecks"| CPU
```

- **Slow Planner (GPU):** Looks **ahead by $L_g$ seconds** (enough time for a GPU pod to warm up), adds a calibrated safety buffer for uncertainty, checks GPU memory limits and crowding ($\mu_g(g)$), and scales GPU workers early.
- **Fast Corrector (CPU):** Checks every second with a shorter **ahead window ($L_c < L_g$)** and adjusts CPU image-prep workers right away whenever traffic or photo resolutions shift.

---

## 5. Step-by-Step Guide to Running Everything (No Experience Needed)

You do **not** need a Kubernetes cluster—or even an NVIDIA GPU—to explore the demo and results. Pick the path that matches what you want to do:

- **Path A (Easiest — Any Laptop):** Open the visual interactive dashboard in your browser.
- **Path B (Try the AI Yourself):** Start the AI image recognition server and upload a photo.
- **Path C (Re-run Research Experiments):** Run the benchmarks, forecaster, simulator, and chart generator.
- **Path D (Advanced — Linux + Kubernetes):** Deploy the full autoscaling system onto a `k3s` GPU cluster.

### First-Time Setup (Do This Once)

Open a **Terminal** (on Linux/Mac) or **PowerShell / Command Prompt** (on Windows), then run these commands one block at a time:

1. **Download the project folder and enter it:**
   ```bash
   git clone https://github.com/01fe24bci119/gpu-autoscaling-project.git
   cd gpu-autoscaling-project
   ```

2. **Create an isolated Python workspace** *(keeps this project's packages from interfering with anything else on your computer)*:
   ```bash
   python -m venv .venv
   ```
   Now turn that workspace on:
   - **On Linux or Mac:**
     ```bash
     source .venv/bin/activate
     ```
   - **On Windows:**
     ```bat
     .venv\Scripts\activate
     ```
   *(You will see `(.venv)` appear at the start of your command line—that means it worked.)*

3. **Install the required AI and web libraries:**
   - **If you have an NVIDIA GPU** *(run `nvidia-smi` first to verify your GPU driver works)*:
     ```bash
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
     pip install -r requirements.txt
     ```
     *(If you have an older CUDA driver, use `cu124` instead of `cu128`.)*
   - **If you do NOT have an NVIDIA GPU (regular laptop CPU only):**
     ```bash
     pip install torch torchvision
     pip install -r requirements.txt
     ```
   *(Note: The first time you run the AI model, PyTorch automatically downloads ~98 MB of pretrained `ResNet-50` weights.)*

---

### Path A: Launch the Interactive Visual Dashboard (Recommended First Step)

**What this does:** Starts a local website on your computer showing all project charts, hardware comparisons, live inference testing, and simulator demos—works on CPU or GPU.

```bash
python dashboard/app.py
```
**What you should see:** A message saying `Uvicorn running on http://127.0.0.1:8500`.
1. Open your web browser and go to **`http://127.0.0.1:8500`**.
2. Click through the 5 tabs to explore results or upload an image for a live prediction.
3. When finished, press `Ctrl + C` in the terminal to stop it.

---

### Path B: Try the AI Image Recognition API Yourself

**What this does:** Starts the standalone AI image-recognition web server ([inference/api.py](inference/api.py)) so you can upload any `.jpg` or `.png` photo and see what the AI thinks is in it, plus how many milliseconds the CPU and GPU each spent.

```bash
python -m uvicorn inference.api:app --host 127.0.0.1 --port 8000
```
**How to use it:**
1. Open **`http://127.0.0.1:8000/docs`** in your web browser.
2. Click **`POST /predict`** → click **Try it out** → upload any picture from your computer (or use [data/sample_447.jpg](data/sample_447.jpg)) → click **Execute**.
3. Scroll down to see the **top-5 object predictions** and the exact **CPU preprocessing vs. GPU inference times**.
4. Press `Ctrl + C` in the terminal when done.

---

### Path C: Re-run the Research Experiments & Charts

Each command below runs one stage of the research pipeline and saves CSV tables / PNG charts into `results/` (or `results/rtx5060ti/`):

1. **Test single-server speed (10 sample requests):**
   *Automatically starts the AI server, sends 10 image requests, records CPU/GPU timing, and shuts down cleanly.*
   ```bash
   python workload/benchmark_api.py --spawn-server --requests 10 --concurrency 1
   ```

2. **Measure shared-GPU crowding (`1`, `2`, and `3` AI workers sharing one GPU):**
   *Launches multiple GPU workers side-by-side to measure how throughput saturates as workers share the same GPU.* *(Requires an NVIDIA GPU.)*
   ```bash
   python workload/multi_replica_bench.py --max-g 3 --requests 90 --conc-per-replica 4
   ```

3. **Generate synthetic traffic traces (or convert a real Azure trace):**
   *Creates 300-second realistic traffic waves (`azure_like`, `burst`, `ramp`) in `data/workloads/`. Add `--azure-csv path/to/azure.csv` if you have the Microsoft Azure Functions Day-1 CSV.*
   ```bash
   python workload/trace_generator.py --length-s 300 --scale-rps 0.85
   ```

4. **Test the Demand Forecaster & Safety-Margin Calibration (`RQ1` & `RQ3`):**
   *Trains and evaluates the forecaster across calm, burst, resolution-shift, and Azure 2019 traces (`rq1_calibration_validation.csv`, `rq1_multiseed_99_burst.csv`, `rq3_adaptation_ablation.csv`).*
   ```bash
   python prediction/validate_rq1_rq3.py
   ```

5. **Compare all 6 autoscaling policies in the calibrated RTX 5060 Ti simulator:**
   *Replays real hardware and synthetic traces through our Two-Timescale Joint controller vs. `HPA`, `KEDA`, `PointHeadroom`, `IndependentQuantile`, and `MagicScalerStyle`, saving `results/rtx5060ti/policy_comparison.csv`.*
   ```bash
   python autoscaling/simulator.py --profile rtx5060ti \
     --workloads-dir results/rtx5060ti/workloads \
     --hardware-trace results/rtx5060ti/hardware_trace_replay.csv \
     --out results/rtx5060ti/policy_comparison.csv
   ```
   *(Omit `--profile rtx5060ti ...` to run the preserved RTX 2050 baseline profile.)*

6. **Regenerate the PNG charts from the saved CSV results:**
   ```bash
   python results/generate_charts.py --results-dir results/rtx5060ti \
     --charts-dir results/rtx5060ti/charts --hardware-label "RTX 5060 Ti"
   ```

---

### Path D: Run the Autoscaling Controller & Deploy to Kubernetes (`k3s`, Optional)

#### 1. Safe Offline Dry-Run Test (No Kubernetes Cluster Required)
**What this does:** Simulates the Kubernetes controller reading traffic and computing scaling decisions without touching any real cluster.
```bash
python kubernetes/controller_operator.py --smoke-test --profile rtx5060ti
```

#### 2. Deploy to a Live Linux `k3s` GPU Cluster
*Prerequisites: Linux machine with `docker`, `k3s`, NVIDIA Container Toolkit, and a local container registry on `localhost:5000`.*

```bash
# 1. Package our AI inference code into a container image and upload it to the local registry
docker build -t localhost:5000/gpu-autoscaling-inference:latest .
docker push localhost:5000/gpu-autoscaling-inference:latest

# 2. Allow up to 8 Kubernetes pods to share 1 physical NVIDIA GPU (time-slicing)
kubectl apply -f kubernetes/nvidia-time-slicing-config.yaml

# 3. Start the split CPU preprocessor and GPU model server pods
kubectl apply -f kubernetes/deployments.yaml

# 4. Start Prometheus so it measures live pod speed and queues every 1 second
kubectl apply -f kubernetes/prometheus-servicemonitor.yaml
kubectl apply -f kubernetes/prometheus-server.yaml

# 5. Launch our Two-Timescale Joint Autoscaling Operator inside the cluster
kubectl apply -f kubernetes/operator.yaml
```

---

## 6. Key Verified Results (At a Glance)

*(Quick metric guide: **SLO Violation Rate** = fraction of requests slower than the `150 ms` deadline, **lower is better**; **P99 Latency** = speed of the slowest 1% of requests, **lower is better**; **Energy (J/req)** = electricity used by the GPU per image, **lower is better**.)*

### Live Kubernetes (`k3s`) 45-Second Traffic Burst (`3,286` images, `0` errors)
From [k8s_all_policies.csv](results/rtx5060ti/k8s_all_policies.csv) on the RTX 5060 Ti (`16 GB`) cluster:

| Autoscaler Policy | Speed (images/sec) | Slowest 1% Latency (Mean P99) | Missed-Deadline Rate (SLO Viol) | GPU Energy (J/image) |
|---|---:|---:|---:|---:|
| `HPA` (standard Kubernetes) | `65.69` | `291.93 ms` | `26.56%` (`0.2656`) | `0.5935` |
| `KEDA` (queue-based) | `66.60` | `311.04 ms` | `34.81%` (`0.3481`) | `0.5981` |
| `PointHeadroom` | `67.78` | `245.99 ms` | `24.20%` (`0.2420`) | `0.6041` |
| `IndependentQuantile` | `67.07` | `266.88 ms` | `27.89%` (`0.2789`) | `0.6200` |
| `MagicScalerStyle` | `68.73` | `218.50 ms` | `20.61%` (`0.2061`) | `0.6209` |
| **`TwoTimescaleJoint` (Ours)** | **`69.24`** | **`184.76 ms`** | **`17.96%` (`0.1796`)** | **`0.5584`** |

- **Burst winner:** Our controller cut missed deadlines by **32.4% vs. HPA** and **48.4% vs. KEDA**, delivered the fastest tail latency (`184.76 ms`), and used the least GPU power (`38.60 W`).
- **90-second gentle waves ([k8s_90s_summary.csv](results/rtx5060ti/k8s_90s_summary.csv), `5,564` images/trial):** On lighter waves below single-GPU saturation (3 trials each for `TwoTimescaleJoint` & `HPA`; 1 baseline trial each for `MagicScalerStyle` & `KEDA`), `TwoTimescaleJoint` still achieved the **lowest GPU energy (`0.6697 ± 0.0158 J/req`)** and **lowest power (`38.99 ± 0.92 W`)**, while **`HPA` achieved a lower SLO violation rate (`0.1437` vs. `0.1646`)** because HPA's scale-down cooldown left `2.37` CPU pods idling warm between waves.
- **Real Azure 2019 Trace & 3-Node Simulations:** `TwoTimescaleJoint` achieved the **lowest SLO violation rate** across all 6 policies on both single-node (`0.0113`, [azure_real_policy_comparison.csv](results/rtx5060ti/azure_real_policy_comparison.csv)) and 3-node (`0.3164`, [azure_real_multinode_comparison.csv](results/rtx5060ti/azure_real_multinode_comparison.csv)) simulations.
- **Simulator Accuracy Caveat ([simulator_vs_testbed_errors.csv](results/rtx5060ti/simulator_vs_testbed_errors.csv)):** Throughput matches real hardware within **`0.218%` MAPE** (`0.343 req/s` MAE), whereas simulated P99 latency has `26.33 ms` median absolute error (`35.64 ms` MAE) because smooth queueing formulas cannot capture every random OS/HTTP spike.

<p align="center">
  <img src="results/rtx5060ti/charts/shared_gpu_saturation.png" width="48%" alt="Shared GPU Saturation Curve" />
  <img src="results/rtx5060ti/charts/k8s_live_slo_viol.png" width="48%" alt="Live k3s SLO Violation Rate" />
</p>

* **Left graph ([shared_gpu_saturation.png](results/rtx5060ti/charts/shared_gpu_saturation.png)):** Plotted with `matplotlib` from [multi_replica_gpu_curve.csv](results/rtx5060ti/multi_replica_gpu_curve.csv). Putting `g=5` AI workers on 1 GPU only gives **1.47×** speedup (`268.4 → 394.8 req/s`) and `g=6` drops to `389.3 req/s`—proving GPU compute saturates long before memory fills.
* **Right graph ([k8s_live_slo_viol.png](results/rtx5060ti/charts/k8s_live_slo_viol.png)):** Plotted with `matplotlib` from [k8s_all_policies.csv](results/rtx5060ti/k8s_all_policies.csv). During the live 45-second Kubernetes burst, our **`TwoTimescaleV2`** controller has the lowest missed-deadline rate (**`17.96%`** vs. `26.56%` HPA and `34.81%` KEDA).
* *(All 7 RTX 5060 Ti `matplotlib` charts live in [results/rtx5060ti/charts/](results/rtx5060ti/charts/), and the 4 preserved RTX 2050 charts live in [results/charts/](results/charts/).)*

---

## 7. Project Folder Structure

```text
gpu-autoscaling-project/
├── inference/                       # AI image web servers (CPU prep + GPU brain)
│   ├── api.py                       #   All-in-one server (FastAPI + pinned memory)
│   ├── cpu_preprocess_api.py        #   Stage-2 CPU image decode/resize service (/metrics)
│   ├── gpu_server_api.py            #   Stage-1 GPU inference service (/metrics)
│   ├── model_registry.py            #   Loads ResNet-50 or ViT-B/16 via MODEL_NAME
│   └── ...                          #   Transfer microbenchmarks & runtime helpers
├── monitoring/
│   └── telemetry.py                 # Records CPU, RAM, GPU util, VRAM, and wattage
├── workload/                        # Traffic generators & load testers
│   ├── benchmark_api.py             #   Single-server speed & latency test
│   ├── multi_replica_bench.py       #   Measures GPU crowding (1..g workers on 1 GPU)
│   ├── trace_generator.py           #   Builds synthetic & Azure 2019 traffic traces
│   └── trace_replay.py              #   Sends a saved trace to a live server
├── prediction/                      # Traffic demand forecasting (RQ1 & RQ3)
│   ├── forecaster.py                #   Joint quantile MLP + adaptive conformal & PID
│   └── validate_rq1_rq3.py          #   Calibration, multi-seed & shift ablation tests
├── autoscaling/                     # Scaling logic & simulator (RQ2)
│   ├── controller.py                #   Our Two-Timescale Joint controller + ClusterSpec
│   ├── baselines.py                 #   HPA, KEDA, PointHeadroom, IndepQuantile, MagicScaler
│   ├── simulator.py                 #   1-node & multi-node trace-driven simulator
│   └── validate_testbed.py          #   Compares simulator accuracy vs. live hardware
├── kubernetes/                      # Live Kubernetes (k3s) cluster files
│   ├── controller_operator.py       #   In-cluster autoscaler reading Prometheus metrics
│   ├── operator.yaml                #   Permissions & Deployment for the operator
│   ├── deployments.yaml             #   CPU preprocessor & GPU model-server pods
│   ├── nvidia-time-slicing-config.yaml  # Shares 1 GPU across up to 8 pods
│   ├── prometheus-server.yaml       #   1-second metrics collector
│   └── prometheus-servicemonitor.yaml
├── dashboard/
│   └── app.py                       # 5-tab browser demo & live inference UI (:8500)
├── data/                            # Sample test images & workload traces
│   ├── sample_447.jpg               #   447x447 sample photo
│   ├── sample_1920.jpg              #   1920x1080 high-resolution sample photo
│   └── workloads/                   #   azure_like, azure_real, burst, ramp CSVs
├── results/                         # Experiment outputs & PNG charts
│   ├── generate_charts.py           #   Creates charts from CSVs
│   ├── charts/                      #   RTX 2050 baseline charts
│   └── rtx5060ti/                   #   RTX 5060 Ti, ViT-B/16, Azure & live k3s data
│       ├── RESEARCH_VALIDATION.md   #     Full experimental numbers & caveats
│       ├── charts/                  #     RTX 5060 Ti & k3s summary PNGs
│       ├── vit_b16/                 #     ViT-B/16 coupling & sharing results
│       └── workloads/               #     Scaled RTX 5060 Ti workload traces
├── docs/                            # Exported PDF & Word (.docx) documentation
├── Dockerfile                       # Container recipe for Kubernetes deployment
├── requirements.txt                 # Python packages needed to run the project
├── PROJECT_DOCUMENTATION.md         # Full architecture & symbol reference
└── README.md                        # You are here
```

| Folder | Quick Links |
|---|---|
| [`inference/`](inference/) | [api.py](inference/api.py) · [cpu_preprocess_api.py](inference/cpu_preprocess_api.py) · [gpu_server_api.py](inference/gpu_server_api.py) · [model_registry.py](inference/model_registry.py) |
| [`monitoring/`](monitoring/) | [telemetry.py](monitoring/telemetry.py) |
| [`workload/`](workload/) | [benchmark_api.py](workload/benchmark_api.py) · [multi_replica_bench.py](workload/multi_replica_bench.py) · [trace_generator.py](workload/trace_generator.py) · [trace_replay.py](workload/trace_replay.py) |
| [`prediction/`](prediction/) | [forecaster.py](prediction/forecaster.py) · [validate_rq1_rq3.py](prediction/validate_rq1_rq3.py) |
| [`autoscaling/`](autoscaling/) | [controller.py](autoscaling/controller.py) · [baselines.py](autoscaling/baselines.py) · [simulator.py](autoscaling/simulator.py) · [validate_testbed.py](autoscaling/validate_testbed.py) |
| [`kubernetes/`](kubernetes/) | [controller_operator.py](kubernetes/controller_operator.py) · [operator.yaml](kubernetes/operator.yaml) · [deployments.yaml](kubernetes/deployments.yaml) |
| [`dashboard/`](dashboard/) | [app.py](dashboard/app.py) |
| [`results/`](results/) | [generate_charts.py](results/generate_charts.py) · [results/rtx5060ti/](results/rtx5060ti/) · [RESEARCH_VALIDATION.md](results/rtx5060ti/RESEARCH_VALIDATION.md) |
