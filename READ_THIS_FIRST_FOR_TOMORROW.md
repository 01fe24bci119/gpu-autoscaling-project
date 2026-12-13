# Read This First: Complete Zero-Jargon Guide for Tomorrow's Presentation

> **Who this is for:** Imagine you didn't write a single line of this code and you have to present and defend it tomorrow in front of Sir with **total confidence**. Read this slowly once or twice. Every complex word is translated into normal everyday English, with **exact sentences you can speak out loud** for every slide and every click.

---

## Part 1: Understand the Whole Project in 2 Minutes (The Kitchen Story)

Forget Kubernetes, GPUs, and math for 60 seconds. Imagine an **AI Restaurant** where users upload photos to ask *"What is in this photo?"*:

1. **The CPU is the Vegetable Cutter (`cpu-preprocessor`):**
   - It opens the JPEG file, decodes it, and shrinks it to `224×224` pixels.
2. **The GPU is the Chef (`gpu-model-server`):**
   - It takes that prepared `224×224` image, runs the AI brain (`ResNet-50` or `ViT-B/16`), and says *"95% sure this is a Golden Retriever."*

### Why Normal Cloud Autoscalers (`HPA` and `KEDA`) Fail
Suppose suddenly 100 users upload **huge 1080p HD photos (`1920×1080`)** instead of small photos (`447×447`):

1. **Problem 1 — CPU & GPU depend on each other ("Coupling"):**
   - The **Cutter (CPU)** has to work **7 to 8 times harder** on a 1080p photo (`2.3 ms → 18.0 ms`).
   - Meanwhile, the **Chef (GPU)** STILL only sees a shrunk `224×224` image, so the Chef's time stays flat (`~2.5 ms`).
   - Because the Cutter is jammed, images stop reaching the GPU. The GPU sits idle (`11%` busy).
   - **Stupid HPA reaction:** Standard Kubernetes HPA looks at the idle GPU and thinks *"Oh, nobody is using the GPU, let's shut down GPU workers!"* — making things even slower!

2. **Problem 2 — Sharing One GPU Doesn't Scale Linearly:**
   - We only have **1 physical GPU** shared by multiple AI workers (using **NVIDIA Time-Slicing**).
   - Putting 5 AI workers on 1 GPU does **not** make it 5× faster — they fight for the same GPU cores. On our RTX 5060 Ti, 5 `ResNet-50` workers only gave **`1.47×`** speed, and `ViT-B/16` maxed out at **`1.02×`**!

3. **Problem 3 — Different Hiring Speeds ("Two Timescales"):**
   - Hiring a new **GPU worker** is slow (it must boot CUDA and load the AI weights into GPU memory).
   - Hiring a new **CPU worker** is fast (just Python image resizing).
   - If you wait for traffic to spike before starting a GPU worker, requests wait in line and fail the speed limit (**SLO violation**).

4. **Problem 4 — Bad Guessing ("Uncalibrated Uncertainty"):**
   - Standard tools guess the *average* traffic + a random `+20%` buffer. When real traffic bursts (like Microsoft Azure traffic), that random `+20%` fails (`59%` coverage instead of `95%`).

### Our Solution (In 3 Simple Lines)
We built a **smart traffic manager with two reaction speeds**:
1. **The Forecaster (`prediction/forecaster.py`):** Predicts *both* CPU and GPU demand ahead of time, **not** as a single number, but as a **safe upper limit** using joint conformal calibration to target **95% or 99% coverage** (which we test empirically on real Azure traces, bursts, and shifts). If bursts or huge photos hit, it widens its safety buffer automatically (**only on the chip that needs it!**).
2. **Slow Planner (`Stage 1` — GPU):** Looks **3–6 seconds ahead** using that safe upper limit and sets the number of GPU workers `g`, respecting VRAM limits and knowing that adding >4–5 workers on one GPU stops helping.
3. **Fast Corrector (`Stage 2` — CPU):** Every **1 second**, adjusts the fast CPU workers `c` to absorb sudden waves of 1080p photos without wasting GPU memory.

---

## Part 2: Plain-English Dictionary (What Every Term Means)

If Sir asks *"What is X?"* or *"Why did you use Y?"*, use these exact 1-line answers:

| Term | Plain-English Meaning | How We Used It in This Project |
|---|---|---|
| **Docker** | A box that packs Python, PyTorch, CUDA, and our code so it runs identically anywhere. | [Dockerfile](Dockerfile) builds 1 image (`gpu-autoscaling-inference:latest`) used by all 3 Kubernetes pods. |
| **Kubernetes (`k3s`)** | The manager that runs containers, connects them over internal URLs, and scales them up/down. | Ran on our Ubuntu RTX 5060 Ti lab machine (`k3s v1.37.3`) to run real CPU pods, GPU pods, Prometheus, and our Operator. |
| **NVIDIA Time-Slicing** | A setting that lets multiple Kubernetes pods share 1 physical GPU by taking micro-turns. | Configured in [nvidia-time-slicing-config.yaml](kubernetes/nvidia-time-slicing-config.yaml) so 1 RTX 5060 Ti looks like `8` virtual GPUs (`nvidia.com/gpu: 8`). |
| **Prometheus** | A live stopwatch/counter collector that records metrics every 1 second. | Scrapes `/metrics` from our CPU pod and GPU pod every 1s so our Operator sees current RPS, CPU work, and `%` of HD photos. |
| **Kubernetes `metrics-server`** | Built-in Kubernetes tool that tracks basic CPU% of pods. | Used **only** by the standard Kubernetes HPA baseline. |
| **HPA (Baseline 1)** | Default Kubernetes autoscaler. Scales pods reactively based on current CPU% (e.g., target 50%–70%). | Too slow (waits for overload) and misses CPU–GPU coupling. |
| **KEDA (Baseline 2)** | Popular event-driven autoscaler. Scales pods based on request rate + queue size. | Assumes every image needs the same CPU work, so it breaks when `1920×1080` photos arrive (`0.3481` SLO violations on `k3s`). |
| **PointHeadroom (Baseline 3)** | Forecasts average traffic + adds a fixed `+20%` safety buffer. | Fails during sharp bursts because `+20%` is too small for sudden spikes. |
| **IndependentQuantile (Baseline 4)** | Uses a neural network's upper guess for CPU and GPU separately, without calibration. | Uncalibrated guesses can be badly wrong (`59%` coverage on real Azure traces). |
| **MagicScalerStyle (Baseline 5)** | Uses calibrated uncertainty for GPU, but reacts slowly (`1.15×`) for CPU. | Good on GPU, but still gets caught off-guard when image resolution spikes CPU load. |
| **P99 Latency** | The speed of the slowest 1% of requests (if 100 people upload photos, 99 get answers faster than this). | Our SLO target is **`150 ms`**. Any request slower than `150 ms` counts as an **SLO violation**. |
| **Quantile Regression + Pinball Loss** | Training a small neural network to predict not just the average, but the **95th/99th worst-case bound**. | `_JointQuantileMLP` predicts both median and upper spread for CPU and GPU together. |
| **Conformal Calibration (`RQ1`)** | A mathematical check on recent errors that adjusts the safety margin to target `95%` or `99%` joint coverage on new traffic. | Takes the `max` error across CPU and GPU so **both** are calibrated together, and we test empirical coverage across traces and shifts. |
| **Adaptive Conformal + Per-Resource PID (`RQ3`)** | Automatically widens the buffer during bursts/shifts, and widens CPU and GPU buffers **separately**. | When only image resolution jumps (`ramp` trace), only CPU buffer grows—saving GPU pods! |

---

## Part 3: Word-for-Word Speech Script (Follow Slides 1 → 12)

Open [GPU_Autoscaling_Presentation.pptx](GPU_Autoscaling_Presentation.pptx) and say this naturally:

* **Slide 1 (Title):**
  > *"Good morning Sir. Our project is Two-Timescale, Uncertainty-Aware Joint CPU–GPU Autoscaling for Inference Pipelines on a Shared GPU in Kubernetes. We implemented the full pipeline, tested it on real RTX 5060 Ti and RTX 2050 GPUs, evaluated it live on a `k3s` Kubernetes cluster, and validated it on real Microsoft Azure Functions 2019 traces."*

* **Slide 2 (Background & 4 Gaps):**
  > *"When a user sends an image to a Vision AI service, the CPU first decodes and resizes it, and then the GPU runs the model like ResNet-50. Existing autoscalers like Kubernetes HPA and KEDA fail in four ways: they scale CPU and GPU independently, they wrongly assume putting more pods on one GPU scales linearly, they ignore that GPU pods start slower than CPU pods, and they don't calibrate their safety margins."*

* **Slide 3 (Research Questions & Objectives):**
  > *"We structured our work around three research questions: RQ1 asks if conformal calibration can produce well-calibrated joint CPU–GPU intervals; RQ2 asks if two-timescale joint scaling beats independent autoscalers; and RQ3 asks how uncertainty margins should adapt during bursts and shifts."*

* **Slide 4 (System Architecture & Kubernetes):**
  > *"Here is our real system architecture. We split the service into two Dockerized FastAPI microservices on `k3s`: `cpu-preprocessor` and `gpu-model-server`, sharing one RTX 5060 Ti via NVIDIA time-slicing. Prometheus scrapes custom CPU-work and high-resolution ratio metrics every 1 second, and our in-cluster operator scales both deployments. We also fixed PyTorch's host-to-GPU memory transfer bottleneck using pinned memory and a dedicated GPU thread, dropping transfer delay from 291.9 milliseconds down to under 0.2 milliseconds."*

* **Slide 5 (Hardware Finding 1 — Coupling):**
  > *"This table shows real hardware measurements proving CPU–GPU coupling. When image size goes from `447×447` to `1920×1080`, CPU preprocessing jumps **7.79×** on ResNet-50 and **6.81×** on ViT-B/16, while GPU inference stays flat around 2.8 and 6.4 milliseconds. Because CPU becomes the bottleneck, GPU utilization drops to 11.5%, which tricks standard HPA into scaling the GPU down."*

* **Slide 6 (Hardware Finding 2 — Shared GPU Saturation):**
  > *"These two charts show what happens when multiple replicas share one GPU. On ResNet-50, throughput peaks at 4–5 replicas at just **1.47×** speedup and even drops at 6 replicas, while GPU latency degrades **3.21×**—all while using only 2 GB of our 16 GB VRAM. On ViT-B/16, it saturates even earlier at just 1–2 replicas (`1.02×`)."*

* **Slide 7 (RQ1 & RQ3 Forecasting Results):**
  > *"For RQ1 and RQ3, we built a residual quantile forecaster with joint conformal calibration. Across 5 random seeds on real Microsoft Azure 2019 traces, raw uncalibrated predictions only covered ~59% of demand, whereas our calibrated forecaster hit **95.62%** at the 95% target and **98.8%–100%** at the 99% target—plus **99.71%** overall (**99.26%** during bursts) on the 99% burst test. During resolution shifts (`ramp`), our per-resource adaptation recovered **95.6%–97.5%** coverage while keeping GPU margins tight."*

* **Slide 8 (Two-Timescale Policy — RQ2):**
  > *"Our controller makes decisions at two speeds: Stage 1 plans slow GPU replicas `L_g` seconds ahead using the calibrated GPU bound, VRAM limit, and saturating throughput curve. Stage 2 adjusts fast CPU replicas `L_c` seconds ahead every second to handle sudden resolution shifts."*

* **Slide 9 (Live Kubernetes `k3s` Results — Highlight This!):**
  > *"This is our main live cluster result on `k3s` over a 45-second burst of 3,286 real requests with zero errors—plus longer 90-second runs. In the 45-second burst, our in-cluster operator achieved the lowest SLO violation rate (**0.1796** — **32.4% better than HPA** and **48.4% better than KEDA**), lowest mean P99 (**184.8 ms** vs. 291.9 ms HPA), highest throughput, and lowest GPU energy (**0.5584 J/req**). In the 90-second runs (3 trials for our policy and HPA, 1 baseline trial each for MagicScalerStyle and KEDA), we achieved the lowest GPU energy (**0.6697 J/req**) and beat MagicScalerStyle and KEDA on SLOs, while HPA had lower SLO violations (`0.1437` vs `0.1646`) because its cooldown kept extra CPU pods warm between waves."*

* **Slide 10 (Simulator, Real Azure & 16 vs 24 GB Check):**
  > *"To study multi-node clusters with 20-second node boot delays, we compared our simulator against the live testbed (`0.218%` throughput MAPE, though P99 still has ~`35.6 ms` MAE due to HTTP tail jitter). On both 1-node and 3-node multi-node real Azure 2019 traces, our policy achieved the lowest SLO violations. Note that our physical lab card is 16 GB RTX 5060 Ti (not a physical 24 GB GPU)—our 24 GB comparison is a parameterized capacity/simulation check showing ResNet-50 saturates compute at ~2 GB VRAM before either limit fills."*

* **Slide 11 & 12 (Live Demo & Conclusion):**
  > *"I'll now show you the live interactive demo, and then summarize our four contributions."*

---

## Part 4: Exact Demo Clicks (Zero Confusion!)

Before Sir arrives, run **one command** in your laptop terminal:
```bash
python dashboard/app.py
```
And open **`http://127.0.0.1:8500`** in Chrome/Edge.

Then follow these **5 clicks** in front of Sir:
1. **Click Tab 2 (`Live CPU–GPU Coupling Demo`):**
   - Click **`Run Live: sample_447.jpg`** → wait 2s.
   - Click **`Run Live: sample_1920.jpg`** → wait 2s.
   - Point at the green banner: *"Sir, this just ran live on this laptop—CPU time jumped ~7–8× while GPU time stayed flat."*
2. **Click Tab 1 (`Live Kubernetes (k3s) Results`):**
   - Show the top KPI cards, the 45 s burst bar charts, and the 90-second multi-regime table (3 trials for HPA & TwoTimescale; 1 baseline trial each for KEDA & MagicScalerStyle).
3. **Click Tab 3 (`Shared-GPU Curves`):**
   - Show `ResNet-50` (`g=1..6`, saturates at `1.47×`) vs. `ViT-B/16` (`g=1..3`, saturates at `1.02×`).
4. **Click Tab 4 (`RQ1 / RQ3 & Simulator Validation`):**
   - Show the 5-seed `95%` & `99%` + burst validation table, RQ3 ablation, `0.218%` throughput simulator error, and 16 GB vs 24 GB table.
5. **Click Tab 5 (`Two-Timescale Operator Trace`):**
   - Click **`Run Live Forecaster + Controller Trace`** → show Stage 1 `(g)` and Stage 2 `(c)` decisions updating step-by-step on the real Azure 2019 trace.

---

## Part 5: What to Say If Sir Asks a Tough Question (Cheat Sheet)

* **"Why isn't Kubernetes/Docker running live on this laptop right now?"**
  → *"Sir, the `k3s` GPU cluster ran on our lab Ubuntu RTX 5060 Ti machine—all live cluster telemetry and logs from those 45s and 90s runs are loaded directly in this dashboard. Here on the demo laptop, we are running live PyTorch inference, live RQ1/RQ3 conformal forecasting, and the live two-timescale controller trace."*
* **"How do we know yours is multi-inference?"**
  → *"Three ways, Sir: (1) Multiple co-located GPU replicas (`g=1..6`) run concurrently on 1 GPU via NVIDIA time-slicing—you can see VRAM step up by ~318 MB per replica (`445 → 2,038 MB`) while kernel latency degrades `3.21×` in Tab 3; (2) Multiple AI models (`ResNet-50` and `ViT-B/16` in `inference/model_registry.py`); and (3) Concurrent HTTP clients (up to 36 parallel threads) instead of sequential requests."*
* **"Why did HPA get lower SLO violations (`0.1437` vs `0.1646`) in the 90-second wave test?"**
  → *"Because that 90 s trace stayed below GPU saturation and had two waves with a gap in between. HPA's slow cooldown kept `mean_c = 2.37` CPU pods idling warm between waves (`1.33` actions), whereas our controller actively scaled down and back up—giving the lowest GPU energy (`0.6697 J/req`) and beating MagicScalerStyle (`0.1814`) and KEDA (`0.2970`). On a sudden cold burst (`45 s`), our controller beats HPA by 32.4%."*
* **"Proposal said 24 GB GPU, why did you test on 16 GB (RTX 5060 Ti)?"**
  → *"Let me clarify that cleanly: our physical hardware is a **16 GB RTX 5060 Ti** (not a physical 24 GB card). Our code parameterizes the memory cap (`gpu_mem_limit_gb`), so the 24 GB check is a parameterized capacity/simulation analysis—and because 6 ResNet-50 pods only use ~2 GB VRAM, compute saturates long before 16 GB or 24 GB fills."*
* **"Why did GPU startup take 2.5–3.5 seconds instead of tens of seconds?"**
  → *"ResNet-50 is only 98 MB cached on NVMe SSD, so CUDA + model load genuinely takes 2.5 seconds. Tens-of-seconds delays happen when provisioning a whole new GPU node (`20 s`), which we evaluated in our multi-node simulator."*
* **"Why didn't you make a 3rd pod for post-processing?"**
  → *"Top-5 softmax takes under 0.2 milliseconds—sending it over the network to a 3rd pod would waste 1–3 ms of HTTP latency, so we timed it inside `gpu_server_api.py` (`postprocess_ms`)."*
* **"If I open the code, where is your main algorithm?"**
  → *"Two files: `prediction/forecaster.py` (conformal forecaster + RQ3 per-resource adaptation) and `autoscaling/controller.py` (Stage 1 slow GPU + Stage 2 fast CPU controller), wired to Kubernetes in `kubernetes/controller_operator.py`."*

---

## Part 6: Complete Command Reference (PowerShell Manual Commands & What Each Does)

If Sir asks *"Show me manually in PowerShell how you ran it"* or *"What command does X?"*, every single command we used is listed here in plain English:

### A. First-Time Setup & Starting the Dashboard (Windows PowerShell)
| Command | What It Does |
|---|---|
| `cd path\to\gpu-autoscaling-project` | Moves into the downloaded project folder. |
| `python -m venv .venv` | Creates an isolated Python virtual environment (`.venv`). |
| `.\.venv\Scripts\Activate.ps1` | Activates `.venv` in Windows PowerShell *(run `Set-ExecutionPolicy -Scope Process Bypass` first if blocked)*. |
| `pip install torch torchvision` | Installs PyTorch + Torchvision *(use `--index-url https://download.pytorch.org/whl/cu124` for NVIDIA CUDA GPU laptops)*. |
| `pip install -r requirements.txt` | Installs FastAPI, Uvicorn, Pillow, NumPy, PyYAML, and Kubernetes client libraries. |
| `python dashboard/app.py` | Starts the standalone 5-tab interactive demo dashboard on `http://127.0.0.1:8500`. |

### B. Manual Single-Replica Inference & Coupling Proof (PowerShell)
| Command | What It Does |
|---|---|
| `python -m uvicorn inference.api:app --host 127.0.0.1 --port 8000` | Starts the real ResNet-50 FastAPI server manually (Swagger UI opens at `http://127.0.0.1:8000/docs`). |
| `curl.exe -X POST -F "file=@data/sample_447.jpg" http://127.0.0.1:8000/predict` | Sends a small `447×447` JPEG to the live API and prints CPU decode/preprocess time, GPU inference time, and top-5 labels. |
| `curl.exe -X POST -F "file=@data/sample_1920.jpg" http://127.0.0.1:8000/predict` | Sends a `1920×1080` HD JPEG to prove live that CPU preprocessing jumps ~7× while GPU inference stays flat. |
| `python workload/benchmark_api.py --spawn-server --requests 50 --concurrency 4 --image data/sample_447.jpg` | Auto-starts the API server, sends `50` requests across `4` parallel threads, records GPU/CPU telemetry, and writes throughput/P99 CSVs. |

### C. Proving Multi-Inference & Switching Models Manually (PowerShell)
| Command | What It Does |
|---|---|
| `python workload/multi_replica_bench.py --max-g 3 --requests-per-replica 30 --warmup-per-replica 5 --conc-per-replica 4` | Launches `1`, then `2`, then `3` concurrent GPU server replicas simultaneously on 1 GPU, sends parallel traffic to all replicas, and measures the sub-linear saturation curve `μ_g(g)` + VRAM steps. |
| `nvidia-smi` | Live GPU monitor command—run in another PowerShell window during `multi_replica_bench.py` to see multiple Python server PIDs sharing GPU memory at once. |
| `$env:MODEL_NAME = "vit_b_16"` | PowerShell command to switch `inference/model_registry.py` from `ResNet-50` to the 2nd vision model (`ViT-B/16`). *(Set `"resnet50"` to switch back.)* |

### D. Running Workloads, Forecaster, Simulator & Charts (PowerShell / Python)
| Command | What It Does |
|---|---|
| `python workload/trace_generator.py --length-s 300 --scale-rps 4.2` | Generates 300-second `azure_like`, `burst`, and `ramp` workload traces *(add `--azure-csv path\to\d01.csv` to build the real Microsoft Azure Functions 2019 trace)*. |
| `python prediction/forecaster.py` | Trains and evaluates the residual quantile MLP + split/adaptive conformal forecaster (`slow_Lg` and `fast_Lc` horizons). |
| `python prediction/validate_rq1_rq3.py` | Runs multi-seed (`95%` & `99%` + burst) RQ1 calibration validation and RQ3 per-resource adaptation ablation. |
| `python autoscaling/simulator.py --profile rtx5060ti` | Compares our `TwoTimescaleJoint` controller against all 5 baselines (`HPA`, `KEDA`, `PointHeadroom`, `IndependentQuantile`, `MagicScalerStyle`) on 1 node. *(Add `--max-nodes 3 --node-provision-s 20` for 3-node simulator; add `--gpu-mem-gb 24.0` for 24 GB capacity check.)* |
| `python autoscaling/validate_testbed.py --profile rtx5060ti --seconds 60` | Replays a 60 s live HTTP trace and compares throughput, P99 latency, SLOs, and energy numerically against the simulator (`0.218%` throughput MAPE). |
| `python results/generate_charts.py --results-dir results/rtx5060ti --charts-dir results/rtx5060ti/charts` | Regenerates PNG comparison charts from CSV files. |
| `python kubernetes/controller_operator.py --smoke-test --profile rtx5060ti` | Runs a quick offline dry-run of the Kubernetes operator logic (needs no cluster). |

### E. Ubuntu Lab Commands Used to Run the Real Kubernetes (`k3s`) Cluster
*(Note: Executed on our Ubuntu 24.04 RTX 5060 Ti workstation where `k3s` and Docker were installed—you do NOT run these on a normal Windows demo laptop, only explain them if asked.)*

| Command (Ubuntu `k3s` Lab Machine) | What It Does |
|---|---|
| `docker build -t localhost:5000/gpu-autoscaling-inference:latest .` | Packages Python, PyTorch, CUDA, and our FastAPI code into a Docker container image using `Dockerfile`. |
| `docker push localhost:5000/gpu-autoscaling-inference:latest` | Pushes the container image into `k3s`'s local container registry so Kubernetes pods can pull it. |
| `kubectl apply -f kubernetes/nvidia-time-slicing-config.yaml` | Configures NVIDIA device plugin so `1` RTX 5060 Ti GPU advertises `nvidia.com/gpu: 8` time-sliced virtual GPU slots. |
| `kubectl apply -f kubernetes/deployments.yaml` | Deploys the split `cpu-preprocessor` and `gpu-model-server` Pods + internal Kubernetes Services. |
| `kubectl apply -f kubernetes/prometheus-servicemonitor.yaml` & `kubernetes/prometheus-server.yaml` | Deploys Prometheus to scrape custom CPU-work & high-res ratio metrics from our pods every 1 second. |
| `kubectl apply -f kubernetes/operator.yaml` | Deploys our custom `JointAutoscalingOperator` Pod inside Kubernetes with RBAC permission to patch Deployment replica counts. |
| `kubectl get pods -o wide` | Lists running `cpu-preprocessor`, `gpu-model-server`, and `joint-autoscaling-operator` pods live in `k3s`. |
