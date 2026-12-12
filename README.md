# Two-Timescale, Uncertainty-Aware Joint CPU–GPU Autoscaling for Inference Pipelines on a Shared GPU in Kubernetes

## Project Structure
- `inference/` — ResNet-50 FastAPI services (`api.py` monolith, plus split `cpu_preprocess_api.py` and `gpu_server_api.py` with `/metrics`)
- `monitoring/` — CPU & NVIDIA GPU telemetry collector (`telemetry.py`)
- `workload/` — HTTP benchmarks, shared-GPU multi-replica saturation test (`multi_replica_bench.py`), coupled trace generator & Azure Functions CSV rescaler (`trace_generator.py`), and live replay (`trace_replay.py`)
- `prediction/` — Multi-horizon joint CPU–GPU quantile regression + split/adaptive conformal forecaster (`forecaster.py`)
- `autoscaling/` — Two-timescale chance-constrained controller (`controller.py`), 5 baselines (`baselines.py`), trace-driven simulator (`simulator.py`), and testbed validation (`validate_testbed.py`)
- `kubernetes/` — Deployment/Service manifests (`deployments.yaml`), NVIDIA time-slicing config (`nvidia-time-slicing-config.yaml`), Prometheus scrape config (`prometheus-servicemonitor.yaml`), and Python autoscaling operator (`controller_operator.py`)
- `results/` — Measured RTX 2050 datasets, evaluation CSVs, and PNG charts (`generate_charts.py`)

## Setup on a New Machine
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate | Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Key Commands
```bash
# 1. Measure shared-GPU saturation curve mu_g(g)
python workload/multi_replica_bench.py --max-g 6 --requests 120 --conc-per-replica 4

# 2. Generate traces (or rescale a real Azure Functions CSV)
python workload/trace_generator.py --length-s 300 --scale-rps 0.85
# python workload/trace_generator.py --azure-csv data/invocations_per_function_md.anon.d01.csv

# 3. Evaluate forecaster, simulator + baselines, and charts
python prediction/forecaster.py
python autoscaling/simulator.py
python results/generate_charts.py

# 4. Docker & Kubernetes (Linux k3s / 24 GB GPU)
docker build -t gpu-autoscaling-inference:latest .
kubectl apply -f kubernetes/nvidia-time-slicing-config.yaml
kubectl apply -f kubernetes/deployments.yaml
kubectl apply -f kubernetes/prometheus-servicemonitor.yaml
python kubernetes/controller_operator.py
```
