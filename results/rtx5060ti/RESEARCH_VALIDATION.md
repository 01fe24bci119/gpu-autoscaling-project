# Research Validation Report — RTX 5060 Ti (Ubuntu 24.04.5 LTS)

This report separates **1) Preserved RTX 2050 Baseline Results**, **2) New RTX 5060 Ti Real Hardware Measurements**, and **3) Simulator-Generated Policy Evaluations**. These three datasets are never merged.

---

## 1. Hardware & Software Configuration

### New Testbed (Verified)
- **OS:** Ubuntu 24.04.5 LTS
- **CPU:** 13th Gen Intel Core i5-13400 (10 cores / 16 threads)
- **System RAM:** 31 GiB (8.0 GiB swap)
- **GPU:** NVIDIA GeForce RTX 5060 Ti (Blackwell)
- **VRAM:** 16,311 MiB reported by `nvidia-smi` (15.47 GiB reported by PyTorch)
- **GPU Power Limit:** 180.00 W (`nvidia-smi`), Idle: `15.74 W`, `120 MiB` VRAM, `51 °C`
- **NVIDIA Driver:** 580.196.07 (CUDA compatibility 13.0)
- **Python / Runtime:** Python 3.12.3 (`.venv`), PyTorch `2.11.0+cu128`, Torchvision `0.26.0+cu128`, FastAPI `0.168.0`, Uvicorn `0.56.0`, Pillow `13.0.0`, NumPy `2.5.4`
- **Model:** ResNet-50 (`ResNet50_Weights.DEFAULT`, FP32, `torch.inference_mode()`, pinned host memory staging + single GPU worker thread)

### Preserved Previous Testbed (Unmodified under `results/`)
- Laptop testbed with **NVIDIA GeForce RTX 2050** (4 GB VRAM) on Windows; preserved separately in `results/*.csv` and `results/charts/*.png`.

---

## 2. Real Hardware Measurements (RTX 5060 Ti)

### 2.1 Model & Replica Startup Delays (`results/rtx5060ti/startup_delays.csv`, 3 trials each)
| Component | Mean Startup (s) | Trials (s) |
|---|---|---|
| Pure ResNet-50 CUDA load + warmup | `2.484` | — |
| `monolith_api` (`inference.api:app`) | `2.516` | `2.524, 2.511, 2.511` |
| `cpu_preprocess_api` (`L_c`) | `1.511` | `1.511, 1.511, 1.511` |
| `gpu_server_api` (`L_g`) | `2.511` | `2.511, 2.512, 2.511` |

### 2.2 Single-Replica HTTP Benchmarks (`results/rtx5060ti/single_replica_summary.csv`)
| Experiment | Req | Conc | Throughput (req/s) | Client P50 (ms) | Client P95 (ms) | Client P99 (ms) | GPU Inf Mean (ms) | GPU Util Mean/Max (%) | VRAM Max (MB) | Power Mean (W) | Temp Mean/Max (°C) | Sys CPU Mean (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `res_447_c1` | 250 | 1 | 162.42 | 5.988 | 6.979 | 7.709 | 2.546 | 36.33 / 40.0 | 460.0 | 45.286 | 45.58 / 46.0 | 6.16 |
| `res_1920x1080_c1` | 200 | 1 | 42.34 | 23.538 | 24.651 | 25.736 | 2.825 | 11.54 / 13.0 | 460.0 | 35.626 | 44.71 / 45.0 | 6.74 |
| `load_447_c4` | 600 | 4 | 261.59 | 14.866 | 17.366 | 20.154 | 3.160 | 52.60 / 62.0 | 460.0 | 58.565 | 49.07 / 50.0 | 12.13 |
| `load_447_c8` | 800 | 8 | 255.44 | 30.126 | 33.351 | 43.983 | 3.161 | 56.75 / 67.0 | 460.0 | 64.683 | 49.80 / 51.0 | 11.98 |
| `load_447_c16` | 800 | 16 | 255.07 | 60.868 | 72.271 | 84.215 | 3.255 | 54.00 / 64.0 | 460.0 | 63.943 | 50.75 / 52.0 | 11.60 |
| `split_cpu_447_c1` | 300 | 1 | 296.46 | 3.051 | 4.603 | 4.761 | — | 0.0 / 0.0 | 444.0 | 28.787 | 46.00 / 46.0 | 39.92 |
| `split_cpu_447_c4` | 800 | 4 | 686.50 | 5.637 | 7.255 | 8.379 | — | 0.0 / 0.0 | 444.0 | 28.217 | 46.00 / 46.0 | 14.88 |
| `split_cpu_1920_c1` | 200 | 1 | 49.91 | 19.963 | 20.617 | 21.082 | — | 0.0 / 0.0 | 444.0 | 28.148 | 46.00 / 46.0 | 6.20 |
| `split_cpu_1920_c4` | 400 | 4 | 143.07 | 27.462 | 32.055 | 37.749 | — | 1.11 / 10.0 | 446.0 | 27.742 | 46.00 / 46.0 | 20.86 |
| `split_gpu_c1` | 400 | 1 | 284.80 | 3.433 | 3.830 | 4.549 | 2.179 | 43.82 / 52.0 | 445.0 | 45.962 | 51.00 / 52.0 | 5.14 |
| `split_gpu_c4` | 800 | 4 | 309.42 | 12.560 | 14.440 | 14.873 | 2.610 | 53.41 / 60.0 | 445.0 | 64.718 | 52.41 / 54.0 | 6.70 |
| `split_gpu_c8` | 800 | 8 | 314.39 | 25.330 | 25.813 | 27.170 | 2.566 | 53.76 / 59.0 | 445.0 | 65.244 | 53.41 / 55.0 | 6.33 |
| `split_e2e_447_c1` | 300 | 1 | 134.94 | 7.272 | 7.947 | 9.234 | 2.331 | 24.60 / 25.0 | 445.0 | 46.061 | 50.80 / 51.0 | 7.06 |
| `split_e2e_447_c4` | 600 | 4 | 266.27 | 14.451 | 18.173 | 22.276 | 2.963 | 41.87 / 54.0 | 445.0 | 57.283 | 53.07 / 54.0 | 14.20 |
| `split_e2e_1920_c4` | 400 | 4 | 116.37 | 33.767 | 38.967 | 42.639 | 3.227 | 19.19 / 25.0 | 445.0 | 44.781 | 50.95 / 52.0 | 20.30 |

**CPU–GPU Coupling Finding (RTX 5060 Ti):** Moving from `447×447` (`res_447_c1`) to `1920×1080` (`res_1920x1080_c1`) increased CPU decode+preprocess time by **7.79×** (`2.314 ms → 18.020 ms`), while GPU kernel time stayed flat (`2.546 ms → 2.825 ms`). End-to-end throughput dropped `3.84×` (`162.42 → 42.34 req/s`) and GPU utilization dropped from `36.33%` to `11.54%`.

### 2.3 Multi-Replica Shared-GPU Interference (`g = 1..6`, `results/rtx5060ti/multi_replica_gpu_curve.csv`)
Each configuration warmed up with `20` requests per replica and measured `400` requests per replica (`conc = 6 * g`).

| `g` | Req | Conc | Startup (s) | $\mu_g(g)$ (req/s) | Scale vs `g=1` | Client P50 (ms) | Client P95 (ms) | Client P99 (ms) | GPU Inf Mean (ms) | GPU Util Mean/Max (%) | VRAM Max (MB) | Power Mean (W) | Temp Mean/Max (°C) | Energy (J/req) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 400 | 6 | 2.542 | 268.36 | 1.00× | 21.944 | 25.039 | 26.565 | 2.956 | 41.09 / 52.0 | 445.0 | 48.225 | 51.91 / 53.0 | 0.1797 |
| 2 | 800 | 12 | 3.029 | 301.41 | 1.12× | 36.663 | 78.954 | 84.293 | 4.203 | 51.12 / 67.0 | 762.0 | 64.227 | 53.53 / 55.0 | 0.2131 |
| 3 | 1200 | 18 | 3.540 | 367.70 | 1.37× | 48.760 | 59.799 | 63.530 | 5.437 | 69.90 / 85.0 | 1081.0 | 74.781 | 55.05 / 57.0 | 0.2034 |
| 4 | 1600 | 24 | 3.551 | 391.13 | 1.46× | 62.024 | 81.108 | 84.756 | 6.480 | 73.00 / 90.0 | 1400.0 | 80.034 | 57.00 / 59.0 | 0.2046 |
| 5 | 2000 | 30 | 4.072 | 394.81 | 1.47× | 76.377 | 104.041 | 113.928 | 7.853 | 75.21 / 88.0 | 1719.0 | 83.578 | 58.66 / 60.0 | 0.2117 |
| 6 | 2400 | 36 | 4.083 | 389.32 | 1.45× | 91.561 | 109.223 | 117.401 | 9.495 | 76.51 / 86.0 | 2038.0 | 85.844 | 59.97 / 61.0 | 0.2205 |

**Key Shared-GPU Insight:** Even though `g=6` consumes only `2038 MB` (~12.5% of the RTX 5060 Ti's 16,311 MiB VRAM), compute throughput saturates at `g=4..5` (`391.13–394.81 req/s`) and drops slightly at `g=6` (`389.32 req/s`), while GPU kernel inference latency degrades **3.21×** (`2.956 ms → 9.495 ms`) and power climbs from `48.2 W` to `85.8 W`.

### 2.4 Second Vision Model Validation: `ViT-B/16` (`results/rtx5060ti/vit_b16/`)
Using `MODEL_NAME=vit_b_16` (`ViT_B_16_Weights.DEFAULT`) via `inference/model_registry.py`:
- **CPU–GPU Coupling (`vit_b16_summary.csv`):**
  - `vit_447_c1` (`150` reqs): `99.70 req/s`, CPU decode+preprocess `2.548 ms`, GPU inf `6.209 ms`, GPU util `48.56%`, VRAM `784.0 MB`, energy `0.6641 J/req`.
  - `vit_1920_c1` (`150` reqs): `37.97 req/s`, CPU decode+preprocess `17.346 ms` (**6.81×** higher), GPU inf `6.441 ms` (flat), GPU util drops to `21.53%`, energy doubles to `1.3299 J/req`.
- **Shared-GPU Interference (`vit_b16/multi_replica_gpu_curve.csv`, `g = 1..3`, `conc = 4 * g`):**
  - `g=1`: `141.78 req/s`, `inf_gpu = 6.405 ms`, `VRAM = 784.0 MB`, `energy = 0.5477 J/req`
  - `g=2`: `144.17 req/s` (`1.02×`), `inf_gpu = 12.036 ms`, `VRAM = 1345.0 MB`, `energy = 0.7141 J/req`
  - `g=3`: `144.86 req/s` (`1.02×`), `inf_gpu = 17.669 ms`, `VRAM = 1906.0 MB`, `energy = 0.7862 J/req`
  - Unlike ResNet-50 (`1.37×` at `g=3`), `ViT-B/16` self-attention saturates single-GPU compute almost immediately at `g=1..2`, making naive co-location even more harmful (`2.76×` latency degradation for only `+2.2%` throughput).

---

## 3. Forecasting & Conformal Calibration (`results/rtx5060ti/forecaster_eval.csv`, `forecaster_burst_eval.csv`)

Updated with **residual target standardization** ($\Delta Y = Y - Y_{t-1}$ normalized by $\sigma_{\Delta Y}$) and `[-4, 4]` standardized feature clipping in `prediction/forecaster.py`:
- **`ramp_5060ti` (non-stationary resolution shift):** `slow_Lg_6s` point error dropped from `mae_cpu = 1927.22 / mae_gpu = 1573.71` down to **`52.57 / 26.66`**, with `96.27%` adaptive coverage (`54.33` GPU mean width).
- **Actual Hardware Trace (`rtx5060ti_live_replay`, 120s split CPU+GPU replay):**
  - `slow_Lg_6s`: `mae_gpu` improved from `101.35` to `14.69`; adaptive coverage reaches `86.36%` (`mean_width_gpu = 46.07` vs `281.97` prior).
  - `slow_Lg_3s`: `mae_gpu` improved from `49.60` to `23.72`; adaptive reaches `87.23%` (`mean_width_gpu = 47.40`).
  - `fast_Lc_2s`: `mae_gpu` improved from `46.25` to `21.65`; adaptive reaches `91.67%` (`mean_width_gpu = 44.76`).
- **Synthetic Burst Trace (`burst_5060ti`, 300s, 4.2× RTX 5060 Ti scale):**
  - Overall `slow_Lg_6s`: uncalibrated `88.06%` → static `100.00%` → adaptive `97.76%` (`mean_width_gpu`: `308.80 → 282.60`).
  - Overall `slow_Lg_3s`: adaptive achieves `97.81%` overall (`88.89%` burst-only) with **78% narrower intervals** than static (`GPU width 171.79` vs `792.65`).
  - Overall `fast_Lc_2s`: adaptive achieves `98.55%` overall (`92.86%` burst-only) with **56% narrower intervals** than static (`GPU width 227.23` vs `517.78`).

### 3.1 RQ1 Calibration Validation & Joint vs. Marginal (`results/rtx5060ti/rq1_calibration_validation.csv`)
Evaluated across nominal targets $1-\varepsilon \in \{0.80, 0.90, 0.95, 0.99\}$ via `prediction/validate_rq1_rq3.py` (`horizon = 3s`):
- **Calibration across targets (`azure_real` Day-1 trace):**
  - `1 - eps = 0.80`: Uncalibrated `49.64%` → `JointAdaptiveRQ3` **`84.67%`**
  - `1 - eps = 0.90`: Uncalibrated `61.31%` → `JointAdaptiveRQ3` **`91.97%`**
  - `1 - eps = 0.95`: Uncalibrated `59.12%` → `JointAdaptiveRQ3` **`95.62%`** (`+0.62%` gap)
  - `1 - eps = 0.99`: Uncalibrated `59.85%` → `JointAdaptiveRQ3` **`96.35%`** (`100.00%` on `burst`)
- **Joint vs. Independent Marginal at `1 - eps = 0.95`:** On `ramp`, `Uncalibrated` gets `18.98%`, `IndependentMarginal` gets `68.61%`, `JointStaticConformal` gets `71.53%`, and `JointAdaptiveRQ3` recovers to **`95.62%`**.
- **5-Seed 95% & 99% + Burst-Regime Validation (`results/rtx5060ti/rq1_multiseed_99_burst.csv`, seeds `42..46`):**
  - `azure_like` (`target = 0.99`): `Uncalibrated` `0.9693 ± 0.0107` → `JointAdaptiveRQ3` **`1.0000 ± 0.0000`** (narrower than static).
  - `azure_real` (`target = 0.99`): `Uncalibrated` `0.5942 ± 0.0356` → `JointStaticConformal` `0.9839 ± 0.0193` → `JointAdaptiveRQ3` **`0.9883 ± 0.0058`** (`3.3×` lower variance than static).
  - `burst` (`target = 0.99`): `Uncalibrated` `0.9416 ± 0.0131` (`0.7407 ± 0.0331` burst-only) → `JointAdaptiveRQ3` **`0.9971 ± 0.0036`** overall and **`0.9926 ± 0.0148` burst-only** (narrower than static).
  - `burst` (`target = 0.95`): `JointAdaptiveRQ3` reaches **`0.9810 ± 0.0036`** overall (`0.9185 ± 0.0277` burst-only vs. `0.5852` uncalibrated) with **70% narrower intervals** than static.
  - `ramp` (`target = 0.95 / 0.99`): `JointAdaptiveRQ3` reaches **`0.9693 ± 0.0072`** (`0.95` target) and **`0.9752 ± 0.0099`** (`0.99` target) vs. `0.2832` / `0.3635` uncalibrated.

### 3.2 RQ3 Per-Resource Adaptation Ablation (`results/rtx5060ti/rq3_adaptation_ablation.csv`)
`JointConformalForecaster` adapts $\varepsilon_{\text{eff}}$ ($\alpha_t$) globally while tracking **per-resource** PID margins (`q_cpu_pid`, `q_gpu_pid`) on separate CPU/GPU miscoverage:
- **Resolution distribution shift (`ramp`, `p_highres: 0.10 → 0.48`):** `StaticConformal` drops to `71.53%` joint coverage (`0.5392` simulator SLO violation rate); `ScalarACI` reaches `91.97%` (`0.4810` SLO viol); **`PerResourceAdaptiveRQ3`** tightens $\alpha_{\text{eff}} = 0.0259$, achieves **`94.89%`** coverage, trims excess GPU interval width vs. `SharedBurstPID` (`84.11` vs. `85.92`), and delivers the lowest SLO violation rate (**`0.4804`**).
- **Real Azure Functions 2019 (`azure_real`):** `ScalarACI` under-covers at `92.70%` (`0.0133` SLO viol), whereas **`PerResourceAdaptiveRQ3`** adapts $\alpha_{\text{eff}} = 0.0208$, achieves **`95.62%`** joint coverage with narrower widths (`233.33 / 91.18` vs. `239.41 / 91.51` `SharedBurstPID`), and achieves **`0.0113`** SLO violation rate.

---

## 4. Simulator Validation & Policy Evaluation (`results/rtx5060ti/policy_comparison.csv`, `multinode_policy_comparison.csv`)

### 4.1 Numerical Simulator vs. Live RTX 5060 Ti Testbed (`results/rtx5060ti/simulator_vs_testbed.csv`, `simulator_vs_testbed_errors.csv`)
60-second split CPU+GPU trace replay (`azure_like`, `rate_scale=0.85`, `Fixed(1,1)`):
- `rtx5060ti_live_testbed`: throughput `138.47 req/s`, mean P99 `72.55 ms`, P99 `239.09 ms`, SLO violation rate `0.0080`, GPU energy `0.3600 J/req`.
- `rtx5060ti_simulator`: throughput `138.82 req/s`, mean P99 `36.91 ms`, P99 `54.41 ms`, SLO violation rate `0.0000`, GPU energy `0.4274 J/req`.
- **Per-Second Numerical Validation Errors (`simulator_vs_testbed_errors.csv`):**
  - Throughput MAE = **`0.343 req/s`**, Throughput MAPE = **`0.218%`**, Mean throughput rel. error = **`0.250%`**.
  - SLO violation absolute error = **`0.0080`**.
  - *Accuracy caveat:* Throughput agreement is strong (`0.218%` MAPE), whereas P99 latency still exhibits meaningful prediction error (`35.64 ms` MAE / `26.33 ms` MedAE) because the analytical queueing model smooths stochastic 24-worker HTTP socket/threadpool tail jitter.

### 4.2 Single-Node Policy Comparison (Calibrated RTX 5060 Ti Simulator, `L_g = 3s`, `L_c = 2s`, `SLO = 150 ms`)
- **Live Hardware Replay (`rtx5060ti_live_replay`):** `TwoTimescaleJoint` achieved the lowest SLO violation rate (`0.0125`), lowest P99 (`152.51 ms` vs `155.69 ms` baselines), and lowest GPU energy (`0.4414 J/req`), with `mean_g = 2.10` (`gpu_efficiency = 69.6 rps/g`, down from `mean_g = 4.12` before target normalization).
- **Synthetic `azure_like` (4.2×):** All policies achieved `0.0000` SLO violation; `TwoTimescaleJoint` achieved the lowest P99 (`33.12 ms`) and lowest energy (`0.5061 J/req`), with `mean_g = 2.83` (down from `4.65`).
- **Synthetic `burst` (4.2×, peaks to `474 req/s > mu_g(5)=394.81`):** `KEDA` (`0.6291`) and `TwoTimescaleJoint` (`0.6338`, lowest energy among forecast policies `0.3770 J/req`, P99 `20669.63 ms`) outperformed `MagicScalerStyle` (`0.7085`), `HPA` (`0.7147`), `PointHeadroom` (`0.7408`), and `IndependentQuantile` (`0.7615`).
- **Synthetic `ramp` (4.2×):** `TwoTimescaleJoint` achieved the **lowest SLO violation rate (`0.4804`)** and **lowest energy (`0.3131 J/req`)** across all 6 policies (beating `MagicScalerStyle` `0.4892`, `HPA` `0.5070`, `PointHeadroom` `0.6656`, `KEDA` `0.7088`, and `IndependentQuantile` `0.8482`).

### 4.3 Multi-Node Simulator Extension (`results/rtx5060ti/multinode_policy_comparison.csv`, `max_nodes = 3`, `node_provision_sec = 20 s`, `2.2×` workload scale)
Extends the calibrated single-node simulator to multi-node GPU worker provisioning (`node_provision_sec = 20 s` + pod startup `L_g = 3 s`) with load-balanced GPU capacity $\sum_i \mu_g(g_i)$:
- **`azure_like` (2.2×, `161.0 req/s` mean):** `TwoTimescaleJoint` achieved the **lowest SLO violation rate (`0.0239`)** and **lowest P99 (`217.70 ms`)** across all 6 policies (vs. `0.0288` `IndependentQuantile`, `0.0290` `PointHeadroom`, `0.0428` `MagicScalerStyle`, `0.0763` `HPA`, `0.1228` `KEDA`) and lower energy (`0.4376 J/req`) than all proactive/KEDA baselines (`0.4591–0.5463 J/req`).
- **`ramp` (2.2×, `507.6 req/s` mean):** `TwoTimescaleJoint` achieved the **lowest SLO violation rate (`0.6158`)** with the fewest scaling actions (`41` vs. `63–89` for baselines).
- **`burst` (2.2×):** `TwoTimescaleJoint` (`0.8506`, lowest P99 `74540.93 ms`) beat `MagicScalerStyle` (`0.9092`), `IndependentQuantile` (`0.9949`), `HPA` (`0.9963`), and `PointHeadroom` (`0.9966`), trailing only `KEDA` (`0.7514`, which reacted strongly to `queue_len` by keeping `mean_c = 7.20`, `mean_g = 8.11`).

### 4.4 Real Microsoft Azure Functions 2019 Trace (`azure_real_2019`, Day-1 `invocations_per_function_md.anon.d01.csv`)
Parsed via `workload/trace_generator.py --azure-csv` (`300 s`, rescaled to `[165, 322]` RPS, mean `240 RPS`):
- **Forecaster (`azure_real_forecaster_eval.csv`):**
  - `slow_Lg_3s`: uncalibrated `59.12%` → adaptive conformal **`95.62%`** (`22%` narrower GPU width than static `91.52` vs `117.43`).
  - `fast_Lc_2s`: uncalibrated `55.07%` → adaptive conformal **`95.65%`**.
- **Single-Node Policy Comparison (`azure_real_policy_comparison.csv`):** `TwoTimescaleJoint` achieved the **lowest SLO violation rate (`0.0113` vs. `0.0182` HPA, `0.0517` MagicScalerStyle, `0.0963` PointHeadroom, `0.1359` KEDA, `0.1830` IndependentQuantile)**, **lowest P99 (`228.05 ms` vs. `279.54–413.60 ms`)**, and **lowest GPU energy (`0.3111 J/req`)**.
- **Multi-Node Policy Comparison (`azure_real_multinode_comparison.csv`, `max_nodes=3`, `2.2×` scale, `515 req/s` mean):** `TwoTimescaleJoint` achieved the **lowest SLO violation rate (`0.3164` vs. `0.3516–0.5110`)** across all 6 policies.

---

## 5. Known Limitations
1. Residual target standardization (`dY = Y - Y_{t-1}`) and feature clipping fixed the non-stationary `ramp_5060ti` blowup and cut `TwoTimescaleJoint` light-load `mean_g` roughly in half (`4.65 → 2.83` on `azure_like`, `4.12 → 2.10` on `rtx5060ti_live_replay`), though short training/calibration splits (e.g., 120s `rtx5060ti_live_replay`) still limit slow-horizon conformal coverage (`86.36%–87.23%` vs. `95%` target).
2. Unconstrained host CPU throughput (`mu_c = 686.5 req/s` on 16 threads) exceeds single-GPU capacity (`268.36 req/s`), so CPU bottlenecks appear primarily under high-resolution bursts or container CPU limits (`2000m` in Kubernetes).
3. Live `k3s` testing evaluated all 6 policies over the 45 s burst (`k8s_all_policies.csv`) and 4 policies over the 90 s wave (`k8s_90s_summary.csv`, with 3 trials for `HPA` & `TwoTimescaleJoint` vs. 1 trial each for `MagicScalerStyle` & `KEDA`) using `ResNet-50` on the physical **16 GB RTX 5060 Ti**; the `24 GB` target capacity (`gpu_mem_16gb_vs_24gb.csv`) and multi-node GPU node provisioning were evaluated via parameterized simulation rather than physical 24 GB / multi-node hardware.

---

## 6. Reproducibility Commands (RTX 5060 Ti)
```bash
# Single-replica API benchmarks
.venv/bin/python workload/benchmark_api.py --spawn-server --name res_447_c1 --image data/sample_447.jpg --warmup 30 --requests 250 --concurrency 1 --results-dir results/rtx5060ti --summary-csv single_replica_summary.csv

# Multi-replica shared-GPU interference (g = 1..6)
.venv/bin/python workload/multi_replica_bench.py --max-g 6 --requests-per-replica 400 --warmup-per-replica 20 --conc-per-replica 6 --results-dir results/rtx5060ti

# Workload generation (4.2x RTX 5060 Ti scale)
.venv/bin/python workload/trace_generator.py --out-dir results/rtx5060ti/workloads --length-s 300 --scale-rps 4.2

# Forecaster evaluation (hardware + synthetic traces)
.venv/bin/python prediction/forecaster.py --workloads-dir results/rtx5060ti/workloads --hardware-trace results/rtx5060ti/hardware_trace_replay.csv --out results/rtx5060ti/forecaster_eval.csv

# Autoscaling policy simulator (single-node and multi-node RTX 5060 Ti calibrated profile)
.venv/bin/python autoscaling/simulator.py --profile rtx5060ti --workloads-dir results/rtx5060ti/workloads --hardware-trace results/rtx5060ti/hardware_trace_replay.csv --out results/rtx5060ti/policy_comparison.csv
.venv/bin/python autoscaling/simulator.py --profile rtx5060ti --max-nodes 3 --node-provision-s 20 --scale-trace 2.2 --workloads-dir results/rtx5060ti/workloads --out results/rtx5060ti/multinode_policy_comparison.csv

# In-cluster operator manifest (after building/pushing localhost:5000/gpu-autoscaling-inference:latest)
kubectl apply -f kubernetes/operator.yaml

# Charts
.venv/bin/python results/generate_charts.py --results-dir results/rtx5060ti --charts-dir results/rtx5060ti/charts --hardware-label "RTX 5060 Ti"
```

---

## 7. Live Kubernetes (`k3s`) Cluster Validation (Phase 8)

- **Cluster Stack:** `k3s` `v1.37.3+k3s1`, `containerd://2.3.7-k3s1`, `nvdp/nvidia-device-plugin` `0.20.2` (`nvidia.com/gpu: 8` time-sliced), `runtimeClassName: nvidia`, `prom/prometheus:v2.53.0` (`monitoring/prometheus-operated`), container image `localhost:5000/gpu-autoscaling-inference:latest` (`pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime`).
- **Kubernetes Pod Benchmarks (`results/rtx5060ti/k8s_summary.csv`):**
  - `k8s_e2e_447_c1` (`250` reqs): `84.04 req/s`, P50/P95/P99 `7.207 / 71.507 / 79.963 ms`, GPU inf `2.500 ms`, VRAM `443.0 MB`
  - `k8s_e2e_447_c4` (`500` reqs): `246.17 req/s`, P50/P95/P99 `15.712 / 19.566 / 20.997 ms`, GPU inf `3.125 ms`, VRAM `443.0 MB`
  - `k8s_e2e_1920_c4` (`300` reqs): `70.85 req/s`, P50/P95/P99 `59.376 / 79.137 / 108.845 ms`, GPU util `12.56%` (CPU `2000m` pod limit bottleneck under high-res decode)
  - Time-sliced GPU scaling (`gpu-model-server`): `g=1` (`k8s_gpu_g1_c4`) = `283.09 req/s` (`2.872 ms` GPU inf, `443 MB`) vs `g=3` (`k8s_gpu_g3_c12`, 3 live pods sharing RTX 5060 Ti) = `364.57 req/s` (`4.213 ms` GPU inf, `1081 MB`, matching bare-metal `g=3` `367.70 req/s`).
- **Live Cluster 6-Policy Comparison (`results/rtx5060ti/k8s_all_policies.csv`, 45 s burst slice, `3,286` requests each, `0` errors):**
  | Controller | Throughput (req/s) | Mean P50 / P95 / P99 (ms) | Mean SLO Viol | Max VRAM (MB) | Mean Power (W) | Energy (J/req) | GPU Mem-s (GB-s) | CPU Core-s |
  |---|---:|---|---:|---:|---:|---:|---:|---:|
  | `K8s_HPA_Baseline` | `65.69` | `79.13 / 272.67 / 291.93` | `0.2656` | `442.0` | `39.77` | `0.5935` | `21.16` | `95.97` |
  | `K8s_KEDA` | `66.60` | `107.14 / 295.79 / 311.04` | `0.3481` | `542.0` | `40.50` | `0.5981` | `25.69` | `86.55` |
  | `K8s_PointHeadroom` | `67.78` | `77.28 / 229.84 / 245.99` | `0.2420` | `542.0` | `41.33` | `0.6041` | `25.40` | `94.99` |
  | `K8s_IndependentQuantile` | `67.07` | `87.48 / 253.56 / 266.88` | `0.2789` | `540.0` | `41.97` | `0.6200` | `25.60` | `97.43` |
  | `K8s_MagicScalerStyle` | `68.73` | `71.62 / 204.75 / 218.50` | `0.2061` | `1179.0` | `42.69` | `0.6209` | `29.23` | `116.57` |
  | `K8s_TwoTimescaleOperator_InCluster_V2` | **`69.24`** | **`57.99 / 172.45 / 184.76`** | **`0.1796`** | `1369.0` | **`38.60`** | **`0.5584`** | `45.60` | `105.96` |
  - *(Also preserved: pre-normalization `K8s_TwoTimescaleOperator_V1` in `k8s_hpa_vs_operator.csv`: `65.64 req/s`, mean P99 `216.99 ms`, tail P99 `791.66 ms`, SLO viol `0.1766`, `2038.0 MB` max VRAM, `41.62 W`, `30.21%` CPU.)*
- **Longer Live `k3s` Experiments (`results/rtx5060ti/k8s_90s_summary.csv`, `k8s_90s_all_trials.csv`, 90 s multi-regime trace with burst + 65% high-res shift wave, `5,564` requests/trial, `0` errors; 3 repeated trials for `HPA` & `TwoTimescaleJoint`, 1 baseline trial each for `MagicScalerStyle` & `KEDA`):**
  | Controller | Trials | Mean P99 (ms) | Mean SLO Viol | Mean `g` / `c` | Scaling Actions | Energy (J/req) | GPU Mem-s | CPU Core-s | Mean Power (W) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | `HPA` | 3 | **`158.62 ± 0.26`** | **`0.1437 ± 0.0036`** | `1.00 / 2.37` | `1.33 ± 0.58` | `0.6846 ± 0.0226` | `70.82` | `191.73` | `40.49` |
  | `TwoTimescaleJoint` | 3 | `178.37 ± 6.97` | `0.1646 ± 0.0053` | `1.49 / 1.35` | `17.33 ± 0.58` | **`0.6697 ± 0.0158`** | `91.12` | `253.17` | **`38.99`** |
  | `MagicScalerStyle` | 1 | `200.57` | `0.1814` | `1.07 / 1.25` | `22` | `0.7448` | `101.93` | `262.61` | `42.91` |
  | `KEDA` | 1 | `270.67` | `0.2970` | `1.00 / 1.00` | `0` | `0.7259` | `67.35` | `167.88` | `41.18` |
  - *Precise takeaway (note unequal trial counts — 3 vs. 1):* Over 90s (`~112 RPS` peak, below single-GPU saturation), **`HPA` achieved a lower SLO violation rate (`0.1437` vs. `0.1646`)** because HPA's scale-down cooldown kept `mean_c = 2.37` CPU pods warm between waves (`1.33` actions). `TwoTimescaleJoint` achieved the **lowest GPU energy (`0.6697 J/req`)** and **lowest power (`38.99 W`)** and outperformed `MagicScalerStyle` (`0.1814`) and `KEDA` (`0.2970`) on SLO violation rate. On the sharper 45 s burst (`k8s_all_policies.csv`), `TwoTimescaleJoint` leads all baselines across SLO violations (`0.1796`), P99 (`184.76 ms`), throughput, and energy.
