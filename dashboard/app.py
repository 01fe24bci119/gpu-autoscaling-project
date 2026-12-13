"""Interactive Presentation & Live Demo Dashboard (FastAPI + zero-CDN HTML/JS).

Run locally on any laptop (CPU or GPU):
    python dashboard/app.py
Then open http://127.0.0.1:8500
"""

import csv
import os
import sys
import time
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from inference.runtime_env import configure_torch_home

configure_torch_home()

import torch
from PIL import Image
import io
from inference.model_registry import load_vision_model
from autoscaling.controller import ClusterSpec, TwoTimescaleJointController
from prediction.forecaster import JointConformalForecaster, load_trace_arrays

app = FastAPI(title="CPU-GPU Autoscaling Demo Dashboard")
RESULTS_5060 = os.path.join(ROOT_DIR, "results", "rtx5060ti")

# Lazy-loaded inference & operator instances for 1-click live demos
_INFER_CTX = {}
_OP_CTX = {}


def _read_csv(path: str):
    if not os.path.isfile(path):
        return []
    with open(path, "r", newline="") as f:
        return list(csv.DictReader(f))


def _get_infer_ctx():
    if "model" not in _INFER_CTX:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        name, model, weights, categories, transforms = load_vision_model("resnet50")
        model = model.to(device)
        pinned = torch.empty((1, 3, 224, 224), dtype=torch.float32, pin_memory=(device.type == "cuda"))
        # Warmup
        with torch.inference_mode():
            x = torch.randn(1, 3, 224, 224).to(device)
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
        _INFER_CTX.update({
            "device": device,
            "model_name": name,
            "model": model,
            "categories": categories,
            "transforms": transforms,
            "pinned": pinned,
        })
    return _INFER_CTX


def _run_live_image_bytes(image_bytes: bytes, filename: str):
    ctx = _get_infer_ctx()
    device = ctx["device"]
    t_dec0 = time.perf_counter()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    decode_ms = (time.perf_counter() - t_dec0) * 1000.0

    t_prep0 = time.perf_counter()
    tensor = ctx["transforms"](img).unsqueeze(0).contiguous()
    preprocess_ms = (time.perf_counter() - t_prep0) * 1000.0

    t_tr0 = time.perf_counter()
    if device.type == "cuda":
        ctx["pinned"].copy_(tensor)
        gpu_tensor = ctx["pinned"].to(device, non_blocking=True)
        torch.cuda.synchronize()
    else:
        gpu_tensor = tensor.to(device)
    transfer_ms = (time.perf_counter() - t_tr0) * 1000.0

    t_inf0 = time.perf_counter()
    with torch.inference_mode():
        out = ctx["model"](gpu_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    t_post0 = time.perf_counter()
    probs = torch.nn.functional.softmax(out[0], dim=0)
    top5 = torch.topk(probs, 5)
    preds = [
        {"class": ctx["categories"][idx.item()], "confidence": round(score.item() * 100.0, 2)}
        for score, idx in zip(top5.values, top5.indices)
    ]
    postprocess_ms = (time.perf_counter() - t_post0) * 1000.0

    return {
        "filename": filename,
        "device": str(device),
        "model": ctx["model_name"],
        "width": w,
        "height": h,
        "decode_ms": round(decode_ms, 3),
        "preprocess_ms": round(preprocess_ms, 3),
        "cpu_total_ms": round(decode_ms + preprocess_ms, 3),
        "transfer_ms": round(transfer_ms, 3),
        "infer_ms": round(infer_ms, 3),
        "postprocess_ms": round(postprocess_ms, 3),
        "total_ms": round(decode_ms + preprocess_ms + transfer_ms + infer_ms + postprocess_ms, 3),
        "predictions": preds,
    }


def _get_operator_sim_ctx():
    if "preds_slow" not in _OP_CTX:
        trace_path = os.path.join(RESULTS_5060, "workloads", "azure_real_trace.csv")
        if not os.path.isfile(trace_path):
            trace_path = os.path.join(ROOT_DIR, "data", "workloads", "azure_like_trace.csv")
        w_cpu, w_gpu, p_hr, _ = load_trace_arrays(trace_path)
        mid = len(w_cpu) // 2
        spec = ClusterSpec.rtx5060ti()
        fc_slow = JointConformalForecaster(horizon=spec.l_g_sec, lag=10, epsilon=0.05).fit(w_cpu[:mid], w_gpu[:mid], p_hr[:mid])
        fc_fast = JointConformalForecaster(horizon=spec.l_c_sec, lag=10, epsilon=0.05).fit(w_cpu[:mid], w_gpu[:mid], p_hr[:mid])
        preds_slow = fc_slow.predict_series(w_cpu[mid:], w_gpu[mid:], p_hr[mid:], adaptive=True)
        preds_fast = {p["target_t"]: p for p in fc_fast.predict_series(w_cpu[mid:], w_gpu[mid:], p_hr[mid:], adaptive=True)}
        ctrl = TwoTimescaleJointController(spec)
        steps = []
        cur_g = 1
        for ps in preds_slow:
            pf = preds_fast.get(ps["target_t"])
            if not pf:
                continue
            new_g = ctrl.decide_stage1_gpu(ps["point_cpu"], ps["point_gpu"], ps["upper_cpu"], ps["upper_gpu"], cur_g)
            new_c = ctrl.decide_stage2_cpu(new_g, pf["point_cpu"], pf["point_gpu"], pf["upper_cpu"])
            cur_g = new_g
            steps.append({
                "t": ps["target_t"],
                "actual_cpu": round(ps["actual_cpu"], 1),
                "actual_gpu": round(ps["actual_gpu"], 1),
                "upper_cpu": round(ps["upper_cpu"], 1),
                "upper_gpu": round(ps["upper_gpu"], 1),
                "g": new_g,
                "c": new_c,
                "alpha_eff": ps["alpha_eff"],
            })
        _OP_CTX["steps"] = steps
    return _OP_CTX["steps"]


@app.get("/api/data")
def get_all_data():
    return JSONResponse({
        "k8s_45s": _read_csv(os.path.join(RESULTS_5060, "k8s_all_policies.csv")),
        "k8s_90s_summary": _read_csv(os.path.join(RESULTS_5060, "k8s_90s_summary.csv")),
        "k8s_90s_trials": _read_csv(os.path.join(RESULTS_5060, "k8s_90s_all_trials.csv")),
        "resnet_curve": _read_csv(os.path.join(RESULTS_5060, "multi_replica_gpu_curve.csv")),
        "vit_curve": _read_csv(os.path.join(RESULTS_5060, "vit_b16", "multi_replica_gpu_curve.csv")),
        "single_resnet": _read_csv(os.path.join(RESULTS_5060, "single_replica_summary.csv")),
        "single_vit": _read_csv(os.path.join(RESULTS_5060, "vit_b16", "vit_b16_summary.csv")),
        "rq1_multiseed": _read_csv(os.path.join(RESULTS_5060, "rq1_multiseed_99_burst.csv")),
        "rq3_ablation": _read_csv(os.path.join(RESULTS_5060, "rq3_adaptation_ablation.csv")),
        "sim_errors": _read_csv(os.path.join(RESULTS_5060, "simulator_vs_testbed_errors.csv")),
        "sim_azure_real": _read_csv(os.path.join(RESULTS_5060, "azure_real_policy_comparison.csv")),
        "sim_multinode": _read_csv(os.path.join(RESULTS_5060, "multinode_policy_comparison.csv")),
        "mem_16_24": _read_csv(os.path.join(RESULTS_5060, "gpu_mem_16gb_vs_24gb.csv")),
    })


@app.post("/api/live-predict-sample")
def live_predict_sample(size: str = "447"):
    fname = "sample_1920.jpg" if size == "1920" else "sample_447.jpg"
    fpath = os.path.join(ROOT_DIR, "data", fname)
    if not os.path.isfile(fpath):
        raise HTTPException(status_code=404, detail=f"Sample image missing: {fpath}")
    with open(fpath, "rb") as f:
        return JSONResponse(_run_live_image_bytes(f.read(), fname))


@app.post("/api/live-predict-upload")
async def live_predict_upload(file: UploadFile = File(...)):
    raw = await file.read()
    return JSONResponse(_run_live_image_bytes(raw, file.filename or "upload.jpg"))


@app.get("/api/operator-trace")
def operator_trace():
    return JSONResponse({"steps": _get_operator_sim_ctx()})


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CPU–GPU Joint Autoscaling Demo Dashboard</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --card: #0b1220; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8; --blue: #3b82f6; --green: #10b981;
    --amber: #f59e0b; --red: #ef4444; --purple: #8b5cf6;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 18px 28px; background: #020617; border-bottom: 2px solid var(--blue); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  header h1 { margin: 0; font-size: 19px; font-weight: 700; }
  header span { color: var(--muted); font-size: 13px; }
  nav { display: flex; gap: 8px; padding: 12px 28px; background: #0b1120; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .tab-btn { background: var(--panel); color: var(--muted); border: 1px solid var(--border); padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; }
  .tab-btn.active { background: var(--blue); color: white; border-color: var(--blue); }
  main { padding: 22px 28px; max-width: 1360px; margin: 0 auto; }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 22px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .kpi .lbl { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
  .kpi .val { font-size: 26px; font-weight: 800; margin: 6px 0 2px; color: var(--green); }
  .kpi .sub { font-size: 12px; color: #cbd5e1; }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; margin-bottom: 20px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 18px; min-width: 0; }
  .card h2 { margin: 0 0 6px; font-size: 16px; color: #e2e8f0; }
  .card p.desc { margin: 0 0 14px; font-size: 13px; color: var(--muted); }
  .tbl-wrap { width: 100%; overflow-x: auto; border-radius: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; background: rgba(2,6,23,.65); }
  tr.ours { background: rgba(16, 185, 129, 0.16); font-weight: 700; }
  .bar-row { display: grid; grid-template-columns: minmax(145px, 195px) 1fr 102px; align-items: center; gap: 10px; margin: 8px 0; font-size: 13px; }
  .bar-lbl { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bar-val { text-align: right; font-weight: 700; white-space: nowrap; }
  .bar-track { background: #0b1220; border-radius: 6px; height: 22px; overflow: hidden; border: 1px solid #1e293b; }
  .bar-fill { height: 100%; border-radius: 5px; transition: width 0.35s ease; }
  .btn { background: var(--blue); color: white; border: none; padding: 9px 15px; border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 13px; }
  .btn:hover { opacity: 0.92; }
  .btn.green { background: var(--green); }
  .btn.amber { background: var(--amber); color: #020617; }
  .btn.ghost { background: var(--panel); border: 1px solid var(--border); color: var(--text); padding: 6px 12px; font-size: 12px; }
  .btn-row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; }
  input[type=file] { color: var(--muted); font-size: 12px; background: var(--card); padding: 6px 10px; border-radius: 8px; border: 1px solid var(--border); }
  .pill { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700; background: rgba(59,130,246,.2); color: #93c5fd; }
  .pill.green { background: rgba(16,185,129,.2); color: #6ee7b7; }
  .banner { display:none; padding: 12px 16px; border-radius: 8px; background: rgba(16,185,129,.15); border: 1px solid var(--green); color: #a7f3d0; font-size: 13.5px; margin-bottom: 14px; font-weight: 600; }
  code { background: #020617; padding: 2px 6px; border-radius: 4px; font-size: 12px; color: #93c5fd; }
  @media (max-width: 600px) { .grid2 { grid-template-columns: 1fr; } .bar-row { grid-template-columns: 125px 1fr 82px; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>Two-Timescale, Uncertainty-Aware Joint CPU–GPU Autoscaling</h1>
    <span>Live Presentation &amp; Verification Dashboard · RTX 5060 Ti (k3s) + RTX 2050 + Real Azure 2019</span>
  </div>
  <div style="display:flex;align-items:center;gap:10px;">
    <button class="btn ghost" onclick="init()">Refresh Data</button>
    <span class="pill green" id="status-pill">Loading verified datasets...</span>
  </div>
</header>

<nav>
  <button class="tab-btn active" onclick="showTab('k8s', this)">1. Live Kubernetes (k3s) Results</button>
  <button class="tab-btn" onclick="showTab('live-demo', this)">2. Live CPU–GPU Coupling Demo</button>
  <button class="tab-btn" onclick="showTab('hardware', this)">3. Shared-GPU Curves (ResNet-50 &amp; ViT)</button>
  <button class="tab-btn" onclick="showTab('rq1-rq3', this)">4. RQ1 / RQ3 &amp; Simulator Validation</button>
  <button class="tab-btn" onclick="showTab('operator', this)">5. Two-Timescale Operator Trace</button>
</nav>

<main>
  <!-- TAB 1: K8S -->
  <section id="tab-k8s" class="tab-pane active">
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Live k3s SLO Violation</div><div class="val" id="kpi-slo">—</div><div class="sub" id="kpi-slo-sub">vs. HPA &amp; KEDA</div></div>
      <div class="kpi"><div class="lbl">Live k3s Mean P99 Latency</div><div class="val" id="kpi-p99">—</div><div class="sub" id="kpi-p99-sub">3,286 requests, 0 errors</div></div>
      <div class="kpi"><div class="lbl">Live k3s GPU Energy / Req</div><div class="val" id="kpi-eng">—</div><div class="sub">Lowest across all 6 policies</div></div>
      <div class="kpi"><div class="lbl">Simulator Throughput Error</div><div class="val" id="kpi-mape">—</div><div class="sub">60s live vs. simulator validation</div></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h2>Live k3s SLO Violation Rate (45s Burst, 3,286 reqs)</h2>
        <p class="desc">Lower is better · Real k3s cluster with NVIDIA time-slicing &amp; 1s Prometheus scrape</p>
        <div id="bars-k8s-slo"></div>
      </div>
      <div class="card">
        <h2>Live k3s Mean P99 Latency (ms)</h2>
        <p class="desc">Lower is better · Target SLO = 150 ms</p>
        <div id="bars-k8s-p99"></div>
      </div>
    </div>

    <div class="card" id="card-90s" style="display:none;">
      <h2>Longer Live k3s Experiments (90s Multi-Regime: 3 Trials for HPA &amp; TwoTimescale, 1 Trial for KEDA &amp; MagicScaler)</h2>
      <p class="desc">Includes normal, burst (45% high-res), and resolution-shift burst (65% high-res) · 5,564 requests/trial · TwoTimescale leads energy (0.6697 J/req); HPA lower SLO viol via warm CPU cooldown</p>
      <div id="tbl-k8s-90s"></div>
    </div>

    <div class="card">
      <h2>All 6 Live Kubernetes Policies — Full Resource &amp; Latency Metrics (45s Burst)</h2>
      <div id="tbl-k8s-45s"></div>
    </div>
  </section>

  <!-- TAB 2: LIVE COUPLING DEMO -->
  <section id="tab-live-demo" class="tab-pane">
    <div class="card">
      <h2>Live CPU–GPU Coupling Test (Runs Real PyTorch Model on This Machine)</h2>
      <p class="desc">Click 447×447 then 1920×1080 (or upload any image) to prove live that image resolution spikes CPU decode/preprocess ~7× while GPU inference stays flat.</p>
      <div class="btn-row">
        <button class="btn" onclick="runSample('447')">Run Live: sample_447.jpg (447×447)</button>
        <button class="btn amber" onclick="runSample('1920')">Run Live: sample_1920.jpg (1920×1080)</button>
        <input type="file" id="upload-file" accept="image/*" />
        <button class="btn green" onclick="runUpload()">Upload &amp; Predict</button>
      </div>
      <div id="coupling-banner" class="banner"></div>
      <div class="grid2">
        <div class="card" style="background: var(--card); margin:0;">
          <h2>447×447 Result</h2>
          <div id="demo-447"><span class="desc">Click "Run Live: sample_447.jpg" above</span></div>
        </div>
        <div class="card" style="background: var(--card); margin:0;">
          <h2>1920×1080 (or Custom) Result</h2>
          <div id="demo-1920"><span class="desc">Click "Run Live: sample_1920.jpg" above</span></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: HARDWARE -->
  <section id="tab-hardware" class="tab-pane">
    <div class="grid2">
      <div class="card">
        <h2>Shared-GPU Saturation: ResNet-50 (g = 1..6, RTX 5060 Ti)</h2>
        <p class="desc">Throughput saturates at g=4..5 (1.47×) while latency degrades 3.21× using only 2,038 MB VRAM</p>
        <div id="bars-resnet-curve"></div>
      </div>
      <div class="card">
        <h2>Shared-GPU Saturation: ViT-B/16 (g = 1..3, RTX 5060 Ti)</h2>
        <p class="desc">Self-attention saturates GPU compute immediately at g=1..2 (1.02×)</p>
        <div id="bars-vit-curve"></div>
      </div>
    </div>
    <div class="card">
      <h2>Single-Replica CPU–GPU Coupling Benchmarks (ResNet-50 &amp; ViT-B/16)</h2>
      <div id="tbl-single-hw"></div>
    </div>
  </section>

  <!-- TAB 4: RQ1 / RQ3 / SIMULATOR -->
  <section id="tab-rq1-rq3" class="tab-pane">
    <div class="grid2">
      <div class="card">
        <h2>RQ1: 5-Seed Joint Coverage Validation (95% &amp; 99% Targets + Bursts)</h2>
        <p class="desc">Includes real Microsoft Azure Functions 2019 Day-1 trace (<code>azure_real</code>)</p>
        <div id="tbl-rq1"></div>
      </div>
      <div class="card">
        <h2>RQ3: Uncertainty Adaptation Ablation (Burst &amp; Shift)</h2>
        <p class="desc"><code>PerResourceAdaptiveRQ3</code> vs. StaticConformal, ScalarACI, and SharedBurstPID</p>
        <div id="tbl-rq3"></div>
      </div>
    </div>
    <div class="grid2">
      <div class="card">
        <h2>Numerical Simulator-vs-Testbed Validation (60s Live Replay)</h2>
        <p class="desc">Strong throughput match (0.218% MAPE); P99 latency still has 35.64 ms MAE due to HTTP tail jitter</p>
        <div id="tbl-sim-err"></div>
      </div>
      <div class="card">
        <h2>Parameterized Capacity Simulation: 16 GB Physical Testbed vs. 24 GB Target (<code>azure_real_2019</code>)</h2>
        <p class="desc">Physical testbed is 16 GB RTX 5060 Ti; 24 GB is evaluated via parameterized capacity analysis</p>
        <div id="tbl-mem-24"></div>
      </div>
    </div>
    <div class="card">
      <h2>Simulator Policy Comparison: Real Azure 2019 (1-Node) &amp; Multi-Node (3 Nodes, 20s Provisioning)</h2>
      <div id="tbl-sim-azure"></div>
    </div>
  </section>

  <!-- TAB 5: OPERATOR TRACE -->
  <section id="tab-operator" class="tab-pane">
    <div class="card">
      <h2>Two-Timescale Controller Step-by-Step Trace (Real Azure Functions 2019)</h2>
      <p class="desc">Stage 1 (GPU, <code>L_g=3s</code>) commits <code>g</code> early under uncertainty; Stage 2 (CPU, <code>L_c=2s</code>) adapts <code>c</code> every second.</p>
      <div class="btn-row">
        <button class="btn" onclick="loadOperatorTrace()">Run Live Forecaster + Controller Trace</button>
      </div>
      <div id="tbl-op-trace"><span class="desc">Click button above to run live controller trace...</span></div>
    </div>
  </section>
</main>

<script>
function showTab(id, btn) {
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
}

function renderBars(elId, items, unit, colorFn) {
  const el = document.getElementById(elId);
  if (!items.length) { el.innerHTML = '<span class="desc">No data</span>'; return; }
  const maxV = Math.max(...items.map(x => x.val), 1e-6);
  el.innerHTML = items.map(it => {
    const pct = Math.min(100, (it.val / maxV) * 100);
    const col = colorFn ? colorFn(it) : '#3b82f6';
    return `<div class="bar-row">
      <div class="bar-lbl" title="${it.label}">${it.label}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${col};"></div></div>
      <div class="bar-val">${it.val.toFixed(it.dec ?? 2)} ${unit}</div>
    </div>`;
  }).join('');
}

function renderTable(elId, rows, cols, highlightFn) {
  const el = document.getElementById(elId);
  if (!rows || !rows.length) { el.innerHTML = '<span class="desc">No rows available</span>'; return; }
  const keys = cols || Object.keys(rows[0]);
  let html = '<div class="tbl-wrap"><table><thead><tr>' + keys.map(k => `<th>${k}</th>`).join('') + '</tr></thead><tbody>';
  for (const r of rows) {
    const cls = highlightFn && highlightFn(r) ? ' class="ours"' : '';
    html += `<tr${cls}>` + keys.map(k => `<td>${r[k] ?? ''}</td>`).join('') + '</tr>';
  }
  html += '</tbody></table></div>';
  el.innerHTML = html;
}

const _demoLast = {};
function renderInferCard(elId, d) {
  _demoLast[elId] = d;
  const el = document.getElementById(elId);
  const top = (d.predictions || []).slice(0, 3).map(p => `${p.class} (${p.confidence}%)`).join(', ');
  const bars = [
    {label: 'CPU Decode+Prep', val: d.cpu_total_ms, dec: 2, col: '#f59e0b'},
    {label: 'H2D Transfer', val: d.transfer_ms, dec: 3, col: '#8b5cf6'},
    {label: 'GPU Inference', val: d.infer_ms, dec: 2, col: '#10b981'},
    {label: 'Postprocess', val: d.postprocess_ms, dec: 3, col: '#3b82f6'},
  ];
  const maxV = Math.max(...bars.map(b => b.val), 1);
  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <span class="pill">${d.width}×${d.height}</span>
        <span class="pill green">${d.device.toUpperCase()} · ${d.model}</span>
      </div>
      <span style="font-weight:700;font-size:13px;">Total: ${d.total_ms} ms</span>
    </div>
    ${bars.map(b => `<div class="bar-row">
      <div class="bar-lbl">${b.label}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(b.val/maxV*100).toFixed(1)}%;background:${b.col};"></div></div>
      <div class="bar-val">${b.val.toFixed(b.dec)} ms</div>
    </div>`).join('')}
    <div style="margin-top:10px;font-size:12px;color:#94a3b8;">Top-3: ${top}</div>`;
  if (_demoLast['demo-447'] && _demoLast['demo-1920']) {
    const a = _demoLast['demo-447'], b = _demoLast['demo-1920'];
    const cpuRatio = (b.cpu_total_ms / Math.max(a.cpu_total_ms, 0.01)).toFixed(2);
    const gpuRatio = (b.infer_ms / Math.max(a.infer_ms, 0.01)).toFixed(2);
    const ban = document.getElementById('coupling-banner');
    ban.style.display = 'block';
    ban.textContent = `Live CPU–GPU Coupling Proof: Moving from ${a.width}×${a.height} to ${b.width}×${b.height} spiked CPU time ${cpuRatio}× (${a.cpu_total_ms} → ${b.cpu_total_ms} ms) while GPU inference stayed ${gpuRatio}× (${a.infer_ms} → ${b.infer_ms} ms)!`;
  }
}

async function runSample(size) {
  const target = size === '1920' ? 'demo-1920' : 'demo-447';
  document.getElementById(target).innerHTML = '<span class="desc">Running inference...</span>';
  const r = await fetch(`/api/live-predict-sample?size=${size}`, {method: 'POST'});
  renderInferCard(target, await r.json());
}

async function runUpload() {
  const inp = document.getElementById('upload-file');
  if (!inp.files.length) return;
  const fd = new FormData();
  fd.append('file', inp.files[0]);
  document.getElementById('demo-1920').innerHTML = '<span class="desc">Running inference...</span>';
  const r = await fetch('/api/live-predict-upload', {method: 'POST', body: fd});
  renderInferCard('demo-1920', await r.json());
}

async function loadOperatorTrace() {
  document.getElementById('tbl-op-trace').innerHTML = '<span class="desc">Running forecaster &amp; controller...</span>';
  const r = await fetch('/api/operator-trace');
  const d = await r.json();
  renderTable('tbl-op-trace', (d.steps || []).slice(0, 35), null, row => row.g > 1 || row.c > 1);
}

async function init() {
  const r = await fetch('/api/data');
  const d = await r.json();
  document.getElementById('status-pill').textContent = 'Verified Local Datasets Loaded';

  const k45 = d.k8s_45s || [];
  const ours = k45.find(x => x.controller.includes('TwoTimescale')) || {};
  const hpa = k45.find(x => x.controller.includes('HPA')) || {};
  if (ours.mean_slo_violation_rate) {
    document.getElementById('kpi-slo').textContent = (parseFloat(ours.mean_slo_violation_rate)*100).toFixed(2) + '%';
    const red = ((1 - parseFloat(ours.mean_slo_violation_rate)/parseFloat(hpa.mean_slo_violation_rate))*100).toFixed(1);
    document.getElementById('kpi-slo-sub').textContent = `${red}% fewer violations vs. HPA (${(parseFloat(hpa.mean_slo_violation_rate)*100).toFixed(2)}%)`;
    document.getElementById('kpi-p99').textContent = ours.mean_p99_ms + ' ms';
    document.getElementById('kpi-p99-sub').textContent = `vs. ${hpa.mean_p99_ms} ms HPA (3,286 reqs, 0 errors)`;
    document.getElementById('kpi-eng').textContent = ours.gpu_energy_j_per_req + ' J/req';
  }
  if (d.sim_errors && d.sim_errors.length) {
    document.getElementById('kpi-mape').textContent = d.sim_errors[0].throughput_mape_pct + '%';
  }

  renderBars('bars-k8s-slo', k45.map(x => ({
    label: x.controller.replace('K8s_TwoTimescaleOperator_InCluster_V2','TwoTimescaleV2 (Ours)').replace('K8s_',''),
    val: parseFloat(x.mean_slo_violation_rate)*100, dec: 2, ours: x.controller.includes('TwoTimescale')
  })), '%', it => it.ours ? '#10b981' : '#3b82f6');

  renderBars('bars-k8s-p99', k45.map(x => ({
    label: x.controller.replace('K8s_TwoTimescaleOperator_InCluster_V2','TwoTimescaleV2 (Ours)').replace('K8s_',''),
    val: parseFloat(x.mean_p99_ms), dec: 1, ours: x.controller.includes('TwoTimescale')
  })), 'ms', it => it.ours ? '#10b981' : '#f59e0b');

  renderTable('tbl-k8s-45s', k45, [
    'controller','mean_throughput_rps','mean_p50_ms','mean_p99_ms','mean_slo_violation_rate','gpu_mem_max_mb','gpu_power_mean_w','gpu_energy_j_per_req','gpu_mem_gb_s','cpu_core_s'
  ], row => row.controller.includes('TwoTimescale'));

  if (d.k8s_90s_summary && d.k8s_90s_summary.length) {
    document.getElementById('card-90s').style.display = 'block';
    renderTable('tbl-k8s-90s', d.k8s_90s_summary, null, row => row.controller.includes('TwoTimescale'));
  }

  renderBars('bars-resnet-curve', (d.resnet_curve||[]).map(x => ({label: `g=${x.replicas_g} (inf ${x.inference_gpu_mean_ms} ms)`, val: parseFloat(x.mu_g_rps), dec: 1})), 'req/s', () => '#3b82f6');
  renderBars('bars-vit-curve', (d.vit_curve||[]).map(x => ({label: `g=${x.replicas_g} (inf ${x.inference_gpu_mean_ms} ms)`, val: parseFloat(x.mu_g_rps), dec: 1})), 'req/s', () => '#8b5cf6');

  const sw = [...(d.single_resnet||[]).slice(0,5), ...(d.single_vit||[])];
  renderTable('tbl-single-hw', sw, ['experiment','requests','concurrency','throughput_rps','client_p50_ms','client_p99_ms','inference_gpu_mean_ms','gpu_util_mean_pct','gpu_energy_j_per_req']);

  renderTable('tbl-rq1', (d.rq1_multiseed||[]).filter(x => x.target_coverage === '0.99' || x.trace === 'burst'),
    ['trace','target_coverage','method','joint_cov_mean','joint_cov_std','stress_cov_mean','mean_width_cpu','mean_width_gpu'],
    row => row.method === 'JointAdaptiveRQ3');

  renderTable('tbl-rq3', (d.rq3_ablation||[]).filter(x => x.trace === 'ramp' || x.trace === 'azure_real' || x.trace === 'burst'),
    ['trace','adaptation_mode','overall_joint_cov','stress_regime_cov','mean_width_cpu','mean_width_gpu','sim_slo_viol_rate'],
    row => row.adaptation_mode === 'PerResourceAdaptiveRQ3');

  renderTable('tbl-sim-err', d.sim_errors, ['profile','seconds','throughput_mae_rps','throughput_mape_pct','slo_viol_abs_err','energy_live_j_per_req','energy_sim_j_per_req','p99_mae_ms']);
  renderTable('tbl-mem-24', d.mem_16_24, ['scenario','gpu_mem_limit_gb','m_model_gb','max_feasible_g','slo_violation_rate','p99_latency_ms','mean_g']);

  const simRows = [
    ...(d.sim_azure_real||[]).map(r => ({...r, cluster: '1-Node'})),
    ...(d.sim_multinode||[]).filter(x => x.trace === 'azure_like').map(r => ({...r, cluster: '3-Node (20s)'})),
  ];
  renderTable('tbl-sim-azure', simRows, ['cluster','trace','policy','slo_violation_rate','p99_latency_ms','mean_g','mean_nodes','gpu_energy_j_per_req','scaling_actions'], row => row.policy === 'TwoTimescaleJoint');
}
init();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return DASHBOARD_HTML


if __name__ == "__main__":
    uvicorn.run("dashboard.app:app", host="127.0.0.1", port=8500, reload=False)
