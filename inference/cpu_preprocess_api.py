"""Standalone CPU preprocessing microservice (Stage 2 fast-scaling CPU tier)."""

import asyncio
import http.client
import io
import json
import os
import sys
import threading
import time
import urllib.parse

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from inference.runtime_env import configure_torch_home

configure_torch_home()

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from PIL import Image
from inference.model_registry import load_vision_model

app = FastAPI(title="CPU Preprocessing Service")

model_name, _, weights, _, transforms = load_vision_model(load_weights_model=False)
GPU_SERVER_URL = os.environ.get("GPU_SERVER_URL", "http://127.0.0.1:8004/infer")
_parsed_gpu_url = urllib.parse.urlparse(GPU_SERVER_URL)
_GPU_HOST = _parsed_gpu_url.hostname or "127.0.0.1"
_GPU_PORT = _parsed_gpu_url.port or (443 if _parsed_gpu_url.scheme == "https" else 80)
_GPU_PATH = _parsed_gpu_url.path or "/infer"
_thread_local = threading.local()

_metrics_lock = threading.Lock()
_preprocess_requests_total = 0
_preprocess_work_units_total = 0.0
_preprocess_duration_ms_sum = 0.0
_highres_ema = 0.0
_HIGHRES_PIXEL_THRESHOLD = 1280 * 720
_BASELINE_CPU_MS = 5.26


def _record_cpu_metrics(width: int, height: int, decode_ms: float, preprocess_ms: float):
    global _preprocess_requests_total, _preprocess_work_units_total, _preprocess_duration_ms_sum, _highres_ema
    cpu_ms = decode_ms + preprocess_ms
    work_units = max(1.0, cpu_ms / _BASELINE_CPU_MS)
    is_highres = 1.0 if (width * height) >= _HIGHRES_PIXEL_THRESHOLD else 0.0
    with _metrics_lock:
        _preprocess_requests_total += 1
        _preprocess_work_units_total += work_units
        _preprocess_duration_ms_sum += cpu_ms
        _highres_ema = 0.8 * _highres_ema + 0.2 * is_highres if _preprocess_requests_total > 1 else is_highres


def _preprocess_bytes(image_bytes: bytes):
    decode_start = time.perf_counter()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_width, image_height = image.size
    decode_ms = (time.perf_counter() - decode_start) * 1000

    preprocess_start = time.perf_counter()
    tensor = transforms(image).unsqueeze(0).contiguous()
    tensor_bytes = tensor.numpy().tobytes()
    preprocess_ms = (time.perf_counter() - preprocess_start) * 1000

    return tensor_bytes, image_width, image_height, decode_ms, preprocess_ms


def _get_gpu_conn() -> http.client.HTTPConnection:
    conn = getattr(_thread_local, "gpu_conn", None)
    if conn is None:
        cls = http.client.HTTPSConnection if _parsed_gpu_url.scheme == "https" else http.client.HTTPConnection
        conn = cls(_GPU_HOST, _GPU_PORT, timeout=60)
        _thread_local.gpu_conn = conn
    return conn


def _forward_to_gpu(tensor_bytes: bytes) -> dict:
    headers = {"Content-Type": "application/octet-stream", "Connection": "keep-alive"}
    for attempt in range(2):
        conn = _get_gpu_conn()
        try:
            conn.request("POST", _GPU_PATH, body=tensor_bytes, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status >= 400:
                raise RuntimeError(f"GPU server error {resp.status}: {raw.decode('utf-8', errors='replace')}")
            return json.loads(raw.decode("utf-8"))
        except (http.client.HTTPException, OSError):
            conn.close()
            _thread_local.gpu_conn = None
            if attempt == 1:
                raise


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "stage": "cpu_preprocess",
        "model_name": model_name,
        "gpu_server_url": GPU_SERVER_URL,
    }


@app.get("/metrics")
def metrics():
    with _metrics_lock:
        body = (
            "# HELP preprocess_requests_total Total image preprocessing requests.\n"
            "# TYPE preprocess_requests_total counter\n"
            f"preprocess_requests_total {_preprocess_requests_total}\n"
            "# HELP preprocess_work_units_total Cumulative CPU work units normalized to 447x447 baseline.\n"
            "# TYPE preprocess_work_units_total counter\n"
            f"preprocess_work_units_total {_preprocess_work_units_total:.4f}\n"
            "# HELP preprocess_highres_ratio EMA fraction of high-resolution input images.\n"
            "# TYPE preprocess_highres_ratio gauge\n"
            f"preprocess_highres_ratio {_highres_ema:.4f}\n"
            "# HELP preprocess_duration_ms_sum Total CPU decode and transform time in ms.\n"
            "# TYPE preprocess_duration_ms_sum counter\n"
            f"preprocess_duration_ms_sum {_preprocess_duration_ms_sum:.3f}\n"
            "# HELP preprocess_duration_ms_count Observation count for preprocess_duration_ms.\n"
            "# TYPE preprocess_duration_ms_count counter\n"
            f"preprocess_duration_ms_count {_preprocess_requests_total}\n"
        )
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.post("/preprocess")
async def preprocess(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    try:
        image_bytes = await file.read()
        tensor_bytes, w, h, decode_ms, preprocess_ms = await asyncio.to_thread(
            _preprocess_bytes, image_bytes
        )
        _record_cpu_metrics(w, h, decode_ms, preprocess_ms)
        return Response(
            content=tensor_bytes,
            media_type="application/octet-stream",
            headers={
                "X-Decode-Ms": f"{decode_ms:.3f}",
                "X-Preprocess-Ms": f"{preprocess_ms:.3f}",
                "X-Image-Width": str(w),
                "X-Image-Height": str(h),
            },
        )
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Preprocessing failed: {error}")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    try:
        total_start = time.perf_counter()
        image_bytes = await file.read()
        tensor_bytes, w, h, decode_ms, preprocess_ms = await asyncio.to_thread(
            _preprocess_bytes, image_bytes
        )
        _record_cpu_metrics(w, h, decode_ms, preprocess_ms)

        forward_start = time.perf_counter()
        gpu_resp = await asyncio.to_thread(_forward_to_gpu, tensor_bytes)
        gpu_rpc_ms = (time.perf_counter() - forward_start) * 1000
        total_ms = (time.perf_counter() - total_start) * 1000

        gpu_perf = gpu_resp.get("performance", {})
        return {
            "filename": file.filename,
            "image_width": w,
            "image_height": h,
            "device": gpu_resp.get("device"),
            "predictions": gpu_resp.get("predictions", []),
            "performance": {
                "decode_ms": round(decode_ms, 3),
                "preprocessing_ms": round(preprocess_ms, 3),
                "gpu_rpc_ms": round(gpu_rpc_ms, 3),
                **gpu_perf,
                "total_ms": round(total_ms, 3),
            },
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Pipeline prediction failed: {error}")
