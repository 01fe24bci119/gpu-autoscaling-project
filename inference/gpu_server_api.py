"""Standalone GPU model-server microservice (Stage 1 slow-scaling GPU tier)."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import threading
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from inference.runtime_env import configure_torch_home

configure_torch_home()

from fastapi import FastAPI, HTTPException, Request, Response
import torch
from inference.model_registry import load_vision_model

EXPECTED_SHAPE = (1, 3, 224, 224)
EXPECTED_BYTES = 1 * 3 * 224 * 224 * 4  # float32

app = FastAPI(title="GPU Model-Server Service")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name, model, weights, categories, _ = load_vision_model()
model = model.to(device)

gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-model-worker")

if device.type == "cuda":
    pinned_input = torch.empty(EXPECTED_SHAPE, dtype=torch.float32, pin_memory=True)
    transfer_start_event = torch.cuda.Event(enable_timing=True)
    transfer_end_event = torch.cuda.Event(enable_timing=True)
    infer_start_event = torch.cuda.Event(enable_timing=True)
    infer_end_event = torch.cuda.Event(enable_timing=True)
else:
    pinned_input = None
    transfer_start_event = None
    transfer_end_event = None
    infer_start_event = None
    infer_end_event = None


def _warmup_gpu():
    if device.type != "cuda":
        return
    warmup_cpu = torch.randn(EXPECTED_SHAPE, dtype=torch.float32)
    with torch.inference_mode():
        for _ in range(5):
            pinned_input.copy_(warmup_cpu)
            transfer_start_event.record()
            gpu_tensor = pinned_input.to(device, non_blocking=True)
            transfer_end_event.record()

            infer_start_event.record()
            model(gpu_tensor)
            infer_end_event.record()

            torch.cuda.synchronize()
            _ = transfer_start_event.elapsed_time(transfer_end_event)
            _ = infer_start_event.elapsed_time(infer_end_event)


gpu_executor.submit(_warmup_gpu).result()


def _run_gpu_infer(raw_bytes: bytes):
    cpu_tensor = torch.frombuffer(bytearray(raw_bytes), dtype=torch.float32).view(EXPECTED_SHAPE)

    if device.type == "cuda":
        sync_start = time.perf_counter()
        torch.cuda.synchronize()
        sync_before_ms = (time.perf_counter() - sync_start) * 1000

        pin_copy_start = time.perf_counter()
        pinned_input.copy_(cpu_tensor)
        host_pin_copy_ms = (time.perf_counter() - pin_copy_start) * 1000

        ev_s = time.perf_counter()
        transfer_start_event.record()
        event_start_record_ms = (time.perf_counter() - ev_s) * 1000

        tr_s = time.perf_counter()
        gpu_tensor = pinned_input.to(device, non_blocking=True)
        transfer_call_ms = (time.perf_counter() - tr_s) * 1000

        ev_e = time.perf_counter()
        transfer_end_event.record()
        event_end_record_ms = (time.perf_counter() - ev_e) * 1000

        sync_a = time.perf_counter()
        torch.cuda.synchronize()
        sync_after_ms = (time.perf_counter() - sync_a) * 1000

        transfer_cuda_event_ms = transfer_start_event.elapsed_time(transfer_end_event)
        transfer_wall_ms = (
            sync_before_ms
            + host_pin_copy_ms
            + event_start_record_ms
            + transfer_call_ms
            + event_end_record_ms
            + sync_after_ms
        )

        infer_start_event.record()
        inf_s = time.perf_counter()
        with torch.inference_mode():
            output = model(gpu_tensor)
        infer_end_event.record()
        torch.cuda.synchronize()
        inference_gpu_ms = infer_start_event.elapsed_time(infer_end_event)
        inference_wall_ms = (time.perf_counter() - inf_s) * 1000
    else:
        gpu_tensor = cpu_tensor.to(device)
        sync_before_ms = 0.0
        host_pin_copy_ms = 0.0
        transfer_call_ms = 0.0
        sync_after_ms = 0.0
        transfer_wall_ms = 0.0
        transfer_cuda_event_ms = None
        event_start_record_ms = 0.0
        event_end_record_ms = 0.0

        inf_s = time.perf_counter()
        with torch.inference_mode():
            output = model(gpu_tensor)
        inference_gpu_ms = None
        inference_wall_ms = (time.perf_counter() - inf_s) * 1000

    post_s = time.perf_counter()
    probs = torch.nn.functional.softmax(output[0], dim=0)
    top5 = torch.topk(probs, 5)
    predictions = [
        {"class": categories[idx.item()], "confidence": round(score.item() * 100, 2)}
        for score, idx in zip(top5.values, top5.indices)
    ]
    postprocess_ms = (time.perf_counter() - post_s) * 1000

    return predictions, {
        "sync_before_ms": sync_before_ms,
        "host_pin_copy_ms": host_pin_copy_ms,
        "transfer_call_ms": transfer_call_ms,
        "event_start_record_ms": event_start_record_ms,
        "event_end_record_ms": event_end_record_ms,
        "sync_after_ms": sync_after_ms,
        "transfer_wall_ms": transfer_wall_ms,
        "transfer_cuda_event_ms": transfer_cuda_event_ms,
        "inference_gpu_ms": inference_gpu_ms,
        "inference_wall_ms": inference_wall_ms,
        "postprocess_ms": postprocess_ms,
    }


_metrics_lock = threading.Lock()
_inference_requests_total = 0
_inference_gpu_ms_sum = 0.0
_gpu_transfer_call_ms_sum = 0.0


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "stage": "gpu_inference",
        "model_name": model_name,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
    }


@app.get("/metrics")
def metrics():
    with _metrics_lock:
        body = (
            "# HELP inference_requests_total Total GPU inference requests processed.\n"
            "# TYPE inference_requests_total counter\n"
            f"inference_requests_total {_inference_requests_total}\n"
            "# HELP inference_gpu_ms_sum Cumulative GPU kernel execution time in ms.\n"
            "# TYPE inference_gpu_ms_sum counter\n"
            f"inference_gpu_ms_sum {_inference_gpu_ms_sum:.3f}\n"
            "# HELP inference_gpu_ms_count Observation count for inference_gpu_ms.\n"
            "# TYPE inference_gpu_ms_count counter\n"
            f"inference_gpu_ms_count {_inference_requests_total}\n"
            "# HELP gpu_transfer_call_ms_sum Cumulative CPU-to-GPU transfer call time in ms.\n"
            "# TYPE gpu_transfer_call_ms_sum counter\n"
            f"gpu_transfer_call_ms_sum {_gpu_transfer_call_ms_sum:.3f}\n"
            "# HELP gpu_transfer_call_ms_count Observation count for gpu_transfer_call_ms.\n"
            "# TYPE gpu_transfer_call_ms_count counter\n"
            f"gpu_transfer_call_ms_count {_inference_requests_total}\n"
        )
    return Response(content=body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.post("/infer")
async def infer(request: Request):
    global _inference_requests_total, _inference_gpu_ms_sum, _gpu_transfer_call_ms_sum
    total_start = time.perf_counter()
    raw_bytes = await request.body()
    if len(raw_bytes) != EXPECTED_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {EXPECTED_BYTES} float32 bytes for shape {EXPECTED_SHAPE}, got {len(raw_bytes)}.",
        )

    loop = asyncio.get_running_loop()
    predictions, m = await loop.run_in_executor(gpu_executor, _run_gpu_infer, raw_bytes)
    total_ms = (time.perf_counter() - total_start) * 1000

    with _metrics_lock:
        _inference_requests_total += 1
        _inference_gpu_ms_sum += float(m["inference_gpu_ms"] or m["inference_wall_ms"])
        _gpu_transfer_call_ms_sum += float(m["transfer_call_ms"])

    return {
        "device": str(device),
        "predictions": predictions,
        "performance": {
            "sync_before_ms": round(m["sync_before_ms"], 3),
            "host_pin_copy_ms": round(m["host_pin_copy_ms"], 3),
            "transfer_call_ms": round(m["transfer_call_ms"], 3),
            "event_start_record_ms": round(m["event_start_record_ms"], 3),
            "event_end_record_ms": round(m["event_end_record_ms"], 3),
            "sync_after_ms": round(m["sync_after_ms"], 3),
            "transfer_wall_ms": round(m["transfer_wall_ms"], 3),
            "transfer_cuda_event_ms": (
                round(m["transfer_cuda_event_ms"], 3)
                if m["transfer_cuda_event_ms"] is not None
                else None
            ),
            "inference_gpu_ms": (
                round(m["inference_gpu_ms"], 3)
                if m["inference_gpu_ms"] is not None
                else None
            ),
            "inference_wall_ms": round(m["inference_wall_ms"], 3),
            "postprocess_ms": round(m["postprocess_ms"], 3),
            "total_ms": round(total_ms, 3),
        },
    }
