
import os
import io
import sys
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from inference.runtime_env import configure_torch_home

configure_torch_home()

import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from inference.model_registry import load_vision_model


# --------------------------------------------------
# 1. Initialize FastAPI
# --------------------------------------------------

app = FastAPI(title="GPU Inference API")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# 2. Load vision model & GPU worker resources
# --------------------------------------------------

model_name, model, weights, categories, _transforms = load_vision_model()
print(f"Loading {model_name}...")
model = model.to(device)

# Dedicated single-thread executor keeps all CUDA calls on the same warmed OS thread
# and prevents concurrent worker threads from stalling each other on the default stream.
gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-worker")

if device.type == "cuda":
    pinned_input = torch.empty(
        (1, 3, 224, 224),
        dtype=torch.float32,
        memory_format=torch.channels_last,
        pin_memory=True,
    )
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


# --------------------------------------------------
# 3. Warm up H2D transfer, CUDA events, and model
# --------------------------------------------------

def _warmup_gpu():
    if device.type != "cuda":
        return

    # Warm up using a CPU tensor in the same channels-last layout produced by
    # weights.transforms() so pinned staging, H2D DMA, CUDA events, and cuDNN
    # channels-last kernels are all initialized on the gpu-worker thread.
    warmup_cpu = torch.randn(1, 3, 224, 224).to(memory_format=torch.channels_last)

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

print(f"{model_name} loaded successfully on:", device)


# --------------------------------------------------
# 4. Home endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "GPU Inference API is running",
        "device": str(device)
    }


# --------------------------------------------------
# 5. Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "device": str(device),
        "cuda_available": torch.cuda.is_available()
    }


def _decode_and_preprocess(image_bytes: bytes):
    decode_start = time.perf_counter()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_width, image_height = image.size
    decode_ms = (time.perf_counter() - decode_start) * 1000

    preprocess_start = time.perf_counter()
    input_tensor = weights.transforms()(image).unsqueeze(0)
    preprocess_ms = (time.perf_counter() - preprocess_start) * 1000

    return input_tensor, image_width, image_height, decode_ms, preprocess_ms


def _run_gpu_transfer_and_inference(input_tensor: torch.Tensor):
    if device.type == "cuda":
        sync_start = time.perf_counter()
        torch.cuda.synchronize()
        sync_before_ms = (time.perf_counter() - sync_start) * 1000

        # Stage pageable CPU tensor into pre-allocated pinned host memory
        # so the subsequent H2D copy can be queued asynchronously.
        pin_copy_start = time.perf_counter()
        pinned_input.copy_(input_tensor)
        host_pin_copy_ms = (time.perf_counter() - pin_copy_start) * 1000

        event_start_time = time.perf_counter()
        transfer_start_event.record()
        event_start_record_ms = (time.perf_counter() - event_start_time) * 1000

        transfer_call_start = time.perf_counter()
        gpu_tensor = pinned_input.to(device, non_blocking=True)
        transfer_call_ms = (time.perf_counter() - transfer_call_start) * 1000

        event_end_time = time.perf_counter()
        transfer_end_event.record()
        event_end_record_ms = (time.perf_counter() - event_end_time) * 1000

        sync_after_start = time.perf_counter()
        torch.cuda.synchronize()
        sync_after_ms = (time.perf_counter() - sync_after_start) * 1000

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
        inference_start = time.perf_counter()
        with torch.inference_mode():
            output = model(gpu_tensor)
        infer_end_event.record()
        torch.cuda.synchronize()
        inference_gpu_ms = infer_start_event.elapsed_time(infer_end_event)
        inference_wall_ms = (time.perf_counter() - inference_start) * 1000
    else:
        gpu_tensor = input_tensor.to(device)
        sync_before_ms = 0.0
        host_pin_copy_ms = 0.0
        transfer_call_ms = 0.0
        sync_after_ms = 0.0
        transfer_wall_ms = 0.0
        transfer_cuda_event_ms = None
        event_start_record_ms = 0.0
        event_end_record_ms = 0.0

        inference_start = time.perf_counter()
        with torch.inference_mode():
            output = model(gpu_tensor)
        inference_gpu_ms = None
        inference_wall_ms = (time.perf_counter() - inference_start) * 1000

    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5 = torch.topk(probabilities, 5)
    predictions = [
        {
            "class": categories[index.item()],
            "confidence": round(score.item() * 100, 2),
        }
        for score, index in zip(top5.values, top5.indices)
    ]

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
    }


# --------------------------------------------------
# 6. Image prediction endpoint
# --------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file.",
        )

    try:
        total_start = time.perf_counter()

        image_bytes = await file.read()

        input_tensor, image_width, image_height, decode_ms, preprocess_ms = (
            await asyncio.to_thread(_decode_and_preprocess, image_bytes)
        )

        loop = asyncio.get_running_loop()
        predictions, gpu_metrics = await loop.run_in_executor(
            gpu_executor, _run_gpu_transfer_and_inference, input_tensor
        )

        total_ms = (time.perf_counter() - total_start) * 1000

        return {
            "filename": file.filename,
            "image_width": image_width,
            "image_height": image_height,
            "device": str(device),
            "predictions": predictions,
            "performance": {
                "decode_ms": round(decode_ms, 3),
                "preprocessing_ms": round(preprocess_ms, 3),
                "sync_before_ms": round(gpu_metrics["sync_before_ms"], 3),
                "host_pin_copy_ms": round(gpu_metrics["host_pin_copy_ms"], 3),
                "transfer_call_ms": round(gpu_metrics["transfer_call_ms"], 3),
                "event_start_record_ms": round(gpu_metrics["event_start_record_ms"], 3),
                "event_end_record_ms": round(gpu_metrics["event_end_record_ms"], 3),
                "sync_after_ms": round(gpu_metrics["sync_after_ms"], 3),
                "transfer_wall_ms": round(gpu_metrics["transfer_wall_ms"], 3),
                "transfer_cuda_event_ms": (
                    round(gpu_metrics["transfer_cuda_event_ms"], 3)
                    if gpu_metrics["transfer_cuda_event_ms"] is not None
                    else None
                ),
                "inference_gpu_ms": (
                    round(gpu_metrics["inference_gpu_ms"], 3)
                    if gpu_metrics["inference_gpu_ms"] is not None
                    else None
                ),
                "inference_wall_ms": round(gpu_metrics["inference_wall_ms"], 3),
                "total_ms": round(total_ms, 3),
            },
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Image processing failed: {str(error)}",
        )
