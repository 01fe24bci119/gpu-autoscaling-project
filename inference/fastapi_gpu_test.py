
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor

import torch
from fastapi import FastAPI
import uvicorn

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-test-worker")

if device.type == "cuda":
    pinned_input = torch.empty((1, 3, 224, 224), dtype=torch.float32, pin_memory=True)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
else:
    pinned_input = None
    start_event = None
    end_event = None


def _warmup_gpu():
    if device.type != "cuda":
        return
    warmup_cpu = torch.randn(1, 3, 224, 224)
    for _ in range(5):
        pinned_input.copy_(warmup_cpu)
        start_event.record()
        _ = pinned_input.to(device, non_blocking=True)
        end_event.record()
        torch.cuda.synchronize()
        _ = start_event.elapsed_time(end_event)


gpu_executor.submit(_warmup_gpu).result()


def _run_gpu_test(x: torch.Tensor):
    if device.type != "cuda":
        t2 = time.perf_counter()
        x_gpu = x.to(device)
        transfer_call_ms = (time.perf_counter() - t2) * 1000
        return {
            "device": str(x_gpu.device),
            "start_record_ms": 0.0,
            "transfer_call_ms": round(transfer_call_ms, 3),
            "end_record_ms": 0.0,
            "cuda_event_ms": 0.0,
        }

    torch.cuda.synchronize()
    pinned_input.copy_(x)

    t1 = time.perf_counter()
    start_event.record()
    start_record_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    x_gpu = pinned_input.to(device, non_blocking=True)
    transfer_call_ms = (time.perf_counter() - t2) * 1000

    t3 = time.perf_counter()
    end_event.record()
    end_record_ms = (time.perf_counter() - t3) * 1000

    torch.cuda.synchronize()
    event_ms = start_event.elapsed_time(end_event)

    return {
        "device": str(x_gpu.device),
        "start_record_ms": round(start_record_ms, 3),
        "transfer_call_ms": round(transfer_call_ms, 3),
        "end_record_ms": round(end_record_ms, 3),
        "cuda_event_ms": round(event_ms, 3),
    }


@app.get("/gpu-test")
async def gpu_test():
    x = torch.randn(1, 3, 224, 224)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(gpu_executor, _run_gpu_test, x)


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8001,
        reload=False,
        workers=1,
    )