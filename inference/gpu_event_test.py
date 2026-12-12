import time
import torch

print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

x = torch.randn(1, 3, 224, 224)

# Move tensor to GPU once
torch.cuda.synchronize()

start = time.perf_counter()
y = x.to("cuda")
torch.cuda.synchronize()

print("\nInitial transfer:", 
      (time.perf_counter() - start) * 1000, "ms")


# Warm up CUDA events
for _ in range(5):
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    b.record()
    torch.cuda.synchronize()


# Measure event recording repeatedly
print("\nCUDA EVENT RECORDING TEST")

for i in range(10):

    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)

    t1 = time.perf_counter()
    a.record()
    start_record_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    b.record()
    end_record_ms = (time.perf_counter() - t2) * 1000

    torch.cuda.synchronize()

    event_ms = a.elapsed_time(b)

    print(
        f"Run {i+1}: "
        f"Start record={start_record_ms:.3f} ms, "
        f"End record={end_record_ms:.3f} ms, "
        f"CUDA event={event_ms:.3f} ms"
    )
