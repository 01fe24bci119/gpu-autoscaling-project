
import torch
import time

print("GPU:", torch.cuda.get_device_name(0))

# Create a sample input tensor on the CPU
x = torch.randn(1, 3, 224, 224)

# First transfer: CUDA initialization and warm-up
y = x.to("cuda")
torch.cuda.synchronize()

print("\nRepeated GPU transfer measurements:")

times = []

# Measure 10 transfers in the same Python process
for i in range(10):
    start = time.perf_counter()

    y = x.to("cuda")
    torch.cuda.synchronize()

    elapsed_ms = (time.perf_counter() - start) * 1000
    times.append(elapsed_ms)

    print(f"Test {i + 1}: {elapsed_ms:.3f} ms")

print("\nAverage transfer time:", round(sum(times) / len(times), 3), "ms")
