
import time
import torch

from torchvision.models import resnet50, ResNet50_Weights

print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))

# Load model
weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights).eval().cuda()

# Prepare input
x = torch.randn(1, 3, 224, 224)

# Warm up model
x_gpu = x.cuda()

with torch.inference_mode():
    for _ in range(5):
        model(x_gpu)

torch.cuda.synchronize()

print("\nMODEL TRANSFER TEST")

for i in range(10):

    # Prepare CPU input
    x = torch.randn(1, 3, 224, 224)

    torch.cuda.synchronize()

    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)

    t1 = time.perf_counter()
    a.record()
    start_record_ms = (time.perf_counter() - t1) * 1000

    t2 = time.perf_counter()
    x_gpu = x.to("cuda")
    transfer_call_ms = (time.perf_counter() - t2) * 1000

    t3 = time.perf_counter()
    b.record()
    end_record_ms = (time.perf_counter() - t3) * 1000

    torch.cuda.synchronize()

    event_ms = a.elapsed_time(b)

    with torch.inference_mode():
        model(x_gpu)

    torch.cuda.synchronize()

    print(
        f"Run {i+1}: "
        f"Start={start_record_ms:.3f} ms, "
        f"Transfer={transfer_call_ms:.3f} ms, "
        f"End={end_record_ms:.3f} ms, "
        f"CUDA event={event_ms:.3f} ms"
    )
