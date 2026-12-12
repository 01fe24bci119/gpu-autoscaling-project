
import os
import sys
import csv
import time
import statistics

os.environ["TORCH_HOME"] = r"D:\torch-cache"

import torch
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights


WARMUP_REQUESTS = 10
MEASURED_REQUESTS = 50


def percentile(values, percent):
    ordered = sorted(values)
    index = round((percent / 100) * (len(ordered) - 1))
    return ordered[index]


def main():
    if len(sys.argv) != 2:
        print('Usage: python benchmark.py "path-to-image"')
        return

    image_path = sys.argv[1]

    if not os.path.isfile(image_path):
        print("ERROR: Image not found:", image_path)
        return

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU is not available.")
        return

    device = torch.device("cuda")

    print("Loading ResNet-50...")

    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights).eval().to(device)

    print("Model loaded on:", device)

    # Read and prepare image
    with Image.open(image_path) as image:
        image_width, image_height = image.size
        image = image.convert("RGB")

        preprocess_start = time.perf_counter()
        input_tensor = weights.transforms()(image).unsqueeze(0)
        initial_preprocessing_ms = (
            time.perf_counter() - preprocess_start
        ) * 1000

    # Warm-up
    print(f"Performing {WARMUP_REQUESTS} warm-up requests...")

    gpu_input = input_tensor.to(device)

    with torch.inference_mode():
        for _ in range(WARMUP_REQUESTS):
            _ = model(gpu_input)

    torch.cuda.synchronize()

    print(f"Measuring {MEASURED_REQUESTS} requests...")

    preprocessing_times = []
    transfer_times = []
    inference_times = []
    total_times = []

    output_file = r"results\laptop_resnet50_benchmark.csv"

    os.makedirs("results", exist_ok=True)

    with open(output_file, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "request_id",
            "image_width",
            "image_height",
            "preprocessing_ms",
            "transfer_ms",
            "inference_ms",
            "total_ms",
            "gpu_memory_allocated_mb"
        ])

        for request_id in range(1, MEASURED_REQUESTS + 1):

            total_start = time.perf_counter()

            # CPU preprocessing
            with Image.open(image_path) as image:
                image = image.convert("RGB")

                preprocess_start = time.perf_counter()
                cpu_input = weights.transforms()(image).unsqueeze(0)
                preprocess_ms = (
                    time.perf_counter() - preprocess_start
                ) * 1000

            # CPU to GPU transfer
            torch.cuda.synchronize()
            transfer_start = time.perf_counter()

            gpu_input = cpu_input.to(device)

            torch.cuda.synchronize()
            transfer_ms = (
                time.perf_counter() - transfer_start
            ) * 1000

            # GPU inference
            torch.cuda.synchronize()
            inference_start = time.perf_counter()

            with torch.inference_mode():
                output = model(gpu_input)

            torch.cuda.synchronize()
            inference_ms = (
                time.perf_counter() - inference_start
            ) * 1000

            total_ms = (
                time.perf_counter() - total_start
            ) * 1000

            memory_mb = (
                torch.cuda.memory_allocated() / (1024 ** 2)
            )

            preprocessing_times.append(preprocess_ms)
            transfer_times.append(transfer_ms)
            inference_times.append(inference_ms)
            total_times.append(total_ms)

            writer.writerow([
                request_id,
                image_width,
                image_height,
                round(preprocess_ms, 3),
                round(transfer_ms, 3),
                round(inference_ms, 3),
                round(total_ms, 3),
                round(memory_mb, 3)
            ])

            if request_id % 10 == 0:
                print(f"Completed {request_id}/{MEASURED_REQUESTS}")

    print("\nBENCHMARK RESULTS")
    print("-----------------")

    for name, values in [
        ("Preprocessing", preprocessing_times),
        ("GPU transfer", transfer_times),
        ("GPU inference", inference_times),
        ("Total request latency", total_times)
    ]:
        print(f"\n{name}")
        print(f"Average: {statistics.mean(values):.3f} ms")
        print(f"P50:     {percentile(values, 50):.3f} ms")
        print(f"P95:     {percentile(values, 95):.3f} ms")
        print(f"P99:     {percentile(values, 99):.3f} ms")

    print("\nInitial preprocessing time:",
          f"{initial_preprocessing_ms:.3f} ms")

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
