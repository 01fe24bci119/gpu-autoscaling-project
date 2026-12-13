
import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from inference.runtime_env import configure_torch_home

configure_torch_home()

import torch
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights


def main():
    if len(sys.argv) != 2:
        print('Usage: python predict.py "path-to-image"')
        return

    image_path = sys.argv[1]

    if not os.path.isfile(image_path):
        print("ERROR: Image file not found:", image_path)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Execution device:", device)

    # Load pretrained ResNet-50
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights).eval().to(device)

    # Prepare image on CPU
    start_preprocess = time.perf_counter()

    image = Image.open(image_path).convert("RGB")
    input_tensor = weights.transforms()(image).unsqueeze(0)

    preprocessing_time = time.perf_counter() - start_preprocess

    # Move input to GPU and run inference
    input_tensor = input_tensor.to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    start_inference = time.perf_counter()

    with torch.inference_mode():
        output = model(input_tensor)

    if device.type == "cuda":
        torch.cuda.synchronize()

    inference_time = time.perf_counter() - start_inference

    # Get top 5 predictions
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top5 = torch.topk(probabilities, 5)

    categories = weights.meta["categories"]

    print("\nTOP 5 PREDICTIONS")
    print("-----------------")

    for score, index in zip(top5.values, top5.indices):
        print(f"{categories[index.item()]}: {score.item() * 100:.2f}%")

    print("\nPERFORMANCE")
    print("-----------")
    print(f"Preprocessing time: {preprocessing_time * 1000:.2f} ms")
    print(f"Inference time: {inference_time * 1000:.2f} ms")

    if device.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"Peak GPU memory allocated: {peak_memory:.2f} MB")


if __name__ == "__main__":
    main()
