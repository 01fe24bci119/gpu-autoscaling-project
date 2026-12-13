"""Cross-platform runtime helpers for inference services and benchmarks."""

import os


def configure_torch_home() -> str:
    """Set a writable TORCH_HOME directory if not already configured."""
    existing = os.environ.get("TORCH_HOME", "").strip()
    if existing:
        return existing

    if os.name == "nt" and os.path.isdir("D:\\"):
        path = r"D:\torch-cache"
    elif os.path.isdir("/app") and os.access("/app", os.W_OK):
        path = "/app/.torch-cache"
    else:
        path = os.path.join(os.path.expanduser("~"), ".cache", "torch")

    os.environ["TORCH_HOME"] = path
    return path
