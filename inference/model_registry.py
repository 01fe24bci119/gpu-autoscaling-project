"""Shared vision model loader supporting ResNet-50 and ViT-B/16."""

import os
from torchvision.models import (
    ResNet50_Weights,
    ViT_B_16_Weights,
    resnet50,
    vit_b_16,
)

SUPPORTED_MODELS = {
    "resnet50": (resnet50, ResNet50_Weights.DEFAULT),
    "vit_b_16": (vit_b_16, ViT_B_16_Weights.DEFAULT),
}


def get_model_name(default: str = "resnet50") -> str:
    name = os.environ.get("MODEL_NAME", default).strip().lower()
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported MODEL_NAME={name!r}; expected one of {sorted(SUPPORTED_MODELS)}")
    return name


def load_vision_model(model_name: str | None = None, load_weights_model: bool = True):
    """Return (model_name, model_or_none, weights, categories, transforms)."""
    name = get_model_name() if model_name is None else model_name.strip().lower()
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported MODEL_NAME={name!r}; expected one of {sorted(SUPPORTED_MODELS)}")
    builder, weights = SUPPORTED_MODELS[name]
    model = builder(weights=weights).eval() if load_weights_model else None
    return name, model, weights, weights.meta["categories"], weights.transforms()
