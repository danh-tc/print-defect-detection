from __future__ import annotations

from torch import nn

from .lightcdnet import LightCDNet
from .tinycd import TinyCD

MODELS = {
    "tinycd": lambda: TinyCD(pretrained=True),
    "lightcdnet": lambda: LightCDNet("small"),
}


def build_model(name: str) -> nn.Module:
    try:
        return MODELS[name]()
    except KeyError:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODELS)}") from None


def count_params(model: nn.Module) -> int:
    """Parameters used at inference (excludes training-only auxiliary heads)."""
    modules = model.inference_modules() if hasattr(model, "inference_modules") else [model]
    return sum(p.numel() for m in modules for p in m.parameters())
