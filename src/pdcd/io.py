"""Dataset file access without a torch dependency.

Conventions (see docs/dataset_notes.md):
- Ground truth = mask channel 0 > MASK_THRESHOLD (masks are 0-255, not binary).
- Category = filename prefix before the first underscore.
- Split lists live in splits/*.txt as "<split folder>/<file name>" lines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CATEGORIES = ("blackspot", "colorshift", "friction", "hair", "line", "pinhole")
DEFAULT_ROOT = Path("zenodo_data/Taktpixel2025PD-CD")
SPLIT_DIR = Path("splits")
MASK_THRESHOLD = 127

Item = tuple[str, str]  # (split folder, file name)


def category_of(name: str) -> str:
    return name.split("_", 1)[0]


def read_split(list_name: str, split_dir: Path = SPLIT_DIR) -> list[Item]:
    lines = (split_dir / f"{list_name}.txt").read_text(encoding="utf-8").split()
    return [tuple(line.split("/", 1)) for line in lines]


def load_triplet(root: Path, item: Item) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return A (HxWx3 uint8), B (HxWx3 uint8), mask (HxW bool)."""
    split, name = item
    d = root / split
    a = np.array(Image.open(d / "A" / name).convert("RGB"))
    b = np.array(Image.open(d / "B" / name).convert("RGB"))
    m = np.asarray(Image.open(d / "OUT" / name))
    if m.ndim == 3:
        m = m[..., 0]
    return a, b, m > MASK_THRESHOLD
