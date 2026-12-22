"""Torch dataset for Taktpixel2025PD-CD (file access lives in io.py)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from .io import CATEGORIES, DEFAULT_ROOT, MASK_THRESHOLD, SPLIT_DIR, Item, category_of, load_triplet, read_split  # noqa: F401

# ImageNet statistics, used by both TinyCD and LightCDNet.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


class PairDataset(Dataset):
    """Yields uint8 image tensors (3xHxW), a float mask (1xHxW) and the item index."""

    def __init__(self, items: list[Item], root: Path = DEFAULT_ROOT, augment: bool = False):
        self.items = items
        self.root = root
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        a, b, m = load_triplet(self.root, self.items[idx])
        a = torch.from_numpy(a).permute(2, 0, 1)
        b = torch.from_numpy(b).permute(2, 0, 1)
        m = torch.from_numpy(m)[None].float()
        if self.augment:
            # Same geometric transform for A, B and mask (dihedral group: flips + 90 degree rotations).
            # torch RNG is seeded per DataLoader worker, unlike numpy's global RNG.
            k = int(torch.randint(4, (1,)))
            flip = bool(torch.randint(2, (1,)))
            a, b, m = (torch.rot90(x, k, dims=(1, 2)) for x in (a, b, m))
            if flip:
                a, b, m = (torch.flip(x, dims=(2,)) for x in (a, b, m))
            a, b, m = a.contiguous(), b.contiguous(), m.contiguous()
        return a, b, m, idx


def normalize(x: torch.Tensor) -> torch.Tensor:
    """uint8 Bx3xHxW -> normalized float, on x's device."""
    return (x.float() - MEAN.to(x.device)) / STD.to(x.device)
