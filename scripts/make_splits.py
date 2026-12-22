"""Write split lists, including val/test with train duplicates removed.

A val/test item is a duplicate when its A, B and OUT images are pixel-identical to
some train item (see docs/dataset_notes.md, section 1).

Usage: python scripts/make_splits.py [--root zenodo_data/Taktpixel2025PD-CD] [--out splits]
Writes: train.txt, val.txt, test.txt, val_dedup.txt, test_dedup.txt
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pdcd.io import DEFAULT_ROOT, SPLIT_DIR  # noqa: E402


def triplet_key(root: Path, split: str, name: str) -> str:
    h = hashlib.md5()
    for sub in ("A", "B", "OUT"):
        h.update(np.asarray(Image.open(root / split / sub / name)).tobytes())
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=SPLIT_DIR)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    names = {s: sorted(p.name for p in (args.root / s / "OUT").glob("*.png")) for s in ("train", "val", "test")}
    train_keys = {triplet_key(args.root, "train", n) for n in names["train"]}
    for split, items in names.items():
        (args.out / f"{split}.txt").write_text("".join(f"{split}/{n}\n" for n in items), encoding="utf-8")
        if split == "train":
            continue
        kept = [n for n in items if triplet_key(args.root, split, n) not in train_keys]
        (args.out / f"{split}_dedup.txt").write_text("".join(f"{split}/{n}\n" for n in kept), encoding="utf-8")
        print(f"{split}: {len(items)} items, {len(kept)} after removing {len(items) - len(kept)} train duplicates")


if __name__ == "__main__":
    main()
