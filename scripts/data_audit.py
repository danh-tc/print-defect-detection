"""Audit the Taktpixel2025PD-CD dataset.

Computes per-image statistics (mask, A/B contrast, alignment, provenance),
pooled per-category separability of naive differencing, and duplicate checks.

Usage:
    python scripts/data_audit.py [--root zenodo_data/Taktpixel2025PD-CD] [--out outputs/data_audit]

Outputs (in --out):
    per_image.csv       one row per image triplet
    separability.csv    per-category AP / best-F1 of raw |A-B| scores (global threshold)
    samples.png         example triplets per category
    report.txt          summary tables printed to stdout
"""

from __future__ import annotations

import argparse
import hashlib
import io
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from skimage.color import deltaE_cie76, rgb2lab
from skimage.measure import label, regionprops
from skimage.registration import phase_cross_correlation

SPLITS = ("train", "val", "test")
CATEGORIES = ("blackspot", "colorshift", "friction", "hair", "line", "pinhole")
# Histogram bins for pooled pixel-score separability.
DE_BINS = np.linspace(0, 100, 401)
GRAY_BINS = np.linspace(0, 255, 256)


def parse_name(name: str) -> dict:
    parts = Path(name).stem.split("_")
    return {
        "category": parts[0],
        "source": parts[1],
        "product": "_".join(parts[2:-2]),
        "sheet": "_".join(parts[1:-1]),
        "patch": int(parts[-1]),
    }


def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def image_stats(a: np.ndarray, b: np.ndarray, out: np.ndarray, hists: dict, cat: str) -> dict:
    m = out[..., 0]
    pos_any, pos_half, pos_full = m > 0, m > 127, m == 255
    soft = pos_any & ~pos_full
    n_any = int(pos_any.sum())

    rec = {
        "frac_any": pos_any.mean(),
        "frac_half": pos_half.mean(),
        "frac_full": pos_full.mean(),
        "soft_ratio": soft.sum() / n_any if n_any else np.nan,
        "mask_channels_equal": bool((out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()),
    }
    # Are soft values a thin rim around the core (anti-aliasing) or standalone?
    if pos_half.any() and soft.any():
        near_core = ndimage.binary_dilation(pos_half, iterations=3)
        rec["soft_near_core"] = (soft & near_core).sum() / soft.sum()
    else:
        rec["soft_near_core"] = np.nan

    # Connected components of the binarised (>127) mask.
    lab = label(pos_half, connectivity=2)
    props = regionprops(lab)
    rec["n_components"] = len(props)
    if props:
        big = max(props, key=lambda p: p.area)
        minr, minc, maxr, maxc = big.bbox
        rec["largest_area"] = big.area
        rec["largest_bbox_h"] = maxr - minr
        rec["largest_bbox_w"] = maxc - minc
        rec["elongation"] = big.axis_major_length / max(big.axis_minor_length, 1.0)
        cy, cx = np.argwhere(pos_half).mean(axis=0)
        rec["centroid_dist"] = float(np.hypot(cy - 127.5, cx - 127.5))
        # Thin structures: share of defect pixels within 1px of the defect border.
        rec["border_ratio"] = (pos_half & ~ndimage.binary_erosion(pos_half)).sum() / pos_half.sum()
    else:
        for k in ("largest_area", "largest_bbox_h", "largest_bbox_w", "elongation", "centroid_dist", "border_ratio"):
            rec[k] = np.nan

    # Contrast between master and target.
    de = deltaE_cie76(rgb2lab(a), rgb2lab(b))
    ga = a.astype(np.float32).mean(axis=2)
    gb = b.astype(np.float32).mean(axis=2)
    gdiff = np.abs(ga - gb)
    bg = ~ndimage.binary_dilation(pos_any, iterations=5)
    rec["de_bg_mean"] = de[bg].mean()
    rec["de_bg_p99"] = np.percentile(de[bg], 99)
    rec["gray_bg_mean"] = gdiff[bg].mean()
    if pos_half.any():
        rec["de_in_mean"] = de[pos_half].mean()
        rec["gray_in_mean"] = gdiff[pos_half].mean()
        rec["signed_gray_in"] = (gb - ga)[pos_half].mean()  # <0: target darker (ink added)
        rec["cnr_de"] = (rec["de_in_mean"] - rec["de_bg_mean"]) / (de[bg].std() + 1e-6)
    else:
        rec["de_in_mean"] = rec["gray_in_mean"] = rec["signed_gray_in"] = rec["cnr_de"] = np.nan

    # Pooled histograms for per-category separability (ignore soft rim pixels).
    neg = ~pos_any
    h = hists[cat]
    h["de_pos"] += np.histogram(de[pos_half], DE_BINS)[0]
    h["de_neg"] += np.histogram(de[neg], DE_BINS)[0]
    h["gray_pos"] += np.histogram(gdiff[pos_half], GRAY_BINS)[0]
    h["gray_neg"] += np.histogram(gdiff[neg], GRAY_BINS)[0]

    # Global misalignment between master and target.
    shift, _, _ = phase_cross_correlation(ga, gb, upsample_factor=10, normalization=None)
    rec["shift_px"] = float(np.hypot(*shift))

    # Content of the master patch.
    rec["a_mean_gray"] = ga.mean()
    rec["a_std_gray"] = ga.std()
    rec["a_white_frac"] = (ga > 230).mean()
    return rec


def separability(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float, float]:
    """AP, best F1 and its threshold index for a score thresholded at each bin edge."""
    tp = np.cumsum(pos[::-1])[::-1].astype(np.float64)  # score >= bin
    fp = np.cumsum(neg[::-1])[::-1].astype(np.float64)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(pos.sum(), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    # AP as step-wise area under PR (recall decreasing with threshold).
    r = np.append(recall, 0.0)
    ap = float(np.sum((r[:-1] - r[1:]) * precision))
    i = int(np.argmax(f1))
    return ap, float(f1[i]), i


def save_samples(root: Path, df: pd.DataFrame, path: Path, per_cat: int = 3, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    for cat in CATEGORIES:
        sub = df[(df.split == "test") & (df.category == cat)]
        rows += [sub.iloc[i] for i in rng.choice(len(sub), size=min(per_cat, len(sub)), replace=False)]
    fig, axes = plt.subplots(len(rows), 4, figsize=(8, 2 * len(rows)))
    for r, row in enumerate(rows):
        d = root / row.split
        a, b = load_rgb(d / "A" / row["name"]), load_rgb(d / "B" / row["name"])
        m = np.asarray(Image.open(d / "OUT" / row["name"]))[..., 0]
        de = deltaE_cie76(rgb2lab(a), rgb2lab(b))
        for c, (img, title) in enumerate([(a, "A"), (b, "B"), (m, "OUT"), (de, "dE(A,B)")]):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255 if c < 3 else 30)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=9)
        axes[r, 0].set_ylabel(row.category, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("zenodo_data/Taktpixel2025PD-CD"))
    parser.add_argument("--out", type=Path, default=Path("outputs/data_audit"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    hists = defaultdict(lambda: {k: np.zeros(len(DE_BINS) - 1 if k.startswith("de") else len(GRAY_BINS) - 1)
                                 for k in ("de_pos", "de_neg", "gray_pos", "gray_neg")})
    records, hashes = [], defaultdict(list)
    for split in SPLITS:
        names = sorted(p.name for p in (args.root / split / "OUT").glob("*.png"))
        for i, name in enumerate(names, 1):
            d = args.root / split
            a, b = load_rgb(d / "A" / name), load_rgb(d / "B" / name)
            out = np.asarray(Image.open(d / "OUT" / name).convert("RGB"))
            meta = parse_name(name)
            rec = {"split": split, "name": name, **meta}
            rec.update(image_stats(a, b, out, hists, meta["category"]))
            records.append(rec)
            ha, hb, ho = (hashlib.md5(x.tobytes()).hexdigest() for x in (a, b, out))
            hashes[("A", ha)].append((split, name))
            hashes[("B", hb)].append((split, name))
            hashes[("triplet", ha + hb + ho)].append((split, name))
            if i % 500 == 0:
                print(f"  {split}: {i}/{len(names)}", flush=True)
    df = pd.DataFrame(records)
    df.to_csv(args.out / "per_image.csv", index=False)

    sep = []
    for cat in CATEGORIES:
        h = hists[cat]
        ap_de, f1_de, i_de = separability(h["de_pos"], h["de_neg"])
        ap_g, f1_g, i_g = separability(h["gray_pos"], h["gray_neg"])
        sep.append({"category": cat, "AP_dE": ap_de, "bestF1_dE": f1_de, "thr_dE": DE_BINS[i_de],
                    "AP_gray": ap_g, "bestF1_gray": f1_g, "thr_gray": GRAY_BINS[i_g],
                    "pos_pixels": int(h["de_pos"].sum()), "neg_pixels": int(h["de_neg"].sum())})
    sep = pd.DataFrame(sep)
    sep.to_csv(args.out / "separability.csv", index=False)
    save_samples(args.root, df, args.out / "samples.png")

    buf = io.StringIO()
    with redirect_stdout(buf):
        pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 3)
        print("== Counts per split x category ==")
        print(pd.crosstab(df.category, df.split)[list(SPLITS)])
        print("\n== Source / product per category (all splits) ==")
        print(pd.crosstab(df.category, df["product"]))
        print("\n== Sheets ==")
        sheets = {s: set(df[df.split == s].sheet) for s in SPLITS}
        print("sheets per split:", {s: len(v) for s, v in sheets.items()}, "| total:", df.sheet.nunique())
        print("sheets shared by all splits:", len(sheets["train"] & sheets["val"] & sheets["test"]))
        print("categories per sheet:", df.groupby("sheet").category.nunique().value_counts().sort_index().to_dict())

        print("\n== Mask ==")
        print("channels equal in all masks:", bool(df.mask_channels_equal.all()))
        print("empty masks (>0 / >127 / ==255):", int((df.frac_any == 0).sum()), int((df.frac_half == 0).sum()),
              int((df.frac_full == 0).sum()))
        print(df[df.frac_half == 0][["split", "name", "frac_any", "frac_full"]].to_string(index=False))
        g = df.groupby("category")
        print(g.agg(frac_half_median=("frac_half", "median"), frac_half_p90=("frac_half", lambda x: x.quantile(.9)),
                    any_over_half=("frac_any", "sum"), half=("frac_half", "sum"), soft_ratio=("soft_ratio", "median"),
                    soft_near_core=("soft_near_core", "median"), n_comp=("n_components", "median"),
                    multi_comp=("n_components", lambda x: (x > 1).mean()), border_ratio=("border_ratio", "median"),
                    elongation=("elongation", "median"), centroid_dist=("centroid_dist", "median"))
              .assign(any_over_half=lambda t: t.any_over_half / t.half).drop(columns="half"))

        print("\n== A/B contrast (dE76 in Lab; gray = |mean RGB diff|) ==")
        print(g.agg(de_in=("de_in_mean", "median"), de_bg=("de_bg_mean", "median"), de_bg_p99=("de_bg_p99", "median"),
                    cnr=("cnr_de", "median"), cnr_lt1=("cnr_de", lambda x: (x < 1).mean()),
                    gray_in=("gray_in_mean", "median"), signed_gray_in=("signed_gray_in", "median")))

        print("\n== Separability of raw differencing (pooled pixels, single global threshold per category) ==")
        print(sep.to_string(index=False))

        print("\n== Alignment (phase correlation shift A->B, px) ==")
        print(g.shift_px.describe(percentiles=[.5, .9, .99]))
        textured = df[(df.a_std_gray > 20) & (df.frac_any < 0.05)]
        print("textured masters only (std>20, defect<5%; blank patches make phase correlation meaningless):")
        print(textured.groupby("category").shift_px.describe(percentiles=[.5, .9])[["count", "50%", "90%"]])
        print("blank masters (std<2):", df[df.a_std_gray < 2].category.value_counts().to_dict())

        print("\n== Master content ==")
        print(g.agg(a_mean_gray=("a_mean_gray", "median"), a_std_gray=("a_std_gray", "median"),
                    a_white_frac=("a_white_frac", "median")))

        print("\n== Split balance (medians per split) ==")
        print(df.groupby("split")[["frac_half", "cnr_de", "shift_px", "a_std_gray"]].median().loc[list(SPLITS)])

        print("\n== Duplicates (identical pixels) ==")
        for kind in ("A", "B", "triplet"):
            groups = [v for (k, _), v in hashes.items() if k == kind and len(v) > 1]
            cross = [v for v in groups if len({s for s, _ in v}) > 1]
            print(f"{kind}: duplicate groups={len(groups)}, images in them={sum(map(len, groups))}, "
                  f"groups spanning splits={len(cross)}")
            big = max(groups, key=len, default=None)
            if big:
                r = df[df.name == big[0][1]].iloc[0]
                print(f"   largest group: {len(big)} images, e.g. {big[0][1]} "
                      f"(mean gray {r.a_mean_gray:.1f}, std {r.a_std_gray:.1f})")
        print("\n== Leakage: val/test triplets (A, B, OUT all identical) also present in train ==")
        train_keys = {k for (kind, k), v in hashes.items() if kind == "triplet" and any(s == "train" for s, _ in v)}
        trip = {(s, n): k for (kind, k), v in hashes.items() if kind == "triplet" for s, n in v}
        for split in ("val", "test"):
            sub = df[df.split == split]
            leak = sub[[trip[(split, n)] in train_keys for n in sub.name]]
            share = {c: f"{v}/{(sub.category == c).sum()}" for c, v in leak.category.value_counts().items()}
            print(f"{split}: {len(leak)} leaked triplets {share}")
    text = buf.getvalue()
    print(text)
    (args.out / "report.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
