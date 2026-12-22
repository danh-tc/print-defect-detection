"""Category-wise segmentation metrics built on per-image score histograms.

For every image we store, per score bin, how many ground-truth-positive and
-negative pixels fall in that bin. Any threshold on the bin edges then gives
exact per-image TP/FP/FN, so thresholds can be selected on val and applied to
test without re-running a model.

Per-category metrics pool pixels over the images of that category (micro within
category). The headline score is macro-F1: the unweighted mean over categories,
because colorshift holds ~87% of all defect pixels and would dominate a pooled F1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .io import CATEGORIES


def score_histograms(scores, gt, edges):
    """scores, gt: BxHxW. Returns Bx2xK counts (0: negatives, 1: positives), K = len(edges).

    Bin k holds scores in [edges[k], edges[k+1]); scores below edges[0] go to bin 0 and
    scores >= edges[-1] to bin K-1. Predicting "score >= edges[k]" selects bins k..K-1.
    """
    import torch

    k = len(edges)
    bins = (torch.bucketize(scores.contiguous(), edges.to(scores.device), right=True) - 1).clamp_(0, k - 1)
    flat = bins.flatten(1) + gt.flatten(1).long() * k  # B x HW, values in [0, 2K)
    out = torch.zeros(scores.shape[0], 2 * k, dtype=torch.int64, device=scores.device)
    out.scatter_add_(1, flat, torch.ones_like(flat))
    return out.view(-1, 2, k)


def score_histogram_np(score: np.ndarray, gt: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Numpy version of score_histograms for one HxW image. Returns 2xK."""
    k = len(edges)
    bins = np.clip(np.searchsorted(edges, score.ravel(), side="right") - 1, 0, k - 1)
    return np.bincount(bins + gt.ravel().astype(np.int64) * k, minlength=2 * k).reshape(2, k)


def counts_at(hists: np.ndarray, k: int) -> np.ndarray:
    """hists: Nx2xK. Returns Nx3 (tp, fp, fn) for the prediction score >= edges[k]."""
    tp = hists[:, 1, k:].sum(1)
    fp = hists[:, 0, k:].sum(1)
    fn = hists[:, 1, :k].sum(1)
    return np.stack([tp, fp, fn], axis=1)


def _f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan)


def summarize(counts: np.ndarray, categories: list[str]) -> dict:
    """counts: Nx3 per-image (tp, fp, fn). Returns per-category and aggregate metrics."""
    cats = np.asarray(categories)
    rows = {}
    for c in CATEGORIES:
        tp, fp, fn = counts[cats == c].sum(0).astype(np.float64)
        rows[c] = {
            "n": int((cats == c).sum()),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "f1": float(_f1(tp, fp, fn)),
            "iou": tp / (tp + fp + fn) if tp + fp + fn else float("nan"),
        }
    tp, fp, fn = counts.sum(0).astype(np.float64)
    return {
        "macro_f1": float(np.nanmean([rows[c]["f1"] for c in CATEGORIES])),
        "macro_iou": float(np.nanmean([rows[c]["iou"] for c in CATEGORIES])),
        "micro_f1": float(_f1(tp, fp, fn)),
        "categories": rows,
    }


def macro_f1_curve(hists: np.ndarray, categories: list[str]) -> np.ndarray:
    """Macro-F1 for every threshold index (vectorised)."""
    cats = np.asarray(categories)
    per_cat = []
    for c in CATEGORIES:
        h = hists[cats == c].sum(0)  # 2xK
        pos_ge = np.cumsum(h[1, ::-1])[::-1]
        neg_ge = np.cumsum(h[0, ::-1])[::-1]
        tp, fp, fn = pos_ge, neg_ge, h[1].sum() - pos_ge
        per_cat.append(_f1(tp, fp, fn))
    return np.nanmean(np.stack(per_cat), axis=0)


def bootstrap_ci(counts: np.ndarray, categories: list[str], n_boot: int = 2000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    """Percentile CIs for per-category F1 and macro-F1, resampling images within each category."""
    rng = np.random.default_rng(seed)
    cats = np.asarray(categories)
    boot = {}
    for c in CATEGORIES:
        cc = counts[cats == c].astype(np.float64)
        idx = rng.integers(0, len(cc), size=(n_boot, len(cc)))
        s = cc[idx].sum(1)  # n_boot x 3
        boot[c] = _f1(s[:, 0], s[:, 1], s[:, 2])
    boot["macro_f1"] = np.nanmean(np.stack([boot[c] for c in CATEGORIES]), axis=0)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: (float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))) for k, v in boot.items()}


def results_table(results: dict) -> pd.DataFrame:
    """Flatten {method: summary} into a method x metric table of F1 values."""
    rows = []
    for method, s in results.items():
        row = {"method": method, "macro_f1": s["macro_f1"], "micro_f1": s["micro_f1"]}
        row.update({c: s["categories"][c]["f1"] for c in CATEGORIES})
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")
