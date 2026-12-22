"""Training-free baselines: per-pixel difference between master (A) and target (B).

Methods (score per pixel, then one threshold):
  rgb_diff           Euclidean distance between A and B in RGB (0-441.7)
  delta_e            CIE76 colour difference in CIELAB
  delta_e_adaptive   per-image robust z-score of delta_e: (dE - median) / (1.4826 * MAD + eps).
                     A fixed z threshold is an image-adaptive dE threshold.          param: eps (dE units)
  delta_e_smooth     delta_e after Gaussian smoothing of A and B (halftone / scan noise).  param: sigma (px)
  delta_e_edge       delta_e / (1 + alpha * G), G = 3x3 max-filtered Sobel magnitude of the
                     master's L channel; damps responses on edges caused by sub-pixel
                     misregistration.                                                param: alpha

Selection protocol: every (method, parameter, threshold) combination is scored on val by
macro-F1; the best combination per method is applied unchanged, once, to test.

Usage: python scripts/classical_baselines.py [--out outputs/classical]
Writes results.json and <method>_hists.npz (per-image score histograms for the chosen parameter).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.color import rgb2lab

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pdcd.io import DEFAULT_ROOT, category_of, load_triplet, read_split  # noqa: E402
from pdcd.metrics import bootstrap_ci, counts_at, macro_f1_curve, results_table, score_histogram_np, summarize  # noqa: E402

EVAL_LISTS = ("val", "test", "test_dedup")


def _de(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    return np.sqrt(((la - lb) ** 2).sum(axis=-1))


class Pair:
    """One A/B pair with lazily computed, cached intermediate results."""

    def __init__(self, a: np.ndarray, b: np.ndarray):
        self.a, self.b = a, b

    @cached_property
    def lab_a(self):
        return rgb2lab(self.a)

    @cached_property
    def lab_b(self):
        return rgb2lab(self.b)

    @cached_property
    def de(self):
        return _de(self.lab_a, self.lab_b)

    @cached_property
    def de_robust(self):
        med = np.median(self.de)
        return med, 1.4826 * np.median(np.abs(self.de - med))

    @cached_property
    def edge(self):
        L = self.lab_a[..., 0]
        g = np.hypot(ndimage.sobel(L, axis=0), ndimage.sobel(L, axis=1))
        return ndimage.maximum_filter(g, size=3)

    def smoothed_de(self, sigma: float):
        f = lambda x: ndimage.gaussian_filter(x.astype(np.float32) / 255.0, sigma=(sigma, sigma, 0))
        return _de(rgb2lab(f(self.a)), rgb2lab(f(self.b)))


def rgb_diff(p: Pair, _):
    return np.linalg.norm(p.a.astype(np.float32) - p.b.astype(np.float32), axis=2)


def delta_e(p: Pair, _):
    return p.de


def delta_e_adaptive(p: Pair, eps):
    med, mad = p.de_robust
    return (p.de - med) / (mad + eps)


def delta_e_smooth(p: Pair, sigma):
    return p.smoothed_de(sigma)


def delta_e_edge(p: Pair, alpha):
    return p.de / (1 + alpha * p.edge)


DE_EDGES = np.arange(0, 120, 0.5)
METHODS = {
    # name: (score function, parameter grid, threshold grid)
    "rgb_diff": (rgb_diff, [None], np.arange(0, 442, 1.0)),
    "delta_e": (delta_e, [None], DE_EDGES),
    "delta_e_adaptive": (delta_e_adaptive, [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0], np.arange(0, 60, 0.1)),
    "delta_e_smooth": (delta_e_smooth, [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], DE_EDGES),
    "delta_e_edge": (delta_e_edge, [0.005, 0.01, 0.02, 0.05, 0.1], DE_EDGES),
}


def score(method: str, param, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Score map for one pair (used by the speed benchmark)."""
    return METHODS[method][0](Pair(a, b), param)


def collect(items, root: Path, configs: list[tuple[str, object]]) -> dict:
    """Per-image score histograms for every (method, param) in configs, in one pass over the images."""
    out = {c: [] for c in configs}
    t0 = time.time()
    for i, item in enumerate(items, 1):
        a, b, m = load_triplet(root, item)
        p = Pair(a, b)
        for method, param in configs:
            fn, _, edges = METHODS[method]
            out[(method, param)].append(score_histogram_np(fn(p, param).astype(np.float32), m, edges))
        if i % 100 == 0:
            print(f"  {i}/{len(items)} images, {time.time() - t0:.0f}s", flush=True)
    return {c: np.stack(v) for c, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=Path("outputs/classical"))
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    lists = {name: read_split(name) for name in EVAL_LISTS}
    cats = {k: [category_of(n) for _, n in lists[k]] for k in EVAL_LISTS}
    test_index = {it: i for i, it in enumerate(lists["test"])}
    dedup_rows = [test_index[it] for it in lists["test_dedup"]]

    # 1) Select parameter and threshold on val.
    print("val: scoring all parameter settings")
    configs = [(m, p) for m in args.methods for p in METHODS[m][1]]
    val_h = collect(lists["val"], args.root, configs)
    chosen, search = {}, {}
    for method in args.methods:
        edges = METHODS[method][2]
        best = None
        for param in METHODS[method][1]:
            curve = macro_f1_curve(val_h[(method, param)], cats["val"])
            k = int(np.nanargmax(curve))
            search.setdefault(method, []).append({"param": param, "threshold": float(edges[k]),
                                                  "val_macro_f1": float(curve[k])})
            if best is None or curve[k] > best[2]:
                best = (param, k, curve[k])
        chosen[method] = best[:2]
        print(f"{method}: param {best[0]}, threshold {edges[best[1]]:.2f}, val macro-F1 {best[2]:.3f}")

    # 2) Apply the chosen setting once to test.
    print("test: scoring chosen settings")
    test_h = collect(lists["test"], args.root, [(m, chosen[m][0]) for m in args.methods])

    results = {}
    for method in args.methods:
        param, k = chosen[method]
        edges = METHODS[method][2]
        h = {"val": val_h[(method, param)], "test": test_h[(method, param)]}
        h["test_dedup"] = h["test"][dedup_rows]
        np.savez_compressed(args.out / f"{method}_hists.npz", edges=edges, val=h["val"], test=h["test"])
        results[method] = {"param": param, "threshold": float(edges[k]), "search": search[method]}
        for split in EVAL_LISTS:
            c = counts_at(h[split], k)
            results[method][split] = summarize(c, cats[split])
            results[method][split]["ci95"] = bootstrap_ci(c, cats[split])

    # Merge with earlier results so running a subset of methods keeps the others.
    path = args.out / "results.json"
    merged = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    merged.update(results)
    results = {m: merged[m] for m in METHODS if m in merged}
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for split in EVAL_LISTS:
        print(f"\n== {split} (F1) ==")
        print(results_table({m: r[split] for m, r in results.items()}).round(3).to_string())


if __name__ == "__main__":
    main()
