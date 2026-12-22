"""Train one change detection model under the unified recipe, then evaluate it.

Unified recipe (same for every model):
  joint training on all six categories, binary target = mask > 127
  augmentation: random 90-degree rotation + horizontal flip, applied identically to A, B, mask
  loss: BCE-with-logits + soft Dice on the main output (+ the model's own auxiliary heads, if any)
  AdamW, cosine schedule with 1 warm-up epoch, bf16 autocast
  checkpoint selection: best val macro-F1 at threshold 0.5

Evaluation: val, test and test_dedup at threshold 0.5 and at the val-optimal threshold,
with per-category F1/IoU/precision/recall and bootstrap 95% CIs.

Usage: python scripts/train.py --model tinycd [--epochs 50] [--seed 0]
Writes to runs/<model>_s<seed>/: best.pt, log.csv, hists.npz, results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pdcd.data import DEFAULT_ROOT, PairDataset, category_of, normalize, read_split  # noqa: E402
from pdcd.metrics import (bootstrap_ci, counts_at, macro_f1_curve, results_table,  # noqa: E402
                          score_histograms, summarize)
from pdcd.models import build_model, count_params  # noqa: E402

EDGES = torch.linspace(0, 1, 101)  # probability bins; index 50 <=> threshold 0.5
K_HALF = 50
EVAL_LISTS = ("val", "test", "test_dedup")


def bce_dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return bce + dice


@torch.inference_mode()
def predict_hists(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for a, b, m, _ in loader:
        a, b = normalize(a.to(device, non_blocking=True)), normalize(b.to(device, non_blocking=True))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(a, b)
        probs = torch.sigmoid(logits.float())[:, 0]
        out.append(score_histograms(probs, m.to(device)[:, 0] > 0.5, EDGES).cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out = args.out or Path("runs") / f"{args.model}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")

    lists = {name: read_split(name) for name in ("train",) + EVAL_LISTS}
    loader_kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(PairDataset(lists["train"], args.root, augment=True), batch_size=args.batch_size,
                              shuffle=True, drop_last=True, **loader_kw)
    # Small eval batches: on an 8 GB card, batch 64 overflowed VRAM into shared memory (Windows) and stalled.
    eval_loaders = {k: DataLoader(PairDataset(lists[k], args.root), batch_size=16, **loader_kw)
                    for k in ("val", "test")}
    cats = {k: [category_of(n) for _, n in lists[k]] for k in EVAL_LISTS}
    test_index = {it: i for i, it in enumerate(lists["test"])}
    dedup_rows = [test_index[it] for it in lists["test_dedup"]]

    model = build_model(args.model).to(device)
    print(f"{args.model}: {count_params(model) / 1e6:.3f}M inference parameters, {len(train_loader)} steps/epoch, {args.epochs} epochs", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    warm = len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))
    aux_w = getattr(model, "aux_weight", 0.0)

    best, log_rows, t_start = -1.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for a, b, m, _ in train_loader:
            a, b = normalize(a.to(device, non_blocking=True)), normalize(b.to(device, non_blocking=True))
            m = m.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(a, b)
            main_out, aux = output if isinstance(output, tuple) else (output, [])
            loss = bce_dice(main_out, m) + sum(aux_w * bce_dice(x, m) for x in aux)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        val_h = predict_hists(model, eval_loaders["val"], device)
        val_f1 = summarize(counts_at(val_h, K_HALF), cats["val"])["macro_f1"]
        row = {"epoch": epoch, "loss": total / len(train_loader), "val_macro_f1": val_f1,
               "lr": sched.get_last_lr()[0], "seconds": time.time() - t0}
        log_rows.append(row)
        if val_f1 > best:
            best = val_f1
            torch.save(model.state_dict(), out / "best.pt")
        elapsed = time.time() - t_start
        eta = elapsed / epoch * (args.epochs - epoch)
        print(f"epoch {epoch:3d}/{args.epochs}  loss {row['loss']:.4f}  val macro-F1 {val_f1:.4f}  "
              f"best {best:.4f}  {row['seconds']:.0f}s  elapsed {elapsed / 60:.1f}m  ETA {eta / 60:.1f}m",
              flush=True)
        with open(out / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(log_rows)

    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    h = {"val": predict_hists(model, eval_loaders["val"], device),
         "test": predict_hists(model, eval_loaders["test"], device)}
    h["test_dedup"] = h["test"][dedup_rows]
    np.savez_compressed(out / "hists.npz", edges=EDGES.numpy(), val=h["val"], test=h["test"])

    k_val = int(np.nanargmax(macro_f1_curve(h["val"], cats["val"])))
    results = {"model": args.model, "params": count_params(model), "args": {k: str(v) for k, v in vars(args).items()},
               "best_epoch": int(np.argmax([r["val_macro_f1"] for r in log_rows]) + 1)}
    for tag, k in (("thr0.5", K_HALF), ("thr_val", k_val)):
        results[tag] = {"threshold": float(EDGES[k])}
        for split in EVAL_LISTS:
            c = counts_at(h[split], k)
            results[tag][split] = summarize(c, cats[split])
            results[tag][split]["ci95"] = bootstrap_ci(c, cats[split])
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    for tag in ("thr0.5", "thr_val"):
        print(f"\n== {args.model} {tag} (threshold {results[tag]['threshold']:.2f}) F1 ==")
        print(results_table({s: results[tag][s] for s in EVAL_LISTS}).round(3).to_string())


if __name__ == "__main__":
    main()
