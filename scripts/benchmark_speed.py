"""Measure model complexity and inference speed on CPU and GPU (256x256 inputs).

Reports, per method:
  params        inference parameters (training-only heads excluded)
  gflops        forward FLOPs at batch 1 (torch.utils.flop_counter; 1 multiply-add = 2 FLOPs)
  cpu_p50/p95   CPU latency in ms, batch 1, PyTorch eager, fixed thread count
  gpu_p50/p95   GPU latency in ms, batch 1, fp32
  gpu_tput      GPU throughput in images/s at --gpu-batch, fp32
  gpu_mem_mb    peak GPU memory at batch 1
Classical baselines (numpy/scikit-image) report CPU latency only.

Weights do not affect speed, so randomly initialised models are timed.

Usage: python scripts/benchmark_speed.py [--threads 4] [--runs 200]
Writes outputs/speed/speed.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pdcd.io import DEFAULT_ROOT, load_triplet, read_split  # noqa: E402
from pdcd.models import MODELS, build_model, count_params  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classical_baselines import METHODS as CLASSICAL, score as classical_score  # noqa: E402


def percentiles(times_s: list[float]) -> tuple[float, float]:
    t = np.asarray(times_s) * 1000
    return float(np.percentile(t, 50)), float(np.percentile(t, 95))


def time_cpu(fn, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def time_gpu(fn, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1000)
    return times


def cpu_name() -> str:
    try:
        import subprocess
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True)
            return out.stdout.strip() or platform.processor()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=sorted(MODELS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--gpu-batch", type=int, default=64)
    parser.add_argument("--out", type=Path, default=Path("outputs/speed"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    env = {"cpu": cpu_name(), "threads": args.threads, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    print(env)
    results = {"env": env, "methods": {}}

    a, b, _ = load_triplet(DEFAULT_ROOT, read_split("test")[0])
    for name, (_, params, _) in CLASSICAL.items():
        # Cost does not depend on the parameter value; time the first one.
        p50, p95 = percentiles(time_cpu(lambda: classical_score(name, params[0], a, b), args.warmup, args.runs))
        results["methods"][name] = {"params": 0, "cpu_p50": p50, "cpu_p95": p95}
        print(f"{name:12s} cpu p50 {p50:7.2f} ms  p95 {p95:7.2f} ms")

    for name in args.models:
        model = build_model(name).eval()
        x = torch.randn(1, 3, 256, 256)
        r = {"params": count_params(model)}
        with torch.inference_mode():
            with FlopCounterMode(display=False) as fc:
                model(x, x)
            r["gflops"] = fc.get_total_flops() / 1e9
            r["cpu_p50"], r["cpu_p95"] = percentiles(time_cpu(lambda: model(x, x), args.warmup, args.runs))
            if torch.cuda.is_available():
                model = model.cuda()
                xg = x.cuda()
                torch.cuda.reset_peak_memory_stats()
                r["gpu_p50"], r["gpu_p95"] = percentiles(time_gpu(lambda: model(xg, xg), args.warmup, args.runs))
                r["gpu_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
                xb = torch.randn(args.gpu_batch, 3, 256, 256, device="cuda")
                t = time_gpu(lambda: model(xb, xb), 5, 30)
                r["gpu_tput"] = args.gpu_batch / float(np.median(t))
        results["methods"][name] = r
        print(f"{name:12s} params {r['params'] / 1e6:6.3f}M  {r['gflops']:6.2f} GFLOPs  "
              f"cpu p50 {r['cpu_p50']:7.2f} ms  p95 {r['cpu_p95']:7.2f} ms  "
              f"gpu p50 {r.get('gpu_p50', float('nan')):6.2f} ms  tput {r.get('gpu_tput', float('nan')):7.0f} img/s  "
              f"mem {r.get('gpu_mem_mb', float('nan')):.0f} MB")
        del model
        torch.cuda.empty_cache()

    (args.out / "speed.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
