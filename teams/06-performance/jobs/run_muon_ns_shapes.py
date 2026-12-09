"""Achieved TFLOP/s of the Muon Newton-Schulz iteration for every actual (m, n) matrix of a model.

Matched-benchmark follow-up (no named owner): Newton-Schulz had a per-shape FLOP count (Optimizers.flops,
5 * (4 m^2 n + 2 m^3), m <= n) but no measured throughput per shape. This job

  * builds the configured model and optimizer, and collects every 2D shape Muon owns (with how many
    matrices of that shape one step updates),
  * times zeropower_via_newtonschulz5 (loop: one chain per matrix) and zeropower_via_newtonschulz5_batched
    (one chain per same-shape group, the production default) on each shape,
  * reports achieved TFLOP/s = FLOPs / wall time for both, plus the model's own NS FLOPs per step
    (sum over shapes of count x per-matrix FLOPs), so a slow shape is visible against its share.

The output is evidence, not a gate: CPU numbers (the --smoke-cpu path and this machine) measure the
torch CPU kernels, not a training GPU; run the same job on the GPU you report for.

Usage from teams/06-performance/:
  # CPU smoke (tiny model, exit 0 required before any PR):
  python -B jobs/run_muon_ns_shapes.py --smoke-cpu

  # The configured model on this machine's best device (CUDA when visible, else CPU):
  python -B jobs/run_muon_ns_shapes.py --config configs/base.yaml --out out

  # Any config/overrides, e.g. the dryrun2 shape:
  python -B jobs/run_muon_ns_shapes.py --config configs/base.yaml --out out \
      model.n_layer=8 model.n_embd=512 model.block_size=2048 optim.name=muon
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import torch

PERF_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PERF_DIR))

from models.config import load_config, model_config  # noqa: E402
from models.gpt import GPT  # noqa: E402
from models.optim import (Muon, MuonAdamW, Optimizers, build_optimizer,  # noqa: E402
                           zeropower_via_newtonschulz5, zeropower_via_newtonschulz5_batched)

SMOKE_OVERRIDES = ["model.vocab_size=512", "model.block_size=32", "model.n_layer=2", "model.n_head=4",
                   "model.n_embd=32", "model.embedding=table", "model.ffn=mlp", "optim.name=muon"]


def muon_shapes(opt: Optimizers) -> dict:
    """{(m, n) sorted}: how many matrices of that shape one optimizer step orthogonalises. Muon owns every
    trainable 2D parameter (Muon groups, or the muon kind of the combined MuonAdamW)."""
    counts: Counter = Counter()
    for _, o in opt.named:
        for group in o.param_groups:
            is_muon = isinstance(o, Muon) or (isinstance(o, MuonAdamW) and group.get("kind") == "muon")
            if not is_muon:
                continue
            steps = group.get("ns_steps", 5)
            for p in group["params"]:
                if p.ndim != 2:
                    continue
                m, n = sorted(p.shape)
                counts[(m, n, steps)] += 1
    return {k: v for k, v in sorted(counts.items())}


def ns_flops(m: int, n: int, steps: int = 5) -> int:
    """The same count as Optimizers.flops: steps * (4 m^2 n + 2 m^3) per matrix, m <= n."""
    return steps * (4 * m * m * n + 2 * m ** 3)


def _time(fn, reps: int, warmup: int, device) -> float:
    """Median wall seconds of one fn() call, after `warmup` untimed calls; syncs on CUDA outside the timing."""
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    d = torch.device(name)
    if d.type == "cuda":
        torch.cuda.set_device(d)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=str(PERF_DIR / "configs" / "base.yaml"))
    ap.add_argument("--out", default="out", help="output directory (created; default out/)")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
    ap.add_argument("--reps", type=int, default=10, help="timed calls per shape and impl (median)")
    ap.add_argument("--warmup", type=int, default=3, help="untimed calls per shape and impl")
    ap.add_argument("--smoke-cpu", action="store_true", help="tiny model on CPU, 1 rep: exit 0 before any PR")
    ap.add_argument("overrides", nargs="*", help="key=value, as for perfkit.bench")
    args, extra = ap.parse_known_args(argv)
    overrides = list(args.overrides) + list(extra)
    reps, warmup = (1, 1) if args.smoke_cpu else (args.reps, args.warmup)
    if args.smoke_cpu:
        overrides = SMOKE_OVERRIDES + [o for o in overrides if not o.startswith("optim.")]

    device = _device("cpu" if args.smoke_cpu else args.device)
    cfg = load_config(args.config, overrides)
    mcfg = model_config(cfg)
    if mcfg.embedding == "ke1":                # a stand-in byte table: only the shapes matter here
        from models.ke1 import token_bytes_random
        core = GPT(mcfg, token_bytes_random(mcfg.vocab_size))
    else:
        core = GPT(mcfg, None)
    core.to(device)
    opt = build_optimizer(core, cfg["optim"])
    shapes = muon_shapes(opt)
    if not shapes:
        print("[ns_shapes] no Muon matrices in this config (optim.name=adamw?)", file=sys.stderr)
        return 1

    out_dir = PERF_DIR / Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, total_step_flops = [], 0
    for (m, n, steps), count in shapes.items():
        stack = torch.randn(count, m, n, device=device)       # count matrices of this shape, as one step has
        flops_per_matrix = ns_flops(m, n, steps)
        total_step_flops += count * flops_per_matrix
        loop_fn = (lambda: zeropower_via_newtonschulz5(stack[0], steps)) if count == 1 else \
                  (lambda: [zeropower_via_newtonschulz5(g, steps) for g in stack])   # the real Python-loop cost
        loop_s = _time(loop_fn, reps, warmup, device)
        batched_s = _time(lambda: zeropower_via_newtonschulz5_batched(stack, steps), reps, warmup, device)
        rows.append({
            "shape_m_n": [m, n], "count": count, "ns_steps": steps,
            "flops_per_matrix": flops_per_matrix, "flops_per_step": count * flops_per_matrix,
            "loop_s": loop_s, "loop_tflops": count * flops_per_matrix / loop_s / 1e12,
            "batched_s": batched_s, "batched_tflops": count * flops_per_matrix / batched_s / 1e12,
        })
        print(f"[ns_shapes] {m:>6} x {n:<6} x{count:<3} steps={steps}  "
              f"loop {rows[-1]['loop_tflops']:8.3g} TFLOP/s   batched {rows[-1]['batched_tflops']:8.3g} TFLOP/s",
              flush=True)

    name = (torch.cuda.get_device_name(device) if device.type == "cuda"
            else "Apple MPS" if device.type == "mps" else platform.processor() or "cpu")
    config_file = Path(args.config).resolve()
    try:
        config_file = config_file.relative_to(PERF_DIR)
    except ValueError:
        pass
    result = {
        "job": "muon_ns_shapes",
        "what": "achieved TFLOP/s of zeropower_via_newtonschulz5 per actual (m, n) of the configured model",
        "config_file": str(config_file),
        "overrides": overrides,
        "device": name, "device_type": device.type, "torch": torch.__version__,
        "python": platform.python_version(), "time": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "method": "median of --reps wall-clock calls after --warmup (CUDA synced outside the timed call); "
                  "TFLOP/s = steps * (4 m^2 n + 2 m^3) * count / time, the Optimizers.flops count",
        "ns_flops_per_step": total_step_flops,
        "shapes": rows,
        "note": "evidence, not a gate: CPU rows measure torch CPU kernels. The model's own NS FLOPs per step "
                "(ns_flops_per_step) is what perfkit adds to hw_flops_per_token.",
    }
    out_path = out_dir / ("muon_ns_shapes_smoke.json" if args.smoke_cpu else "muon_ns_shapes.json")
    out_path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"\n[ns_shapes] NS FLOPs per step over all shapes: {total_step_flops / 1e9:.2f} GFLOP")
    print(f"[ns_shapes] wrote {out_path}")
    hdr = f"{'m x n':>16} {'count':>6} {'GFLOP/call':>11} {'loop TF/s':>10} {'batched TF/s':>13}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        m, n = r["shape_m_n"]
        print(f"{f'{m} x {n}':>16} {r['count']:>6} {r['flops_per_step'] / 1e9:>11.2f} "
              f"{r['loop_tflops']:>10.3g} {r['batched_tflops']:>13.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
