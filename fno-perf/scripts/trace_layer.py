"""Warm up, then run captured iteration(s) of the spectral-layer stack under a profiler.

Captured iterations sit between cudaProfilerStart/Stop (nsys
--capture-range=cudaProfilerApi; ncu --profile-from-start off), each inside an
NVTX range "iter:<i>". For training, "phase:forward/backward/optimizer" ranges
are also pushed (only when --nvtx is not 'none').

  python scripts/trace_layer.py --N 128 --k 16 --C 64 --B 4 --precision fp32 --nvtx ops
  python scripts/trace_layer.py --cfg-json '{"N":128,...}' --pass training --iters 50
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from fnoperf.instrument import instrumented  # noqa: E402
from fnoperf.model import LayerConfig, LayerStack, build_layer  # noqa: E402
from fnoperf.timing import make_step  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg-json", help="full LayerConfig as JSON (overrides the shape flags)")
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--C", type=int, default=64)
    ap.add_argument("--B", type=int, default=4)
    ap.add_argument("--precision", default="fp32", choices=["fp32", "tf32", "mixed"])
    ap.add_argument("--n-layers", type=int, default=1)
    ap.add_argument("--no-channel-mlp", action="store_true")
    ap.add_argument("--factorization", default=None)
    ap.add_argument("--rank", type=float, default=1.0)
    ap.add_argument("--pass", dest="pass_type", default="inference", choices=["inference", "training"])
    ap.add_argument("--nvtx", default="ops", choices=["none", "modules", "ops"])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=1, help="captured iterations")
    a = ap.parse_args()

    if a.cfg_json:
        cfg = LayerConfig(**json.loads(a.cfg_json))
    else:
        cfg = LayerConfig(N=a.N, k=a.k, C=a.C, B=a.B, precision=a.precision, n_layers=a.n_layers,
                          use_channel_mlp=not a.no_channel_mlp, factorization=a.factorization,
                          rank=a.rank)
    blocks, x = build_layer(cfg)
    model = LayerStack(blocks)
    step, _ = make_step(model, x, a.pass_type)
    phases = a.pass_type == "training" and a.nvtx != "none"

    for _ in range(a.warmup):
        step()
    torch.cuda.synchronize()

    torch.cuda.profiler.start()
    with instrumented(model, a.nvtx):
        for i in range(a.iters):
            if a.nvtx != "none":
                torch.cuda.nvtx.range_push(f"iter:{i}")
            step(True) if phases else step()
            if a.nvtx != "none":
                torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    print("[trace_layer] done", cfg.as_row(), f"pass={a.pass_type} nvtx={a.nvtx}")


if __name__ == "__main__":
    main()
