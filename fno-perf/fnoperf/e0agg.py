"""Aggregate GPU work from a PyTorch-profiler Chrome trace (E0, Tu et al. Fig. 9 style).

Only events whose category is kernel / gpu_memcpy / gpu_memset are counted.
`gpu_user_annotation` events (e.g. "Optimizer.step#AdamW.step") are GPU-timeline
spans that *overlap* the real kernels; counting them double-counts time. The first
version of run_e0.py did that (fixed 2026-12-07, see CHECKPOINTS.md Checkpoint 4).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

GPU_CATS = ("kernel", "gpu_memcpy", "gpu_memset")

# (regex on the mangled/raw name, short label). First match wins; order = specific -> generic.
_SHORT = [
    (r"vector_2d_fft", "cuFFT vector_2d_fft"),
    (r"regular_fft|vector_fft|fft_|_fft", "cuFFT kernel"),
    (r"cgemm|c1688gemm|gemm.*complex", "complex GEMM"),
    (r"wmma|s161616|h1688gemm|f16.*gemm", "half GEMM (tensor core)"),
    (r"wgrad", "cuDNN conv weight-grad"),
    (r"dgrad", "cuDNN conv data-grad"),
    (r"scudnn|cudnn|implicit_gemm|sgemm|gemm", "conv / real GEMM"),
    (r"multi_tensor_apply|FusedOptimizer|adam", "optimizer (Adam)"),
    (r"addcmul", "addcmul (optimizer)"),
    (r"GeluBackward", "GELU backward"),
    (r"GeluCUDAKernel|gelu", "GELU"),
    (r"roll_cuda_kernel", "roll (fftshift)"),
    (r"conj_kernel", "conj (complex backward)"),
    (r"float16_copy_kernel", "cast to half"),
    (r"direct_copy_kernel.*complexIf", "copy complex<float>"),
    (r"direct_copy_kernel.*Half", "copy half"),
    (r"elementwise_kernelILi128.*direct_copy_kernel.*UlfE", "copy float (strided)"),
    (r"direct_copy_kernel", "copy (other dtype)"),
    (r"unrolled_elementwise_kernel.*direct_copy", "copy (cast, unrolled)"),
    (r"FillFunctor", "fill / zero"),
    (r"reduce_kernel", "reduction"),
    (r"CUDAFunctor_add.*complexIf", "add complex<float>"),
    (r"CUDAFunctor_add.*Half", "add half"),
    (r"elementwise_kernelILi128.*CUDAFunctor_add", "add float (strided)"),
    (r"CUDAFunctor_add", "add float"),
    (r"MulFunctor.*complexIf", "mul complex<float>"),
    (r"MulFunctor", "mul"),
    (r"DivFunctor", "div"),
    (r"Memcpy|memcpy", "memcpy"),
    (r"Memset|memset", "memset"),
]


def short_name(name: str) -> str:
    for pat, lab in _SHORT:
        if re.search(pat, name):
            return lab
    m = re.search(r"([A-Za-z_][A-Za-z0-9_]{3,})", name.lstrip("_Z0123456789"))
    return m.group(1)[:40] if m else name[:40]


def aggregate_trace(trace_path: str | Path, n_steps: int):
    """Return (rows ranked by total time, total GPU us, top-10 us, excluded annotation names)."""
    d = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    ev = d["traceEvents"] if isinstance(d, dict) else d
    tot, calls, cat_of = defaultdict(float), defaultdict(int), {}
    excluded = sorted({e["name"] for e in ev if e.get("cat") == "gpu_user_annotation"})
    for e in ev:
        if e.get("ph") != "X" or e.get("cat") not in GPU_CATS:
            continue
        tot[e["name"]] += float(e.get("dur", 0.0))
        calls[e["name"]] += 1
        cat_of[e["name"]] = e["cat"]
    ranked = sorted(tot.items(), key=lambda kv: -kv[1])
    all_us = sum(tot.values())
    top10_us = sum(v for _, v in ranked[:10])
    rows = [{"rank": i + 1, "short_name": short_name(n), "category": cat_of[n], "kernel": n,
             "total_us": v, "us_per_step": v / n_steps, "calls": calls[n],
             "calls_per_step": calls[n] / n_steps,
             "pct_of_all_kernels": 100 * v / all_us if all_us else None,
             "pct_of_top10": 100 * v / top10_us if i < 10 and top10_us else None}
            for i, (n, v) in enumerate(ranked)]
    return rows, all_us, top10_us, excluded
