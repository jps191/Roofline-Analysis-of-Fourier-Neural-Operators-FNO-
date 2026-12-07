"""CUDA-event timing of the whole spectral-layer stack (proposal Sec. 5).

Protocol: `repeats` times { `warmup` untimed iterations; `iters` timed
iterations, each bracketed by its own pair of CUDA events }. Events are recorded
on the stream with no host sync inside the loop, so they measure GPU time from
the first to the last kernel of an iteration (including any gaps where the GPU
waits for the CPU to launch, which on WDDM is real cost for small layers).
One synchronize after each repeat.

Per-component GPU time does NOT come from here; it comes from the Nsight Systems
trace mapped by NVTX (collect.py), in a separate run.
"""
from __future__ import annotations

import statistics

import torch


def make_step(model, x, pass_type: str):
    """One inference forward (no_grad) or one training step (fwd+bwd+Adam)."""
    if pass_type == "inference":
        model.eval()

        def step():
            with torch.no_grad():
                return model(x)
        return step, None
    if pass_type != "training":
        raise ValueError(pass_type)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    def step(phase_ctx=None):
        from .instrument import nvtx_range
        on = phase_ctx is not None
        opt.zero_grad(set_to_none=True)
        with nvtx_range("phase:forward", on):
            y = model(x)
            loss = y.float().square().mean()
        with nvtx_range("phase:backward", on):
            loss.backward()
        with nvtx_range("phase:optimizer", on):
            opt.step()
        return y
    return step, opt


def quantiles(xs: list[float]) -> dict:
    xs = sorted(xs)
    q = statistics.quantiles(xs, n=4, method="inclusive") if len(xs) > 1 else [xs[0]] * 3
    return {"median": q[1], "q1": q[0], "q3": q[2], "iqr": q[2] - q[0],
            "min": xs[0], "max": xs[-1], "n": len(xs)}


def time_step(step, warmup: int = 10, iters: int = 50, repeats: int = 5) -> dict:
    """Return per-iteration times (ms) for all repeats plus summary stats."""
    per_repeat: list[list[float]] = []
    for _ in range(repeats):
        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(iters)]
        for s, e in ev:
            s.record()
            step()
            e.record()
        torch.cuda.synchronize()
        per_repeat.append([s.elapsed_time(e) for s, e in ev])
    allv = [t for r in per_repeat for t in r]
    out = {"all": quantiles(allv),
           "repeat_medians": [statistics.median(r) for r in per_repeat]}
    rm = out["repeat_medians"]
    out["drift_pct"] = 100.0 * (rm[-1] - rm[0]) / rm[0] if rm[0] else 0.0
    return out
