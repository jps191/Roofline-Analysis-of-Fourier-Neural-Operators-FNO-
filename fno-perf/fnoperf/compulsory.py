"""Compulsory work F_j, traffic Q_j, intensity I_j, predicted N* (proposal Sec. 4).

Eq. 2  FFT + iFFT (both directions, B*C channels, FP32):
       F_FFT = 10 B C N^2 log2 N,  Q_FFT = 16 B C N^2,  I_FFT = 0.625 log2 N
Eq. 3  Contraction (M kept modes, (B x C)(C x C) complex product per mode):
       F_c = 8 B C^2 M,  Q_c = 8 M C (C + 2B),  I_c = B C / (C + 2B)
Eq. 6/7  N*^2 = M (C + 2B) / (2B) = k(k+1)(C + 2B)/B

Mixed precision has two variants (Checkpoint 1 decision 4):
  "proposal"  Sec. 4.6 as written: Q_c halves -> 4 M C (C + 2B); Q_FFT unchanged;
              so N*_mixed = N*_FP32 / sqrt(2).
  "observed"  what neuraloperator 2.0.0 actually does (Phase 1 trace):
              weights stay complex64 (8 B/elem) and are cast every call, so
              compulsory weight read is 8 C^2 M; x and output are complex-half
              (4 B/elem) -> Q_c = 8 M C^2 + 8 B C M = 8 M C (C + B).
              Forward FFT FP32 (8 B C N^2) but inverse FFT runs in half
              (4 B C N^2)                -> Q_FFT = 12 B C N^2.
              N*^2 = 2 M (C + B) / (3 B).
All byte counts are per layer, forward pass, decimal units.
"""
from __future__ import annotations

import math

VARIANTS = ("fp32", "mixed_proposal", "mixed_observed")


def M_modes(k: int) -> int:
    return 2 * k * (k + 1)


def weight_bytes(C: int, k: int, bytes_per_complex: int = 8) -> int:
    """Per-layer spectral weight size 8 C^2 M (Table 3)."""
    return bytes_per_complex * C * C * M_modes(k)


def _variant(precision: str, mixed_model: str) -> str:
    if precision in ("fp32", "tf32"):
        return "fp32"  # TF32 changes P, not bytes (Sec. 4.6)
    if precision == "mixed":
        return f"mixed_{mixed_model}"
    raise ValueError(precision)


def fft_terms(N: int, C: int, B: int, variant: str = "fp32") -> dict:
    """Forward and inverse FFT separately; their sum is Eq. 2."""
    lg = math.log2(N)
    f_half = 5 * B * C * N * N * lg
    q_fwd = 8 * B * C * N * N
    q_inv = 4 * B * C * N * N if variant == "mixed_observed" else 8 * B * C * N * N
    return {"fft": {"F": f_half, "Q": q_fwd}, "ifft": {"F": f_half, "Q": q_inv}}


def contraction_terms(k: int, C: int, B: int, variant: str = "fp32") -> dict:
    M = M_modes(k)
    F = 8 * B * C * C * M
    if variant == "fp32":
        Q = 8 * M * C * (C + 2 * B)
    elif variant == "mixed_proposal":
        Q = 4 * M * C * (C + 2 * B)
    elif variant == "mixed_observed":
        Q = 8 * M * C * (C + B)
    else:
        raise ValueError(variant)
    return {"F": F, "Q": Q}


def compulsory(N: int, k: int, C: int, B: int, precision: str = "fp32",
               mixed_model: str = "proposal", n_layers: int = 1) -> dict:
    """Per component: F (FLOP), Q (bytes), I = F/Q. Scaled by n_layers."""
    v = _variant(precision, mixed_model)
    out = fft_terms(N, C, B, v)
    out["contraction"] = contraction_terms(k, C, B, v)
    out["fft_total"] = {"F": out["fft"]["F"] + out["ifft"]["F"], "Q": out["fft"]["Q"] + out["ifft"]["Q"]}
    for d in out.values():
        d["F"] *= n_layers
        d["Q"] *= n_layers
        d["I"] = d["F"] / d["Q"]
    return out


def n_star(k: int, C: int, B: int, precision: str = "fp32", mixed_model: str = "proposal") -> float:
    """Predicted crossover N* where Q_FFT(N) = Q_c (both memory-bound, beta cancels)."""
    v = _variant(precision, mixed_model)
    q_c = contraction_terms(k, C, B, v)["Q"]
    per_n2 = sum(d["Q"] for d in fft_terms(1, C, B, v).values())  # Q_FFT / N^2
    return math.sqrt(q_c / per_n2)


def n_star_eq7_approx(k: int, C: int, B: int) -> float:
    """Eq. 7 right-hand approximation k * sqrt((C + 2B)/B)."""
    return k * math.sqrt((C + 2 * B) / B)


def ratio_fft_over_c(N: int, k: int, C: int, B: int, **kw) -> float:
    """Model prediction T_FFT/T_c = (N/N*)^2."""
    return (N / n_star(k, C, B, **kw)) ** 2
