# SUMMARY — RTX 3090

*Status at 2026-12-07 15:10: complete.* All 16 queue jobs (E1–E4, both passes), the measured ceilings, and E0
(including the Tu et al.-configuration runs) are done and analyzed. Final figures: `results/figures/rtx3090_20261207-144841/`.
Figures and the CSV behind each one are in `results/figures/rtx3090_<latest timestamp>/` (earlier runs: `results/figures/<timestamp>/`).

**Setup.** RTX 3090 (GA102, cc 8.6, 82 SMs, 6 MiB L2, 24 GB), driver 621.24 (WDDM, display
attached), CUDA 12.6, PyTorch 2.14.1+cu126, neuraloperator 2.0.0, Windows 11.

**Measured ceilings** (`results/roofline/rtx3090.json`; NVRTC microbenchmarks, see Checkpoint 3):

| ceiling | value |
|---|---|
| FP32 FMA | 37.8 TFLOP/s |
| DRAM | 886 GB/s |
| L2 | 2,536 GB/s |
| ridge | 42.6 FLOP/B |
| GEMM (practical) | TF32 37.6 / FP16 69.0 / FP32 24.5 TFLOP/s |

---

## H1 — the FFT/contraction crossover N\*

**Prediction.** Both components are memory-bound, so T_FFT/T_c ∝ N² (slope 2 on log-log axes),
crossing 1 at N\*² = M(C+2B)/(2B). Mixed precision is predicted to lower N\* by √2.

**FP32: mechanism supported, constant off by 1.4–1.5×.**

| k | slope (pred. 2) | N\* measured | N\* predicted | ratio | N\* with GEMM-only T_c |
|---|---|---|---|---|---|
| 8 (control) | 1.96 | 62 | 49 | 1.24 | 41 |
| 16 | 1.96 | 142 | 96 | 1.48 | 105 |
| 32 | 1.96 | 266 | 189 | 1.40 | 141 |

E2: B = 4, C = 128, N ∈ {64, 128, 256}. The fit error is < 0.03 in log space. For k = 8 the predicted
N\* lies below the grid, so its crossover is extrapolated.

- **Slope matches.** The FFT runs at 93–94% of measured DRAM bandwidth for N ≥ 128, and
  T_c is flat in N (k = 32: 8.31 / 8.32 / 8.40 ms).
- **The intercept is off.** The contraction as implemented (`torch.einsum`) permutes the full
  weight tensor before every call. The permute is 6.7 of the 8.3 ms at k = 32. It runs at 345 GB/s,
  while the FFT runs at 825 GB/s. Both have traffic amplification ≈ 3, but different achieved bandwidth.
  With T_c = GEMM only, N\* is within 0.74–1.09× of the prediction.

**Mixed precision: contradicted.** The proposal predicts N\*_mixed / N\*_fp32 = 1/√2 = 0.707.
We measure **1.25 (k = 8), 1.20 (k = 16), 1.76 (k = 32)**. N\* rises instead of falling.

- The weights stay complex64 in memory. Every call casts them to half (1.96 ms at k = 32), then
  permutes them as individual 2-byte scalars. That permute moves 1.16 GB of DRAM traffic but
  9.47 GB of L2 traffic, reaching 67 GB/s: 17.2 ms of the 20.2 ms contraction.
- The tensor-core GEMM itself is 2.2× faster than FP32, and the half-precision iFFT 1.8× faster.
- The corrected byte model (weights read at 8 B and cast every call; ×1.14 of FP32) also
  underestimates N\*, by 1.4–2.2×. The issue is the permute kernel's efficiency, not its byte count.

**Verdict:** H1's scaling law is **supported**. Its quantitative N\* is **not**: N\* is 1.4–1.5× too
high in FP32 and the mixed-precision direction is wrong. Both failures trace to one kernel
type, the strided weight-permute copy inside `einsum`. The compulsory model omits it by design.

### H1 in training (E2, forward + backward + Adam, same 9 configs)

T_FFT and T_c here include their backward kernels. The backward of an FFT is an FFT, and the backward
of the contraction is two GEMMs of the forward shape, so to first order both terms scale by the same
factor and the predicted N\* is unchanged. The optimizer step is outside both terms.

| k | FP32 slope | FP32 N\* | / pred. | mixed slope | mixed N\* | mixed / FP32 (pred. 0.707) |
|---|---|---|---|---|---|---|
| 8 | 2.03 | 58 | 1.18 | 2.09 | 65 | 1.12 |
| 16 | 2.04 | 129 | 1.34 | 2.08 | 135 | 1.05 |
| 32 | 2.05 | 225 | 1.19 | 2.11 | 345 | 1.53 |

- **Same verdict as inference.** Slope ≈ 2 holds (fit error < 0.03 in log space). FP32 N\* is
  1.2–1.3× the prediction (a little closer than inference's 1.24–1.48×), and mixed precision again
  raises N\* instead of lowering it.
- **The optimizer is the biggest single cost at large k and small N, and H1 has no term for it.**
  Adam costs 1.69 / 6.30 / 24.3 ms per step at k = 8 / 16 / 32, independent of N and of precision
  (Adam updates the FP32 master weights in both cases). That is 46.5% of training kernel time
  at N = 64, k = 32 and still 19.9% at N = 256. At k = 32 it moves 19.9 GB per step for 1.107 GB of spectral
  weights (4 layers × 8C²M). That is 18 bytes per weight byte, against a floor of 7 (read p, g, m, v; write p, m, v),
  at 819 GB/s = 92% of measured DRAM peak. PyTorch's default multi-pass (foreach) Adam is
  bandwidth-efficient but makes ~2.6× the compulsory passes.
- **Mixed-precision training is slower than FP32 for k ≥ 16** (N = 128, k = 32: 105.0 vs 66.9 ms of
  kernel time). The half-cast weight permute is now in forward and backward: `layout_copy` is
  56.2 ms (53.5%) at 217 GB/s.

## H2 — the L2 threshold for contraction traffic

**Prediction.** The permuted weight copy (8C²M bytes) is written by one kernel and read by the GEMM
right after. While it fits in L2 (6 MiB), the GEMM's DRAM traffic should fall below the compulsory
amount. Above that, it should reach the compulsory amount or more.

| 8C²M | ×L2 | A_c GEMM | A_c whole contraction |
|---|---|---|---|
| 1.18 MB (C=32, k=8; **added point**) | 0.19 | **0.19** | 2.02 |
| 4.72 MB | 0.75 | **0.69** | 2.59 |
| 17.8 MB | 2.8 | **1.12** | 3.02 |
| 69.2 MB | 11 | **1.03** | 2.92 |
| E2, 18.9–277 MB (9 configs) | 3–44 | 1.01–1.09 | 2.97–3.07 |

**Verdict: supported for the GEMM's traffic, with a large constant floor for the contraction as a whole.**
The GEMM shows a clean step at the L2 size. Even at 75% of L2, DRAM still delivers 69% of the compulsory bytes (≈ two-thirds of the weight copy):
the usable capacity for one tensor is below nominal. The whole contraction drops only from
≈ 3.0 to ≈ 2.0, because the permute's read of the original weights and its eventual write-back
always reach DRAM. **In time** the step is invisible at the E3 shape. The contraction is 3–32% of
kernel time, the C = 32 point is launch-bound (kernel sum 1.74 ms vs 3.99 ms in CUDA events), and
T_c per MB of weights shows no knee (26 / 30 / 24 µs per MB).

## E0 — Tu et al. reproduction (training, real NS 128 data, 5 profiled steps)

**What Tu et al. ran.** The paper (arXiv 2307.15034 v3) states no rank or model size. It uses "the official
implementation and default hyperparameters" (Sec. 4.1, B.3), with CP factorization for Navier-Stokes (Sec. 4.6),
and Fig. 9 profiles "full-precision FNO training" on an RTX 3090 Ti (B.4). The defaults of that time are neuraloperator
0.3.0 (the release that added `fno_block_precision`):
- 24×24 modes (k = 12), hidden 64, lifting/projection 256, 4 layers, batch 16;
- `implementation='reconstructed'`, rank 1.0, `torch.optim.Adam`.

We rebuilt that configuration in 2.0.0 (`run_e0.py --preset tu2023`). Fig. 9 lists `vector_2d_fft<128u,128u,16u,16u,…>`,
the cuFFT kernel of an unpadded 128 grid. With the YAML's domain padding the FFT is 148 points and runs as
`prime_fft_factor<37>`, so the profiled run had **no padding**. That is inferred from the figure (`--domain-padding 0`).

| run | GPU ms/step | complex GEMM, % of top 10 | % of all kernels | #1 kernel |
|---|---|---|---|---|
| **Tu et al. Fig. 9** (3090 Ti) | — | **32.2** (3 kernels) | — | `direct_copy` elementwise 13.8% of top 10 |
| **tu2023, CP rank 1.0, reconstructed, no padding** | 191.2 | **32.6** (3 kernels) | 26.1 | complex `mul` 18.3% |
| tu2023, CP rank 1.0, padded | 218.8 | 30.6 | 22.9 | complex `mul` 16.0% |
| tu2023, dense, no padding | 55.6 | 0 | 0.5 | cuDNN conv wgrad 14.0% |
| tu2023, dense, padded | 81.6 | 0 | 0.3 | cuFFT `prime_fft_factor<37>` 11.5% |
| 2.0.0 FNO_Medium2d dense FP32, B = 8 | 39.9 | 0 | 3.5 | cuDNN conv wgrad 11.0% |
| 2.0.0 FNO_Medium2d dense mixed, B = 8 | 41.8 | 0 | 5.0 (half) | strided float copy (`ViewAsRealBackward0`) 20.7% |
| 2.0.0 CP rank 0.1, factorized, B = 8 (3.54M params) | 125.0 | 40.6 | 33.2 | complex `mul` 27.7% |

**Reproduced.**
- The CP rank 1.0 'reconstructed' model, unpadded, gives three `cgemm` kernels at 32.6% of the top 10. Fig. 9 has three
  at 32.2%. Tile shapes are close: ours are 32x64_nt / 64x32_nn / 32x64_tn, theirs 64x32_tn / 64x32_nn / 64x64_nt.
- The dense model has no cgemm in its top 10 at all, so **Fig. 9 is a CP profile**. It cannot be dense FNO at these settings.

**What the cgemm kernels are.** The ATen call stacks attribute them to `aten::matmul > aten::mm` (forward) and `MmBackward0` (2× backward).
That is **reconstructing the dense weight from its CP factors**, one large complex GEMM per layer per step,
not contracting activations with weights. The actual spectral contraction (`einsum > bmm` and its backward) is about 0.3 ms/step.
The Khatri-Rao product feeding that GEMM is the two complex `mul` kernels (2 per layer forward, plus backward).
Together, reconstruction is about 106 of 191 ms/step (55%).

**Not reproduced.**
- Our top two kernels are those `mul`s (40% of the top 10). Fig. 9's are `direct_copy` (13.8%) and GELU backward (11.5%).
- Fig. 9's truncated `elementwise_kernel<128,…>` and `vectorized_elementwise_…` entries could be the same muls under a different
  tensorly/tltorch version, but the truncated names don't let us check. Library versions differ: we use 2.0.0 + PyTorch 2.14.

**Takeaway for the study.** Tu et al.'s complex-GEMM hotspot is a property of rank-1.0 CP 'reconstructed' TFNO.
It is the cost of rebuilding weights every step. Dense FNO, which is the subject of H1 and H2, spends 0–3.5% in complex GEMMs.
In dense FP32 training the time goes to the long tail of memory-bound elementwise and copy kernels and to the optimizer
(in 2.0.0 FNO_Medium2d, AdamW is 26% of FP32 GPU time, 10.4 ms/step).

**Earlier runs.**
- CP rank 1.0 with 2.0.0's `factorized` implementation runs out of memory at B = 8: rank ≈ 38k gives a 5.2 GB B × R × M intermediate.
  'Reconstructed' never builds that intermediate.
- Correction: an earlier draft compared CP rank 0.1's 33.2% of *all* kernels with Fig. 9's 32.2% of the *top 10*.
  Like for like, rank 0.1 is 40.6% of its top 10, and the paper-config run (32.6%) is the match.

## E1 / E4 — one-factor sweeps and precision (inference)

From the E0 base (8.81 ms): N 64/256 → 3.74/28.34 ms; k 8/16 → 7.08/7.52; C 32/128 → 4.05/22.46;
B 4/16/64 → 5.34/15.61/57.49; **TF32 8.55 (−3%)**, **mixed 10.34 (+17%)**. No OOM; the largest is 2.7 GB at B = 64.
In all three precisions the whole layer is DRAM-bound: 83% / 86% / 67% of measured DRAM peak.
TF32 moves the GEMM from 82% to 93% of DRAM peak. It was already near the roof, so it gains only 12%.

**Training timing (E1, fwd + bwd + Adam, CUDA events).** Base 30.51 ms; N 64/256 → 16.66/84.13;
k 8/16 → 19.57/21.82; C 32/128 → 12.96/86.86; B 4/16/64 → 21.04/49.52/161.86;
**TF32 30.36 (−0.5%)**, **mixed 38.86 (+27%)**. No OOM; peak memory 7.2 GB at B = 64.
TF32 does nothing for training and mixed precision costs more in training than in inference (+27% vs +17%),
for the same weight-cast reason, applied in both directions.

**Training component shares (E1, Fig. 1 training).** At the base config (30.1 ms of kernels) the spectral path
(FFT + iFFT + truncation + contraction GEMM + layout copy) is 33% of kernel time. The rest is elementwise (27.5%),
the optimizer (20.3%) and pointwise convs (18.7%). The contraction GEMM never exceeds 7.8% in any E1 config.
- **The optimizer share follows weights ÷ work.** 37.7% at N = 64, 7.3% at N = 256, 28–30% at C = 128 or B = 4,
  and 3.8% at B = 64.
- **Mixed precision:** the weight cast-and-permute (`layout_copy`) rises from 11.2% to 33.6%, the largest single component.
  This is why mixed training is +27%.
- **TF32 is identical to FP32** to within 1% in every component.

---

## Every place the measurements disagree with the proposal's assumptions

1. **The contraction is not "GEMM + one weight read".** `einsum` re-permutes the full weight tensor on
   every call. That is ~2 extra weight-sized DRAM transfers (A_c ≈ 3), and the permute takes 64% (k = 16) to 81% (k = 32) of T_c.
2. **The FFT is not just cuFFT.** Norm scaling, two `fftshift` rolls, zero-fill and the c2r input
   clone bring A_FFT ≈ 3. Bookkeeping kernels take about as long as the cuFFT kernels (Phase 1: 190 vs 176 µs).
3. **The mixed-precision byte model is wrong in both size and direction.** Weights are not stored
   in half. They are read at 8 B, cast every call, and permuted by a slow 2-byte strided kernel.
   N\* rises 1.2–1.76× instead of falling to 0.707×.
4. **The FP32 complex GEMM is not memory-bound at small B.** It executes 8–16× the algorithmic FLOPs
   (tile padding at B = 4) and is compute-limited on executed work at k = 16 (55% of FP32 peak).
5. **L2 capacity is not a sharp 6 MiB.** A weight copy at 75% of L2 is still read mostly (≈ two-thirds) from DRAM by the next kernel.
6. **Non-spectral work dominates many configs.** Elementwise ops (bias, GELU, soft-gating, skip add)
   and pointwise convs take 45–55% of kernel time at N = 256. Neither H1 term includes them.
7. **The layer is launch-bound at small sizes.** For small configs CUDA-event time is 2–8× the kernel sum.
   This WDDM / Python launch overhead is not part of any roofline term.
8. **Measurement method.** Kernel-replay ncu under-counts DRAM writes by 7–14% for below-L2 working sets.
   Byte counters therefore use application replay (deviation from the proposal, Checkpoint 2).
9. **Budget.** ~11 GPU-h per GPU on the 3090, about 2× the proposal's estimate (Checkpoint 5).
10. **Training is not "inference × 3".** Adam's update of the spectral weights is 2–47% of training kernel
    time in E2, scales with C²k² and not with N, and is in no hypothesis term.
11. **The motivating profile is a CP-reconstruction profile.** Tu et al.'s ~32% complex-GEMM share comes from
    rebuilding rank-1.0 CP weights every step, not from the spectral contraction. Dense FNO spends 0–3.5% there (E0).

## Corrections made during the run (all derived data; no measurement was re-run)

- E0 v1 aggregation counted a profiler annotation span as a kernel → `top10_v2.csv` (Checkpoint 4).
- E0 comparison with Fig. 9 used mismatched denominators (all kernels vs top 10). Corrected above.
- Fig. 9 was described as "TFNO-CP". The paper's caption says only "FNO training". Our runs show it is CP (see E0).
- ncu unitless counters with thousands separators were parsed as 0 → tensor-op counts re-derived into
  `tensor_ops_v2.csv` (affects compute utilization of TF32 and mixed rows only).
