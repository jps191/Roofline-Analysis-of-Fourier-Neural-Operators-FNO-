# CHECKPOINTS.md — checkpoint reports and decisions (RTX 3090)

Checkpoints 0 and 1 were reported in the session and approved. From Checkpoint 2 on,
you asked me (2026-12-07, ~03:10) to **"continue on all phases while I'm away"**.
Every checkpoint below was therefore written up here instead of waiting. Where the
task said "wait for my choice", I took the recommended option, marked it
**DECIDED FOR YOU**, and kept it reversible. Nothing was installed.

**Decisions (your answers, 2026-12-07 ~15:00):**
1. Checkpoint 2, ncu scheme: **hybrid kept.** Byte counters use application replay; FLOP and
   roofline counters use kernel replay. Report it as a deliberate deviation, justified by the 7–14% kernel-replay
   DRAM-write undercount measured in Phase 2.
2. Checkpoint 3, ceilings: **NVRTC microbenchmarks on every GPU, plus one ERT run on a Linux cluster GPU
   as a cross-check.** No WSL2 here: you expect it to be slower, and it would need installs.
3. Checkpoint 5, budget: **request ≥ 25 GPU-h per cluster GPU type and run the full queue unchanged.**
   (The 3090 queue took ~11.5 h.)
4. Checkpoint 4, CP rank: **you asked what Tu et al. used.** Findings are in Checkpoint 4 under
   "What Tu et al. actually ran". Short version: the paper states no rank. It used the library's 2023 defaults,
   which are rank 1.0 with `implementation='reconstructed'`, 24×24 modes and batch 16. That is not the 2.0.0
   configuration our E0 used.

---

## Checkpoint 2 — harness (Phase 2)

**Built.**
- `fnoperf/`: `model.py`, `instrument.py`, `timing.py`, `compulsory.py`, `collect.py`, `experiments.py`, `env.py`, `microbench.py`, `analysis.py`
- `scripts/`: `run_timing.py`, `run_profile.py`, `trace_layer.py`, `run_roofline.py`, `run_e0.py`, `run_analysis.py`, `run_queue.py`, `run_visible.ps1`
- `configs/`: `e0`–`e4.yaml`, `smoke.yaml`, `pilot.yaml`
- `tests/test_compulsory.py`: 12 tests, all passing. They reproduce Table 2 (N* ≈ 50/96/190 FP32, 35/68/134 mixed) and Table 3 (4.7/17.8/69.2 MB).

**Smoke test** (N=64, k=8, C=32, B=4, 4 layers, FP32; both passes): timing, nsys, NVTX check, ncu, and parsed rows all worked.
One complete row (all 93 fields): `results/smoke/example_row_inference_h1C.txt`.

**Time for one profiled run:**

| Run | Wall time | Breakdown |
|---|---|---|
| smoke inference | 4.5 min | nsys 7 s, nsys-check 6 s, ncu-A 14 s, ncu-B 179 s, CSV export ~60 s |
| smoke training | 12.0 min | ncu-B 505 s |
| pilot, largest E2 config (N=256, k=32, C=128, B=4, FP32, inference) | **5.5 min** | ncu-B 216 s |

**Deviation from the prompt (needs your OK in the morning).** Nsight Compute runs
as *two* runs per configuration, both on the same single steady-state iteration
and both with `--cache-control none`:

- **A. application replay, byte counters + duration only (1 pass).** Trusted source for DRAM/L2 bytes.
- **B. kernel replay, FLOP instruction counts + SpeedOfLight + 3 hierarchical roofline sections.**

Reason: with every metric and section in application replay the tiny smoke config needed
16 full program re-runs (486 s). Kernel replay is fast, but it disturbs exactly the L2
state H2 measures. On the below-L2 E3 points it under-counted DRAM writes by 7–14%
and changed the GEMM's DRAM reads from 1.38 to 1.18 MB
(`results/phase2_replaytest/`). Instruction counts don't depend on cache state, so B is
safe for FLOPs and %-of-peak.

**Findings that disagree with the proposal (so far):**
1. **A_j < 1 happens.** When a working set is below 6 MiB, data written by the previous
   kernel or layer is read from L2, so DRAM bytes fall below the compulsory value
   (smoke: A_FFT = 0.64, GEMM-only A = 0.05). Sec. 4.3 states A_j ≥ 1.
2. **Small configurations are launch-bound on WDDM.** Smoke inference: kernels sum to
   0.48 ms, CUDA events say 4.0 ms. That's why the per-component analysis uses nsys
   kernel time. End-to-end time is reported separately.
3. **ncu durations are at locked base clock** (default `--clock-control base`). Only
   nsys/CUDA-event times are used as times.

---

## Checkpoint 3 — measured ceilings (Phase 3)

**DECIDED FOR YOU.** ERT can't run here: no WSL2, no `nvcc`, no usable MSVC. I chose
the no-install option: hand-written CUDA microbenchmarks compiled at runtime with
**NVRTC** (inside the PyTorch wheel) and launched through the CUDA driver API via
ctypes (`fnoperf/microbench.py`, `scripts/run_roofline.py`). It works the same on
Linux, so the clusters can use it too (or ERT there). Reversible: if you want ERT,
`wsl --install` + CUDA toolkit is the path.

`results/roofline/rtx3090.json`:

| | measured | Table 1 nominal | ratio |
|---|---|---|---|
| FP32 peak P (FMA kernel) | **37.8 TFLOP/s** | 35.6 | 1.06 (boost clock > rated) |
| DRAM β (streaming read, ≥96 MiB) | **886 GB/s** | 936 | 0.95 |
| ridge point R = P/β | **42.6 FLOP/B** | 38.0 | 1.12 |
| L2 bandwidth (read, ≤ 0.8×L2) | **2,536 GB/s** | not published | — |
| L2 ridge P/β_L2 | 14.9 FLOP/B | — | — |
| copy (read+write) | 830 GB/s | — | — |
| cuBLAS TF32 / FP16 / FP32 GEMM (context) | 37.6 / 69.0 / 24.5 TFLOP/s | — | — |

The measured R is higher than Table 1's, so every component in Sec. 4.4 is even more
safely below the ridge (in terms of *algorithmic* intensity).

**Caveat documented** (LEARNING.md Phase 3): a grid larger than the number of resident
blocks splits the sweep into waves. Each wave then reuses its half of a 12 MiB buffer
from L2, which looks like a 12 MiB L2. With resident-only grids, ncu shows 4.8% L2 hit
rate at 12 MiB. The real capacity is 6 MiB.

---

## Checkpoint 4 — E0 (Phase 4)

**Status (06:45):** E0 ran on the real NS 128 dataset (md5 verified) for dense FP32 and dense
mixed: 10 warm-up + 5 profiled training steps each, B = 8, FNO_Medium2d. Nothing was trained
to convergence. Results are in `results/e0/top10_v2.csv` and `results/e0/*_top_kernels_v2.csv`.

**Correction: `results/e0/top10.csv` (v1) is superseded.** The v1 aggregation counted the
profiler's GPU-side `Optimizer.step#AdamW.step` span as if it were a kernel. That span
overlaps the real optimizer kernels, so time was counted twice and the span showed up as
"#1 kernel, 20.7%". v2 (`fnoperf/e0agg.py`) counts only kernel / memcpy / memset events from
the saved Chrome traces. `scripts/reaggregate_e0.py` re-derived v2 from the same traces;
nothing was re-run. `run_e0.py` now uses v2 directly.

**CP-TFNO at rank 1.0 hit OOM, as recorded in the queue log (06:32).** This was my
configuration error, not a finding. A CP rank of 1.0 means a rank chosen so the parameter
count matches dense, here R ≈ 38,400. The factorized contraction builds a B × R × M
intermediate: 8 × 38,446 × 2112 × 8 B = 5.197 GB, exactly the failed allocation.
Tu et al. do not state their rank. **I queued a rerun at rank 0.1**, the library's own
`TFNO` default ("~10% of the dense parameters"); it ran fine (below). **Your call:** keep 0.1, or name the rank
you want.

**Our top 10 (GPU time per step, % of all GPU time; FP32 = 39.9 ms/step, mixed = 41.8 ms/step):**

| # | dense FP32 | % | dense mixed | % |
|---|---|---|---|---|
| 1 | cuDNN conv weight-grad (`wgrad_alg0`) | 11.0 | strided float copy (`ViewAsRealBackward0` → `contiguous`) | 20.7 |
| 2 | copy complex<float> (`direct_copy`, mostly einsum → bmm permute) | 8.1 | copy half (permute of half weights) | 7.6 |
| 3 | add complex<float> (AdamW on complex weights) | 6.6 | add complex<float> (AdamW) | 6.3 |
| 4 | mul complex (AdamW, FFT norm) | 5.7 | mul complex | 4.9 |
| 5 | conj (bmm backward, AdamW `addcmul_`) | 5.1 | cast to half | 4.6 |
| 6 | add float (strided) | 5.0 | addcmul (AdamW) | 3.1 |
| 7 | GELU backward | 4.1 | copy (cast, unrolled) | 2.6 |
| 8 | cuDNN conv forward | 4.0 | div complex (AdamW) | 2.4 |
| 9 | add float (vectorized) | 4.0 | add half | 2.0 |
| 10 | roll (fftshift) | 3.3 | cuFFT `vector_2d_fft` | 2.0 |

**CP-TFNO, rank 0.1 (ran 06:40, 3.54M parameters = 10% of dense): 125.0 ms GPU time/step, 3.1× dense.**

| # | kernel | % of all | launched by |
|---|---|---|---|
| 1 | strided complex mul | 27.7 | `einsum > mul` (CP contraction, 20.6 ms/step) and `MulBackward0` (14.9 ms/step) |
| 2 | `ampere_cgemm_64x32_nn` | 10.7 | `tensordot > mm` (forward) and `MmBackward0` |
| 3 | copy complex<float> | 9.0 | permute / contiguous copies |
| 4–7 | `ampere_cgemm_64x32_{nc,nt,tn,cn}` | 5.6–5.7 each | `MmBackward0` |
| 8 | conj | 4.6 | `MulBackward0` (complex grad needs the conjugate) |
| 9 | complex reduction | 3.7 | `MulBackward0 > sum` (broadcast backward) |
| 10 | cuDNN conv weight-grad | 3.5 | channel MLP / skip convs |

All complex GEMMs together are **33.2%** of GPU time. Their kernel names (`64x32_tn`,
`64x32_nn`, `…_nt`) are the family in Tu et al.'s Fig. 9, where three cgemms make up ~32%.
This confirms the difference below comes from **CP vs dense**. Note the CP model is 10× smaller
but 3.1× *slower* than dense at this shape: the factorized contraction becomes broadcast
multiplies and reductions over a B × R × modes intermediate. Tu et al.'s list does not show
the strided `mul` at the top. A newer tensorly/opt_einsum contraction path is the likely
cause; not verified.

(Fixed at the same time: in the first rows of `top10_v2.csv` the factorization rank was
overwritten by the kernel ranking column. Both were called `rank`. The CP tag carries
`r0.1`, and future rows write `factorization = cp(rank=0.1)`.)

**Compared with Tu et al. Fig. 9 (TFNO-CP, FP32, RTX 3090 Ti):**
- **These agree:** a `direct_copy` complex copy kernel is near the top in both (theirs #1 at
  13.8% of top-10; ours #2 at 14.2% of top-10). GELU backward is in both top 10s (11.5% vs 7.2%).
  `vector_2d_fft<128,128,…>` appears in both: theirs is #10, ours is 2.8% of FP32 time, just
  outside the top 10.
- **These differ:** Tu et al. have three `cgemm` kernels (fwd + 2 bwd) at ~32% of top-10 time.
  For our dense model, all complex GEMMs together are only 3.5% of GPU time. That fits their
  CP factorization: they contract against factor matrices, which takes more and larger GEMMs
  than one dense batched GEMM over modes. The CP rank-0.1 run (above) confirms it: 33.2%.
- **We see something they don't report:** AdamW on the complex spectral weights. The optimizer
  span is 10.4 ms/step, 26% of FP32 GPU time. It runs as many elementwise complex
  add/mul/conj/addcmul/div kernels. Of 34.66M parameters, 34.60M are complex spectral weights.
  A CP-factorized model has ~10× fewer, which may be why it is absent from their figure.
- **Mixed is slower than FP32 in training too** (41.8 vs 39.9 ms/step). The #1 kernel is the
  backward of `view_as_real` on the complex weights: 4 strided float copies per step,
  2.16 ms each (≈ 69 MB × 2 in 2.16 ms ≈ 64 GB/s). Same root cause as the inference-side
  half permute in E2: strided element-wise copies over the full weight tensor.
- **Other differences** that prevent an exact reproduction: different hardware (3090 vs 3090 Ti),
  different software versions (neuraloperator 2.0.0 vs the 2023 release they used), GroupNorm in their blocks,
  and dense vs CP.

Tu et al. Fig. 9 (from the arXiv HTML figure `ns_kernels.png`): full-precision FNO
**training** on NS, RTX 3090 Ti, PyTorch Profiler top 10 (share of top-10 time):

| # | kernel | % |
|---|---|---|
| 1 | `elementwise_kernel<128,2,…direct_copy…>` | 13.8 |
| 2 | `vectorized_elementwise_kernel<4, GeluBackwardCUDA…>` | 11.5 |
| 3 | `ampere_cgemm_64x32_tn` | 11.0 |
| 4 | `ampere_cgemm_64x32_nn` | 10.8 |
| 5 | `ampere_cgemm_64x64_nt` | 10.4 |
| 6 | `elementwise_kernel<128,…` | 10.0 |
| 7 | `vectorized_elementwise_…` | 9.2 |
| 8 | `vectorized_elementwise_…` | 9.1 |
| 9 | `vectorized_elementwise_…` | 7.7 |
| 10 | `vector_2d_fft<128u,128u,16u,16u,…>` | 6.4 |

Their module timeline shows `TFNO2d` with `FactorizedSpectralConv`, `MLP`, and GroupNorm in every block.

---

### What Tu et al. actually ran (added 2026-12-07 15:10, after your question on decision 4)

- **The paper** (arXiv 2307.15034 v3, full text read) states no rank and no model size. It says "official implementation and
  default hyperparameters" (4.1, B.3), CP for Navier-Stokes (4.6), and Fig. 9 = "full-precision FNO training", RTX 3090 Ti (B.4).
- **The 2023 defaults** (neuraloperator 0.3.0 `config/default_config.yaml`, `scripts/train_navier_stokes.py`):
  24×24 modes, hidden 64, lifting/projection 256, 4 layers, channel MLP 0.5, domain padding 0.078125,
  `implementation: reconstructed`, `factorization: None`, `rank: 1.0`, batch 16, `torch.optim.Adam(lr 1e-3, wd 1e-4)`.
- **The Fig. 9 image** (checked directly) shows `ampere_cgemm_64x32_tn` 11.0%, `_64x32_nn` 10.8%, `_64x64_nt` 10.4% (= 32.2% of the
  top-10 pie), plus `direct_copy` 13.8%, GELU backward 11.5%, `vector_2d_fft<128u,128u,16u,16u,…>` 6.4%.
  `vector_2d_fft<128…>` is the kernel for an unpadded 128 grid, so their run had no domain padding. With padding we get `prime_fft_factor<37>` (148 points).
- **New option** `run_e0.py --preset tu2023 [--factorization cp] [--domain-padding 0]`. It rebuilds that configuration in 2.0.0, and
  existing presets and tags are unchanged. Four runs, 14:46–14:48:

| run | ms/step | cgemm % of top 10 |
|---|---|---|
| CP r1.0 reconstructed, no padding | 191.2 | **32.6** |
| CP r1.0 reconstructed, padded | 218.8 | 30.6 |
| dense, no padding | 55.6 | 0 |
| dense, padded | 81.6 | 0 |

- **Result:** Fig. 9 is a CP rank 1.0 'reconstructed' profile. Its cgemm kernels are the per-step **reconstruction of the dense weight
  from the CP factors** (`aten::matmul > aten::mm` + 2× `MmBackward0`), not the spectral contraction (`einsum > bmm`, ~0.3 ms/step).
  Reconstruction, including its Khatri-Rao `mul` kernels, is ~55% of GPU time.
- Not reproduced: our top two kernels are those complex `mul`s, while Fig. 9's are `direct_copy` and GELU backward. This may be a library-version difference,
  and their truncated kernel names can't settle it.
- **Decision (yours, 15:00):** headline E0 = `--preset tu2023 --factorization cp --domain-padding 0`. Keep the 2.0.0 Medium2d runs as the
  "library today" comparison and CP rank 0.1 as a supplementary row.
- **Correction:** I earlier compared rank 0.1's 33.2% of *all* kernels with Fig. 9's 32.2% of the *top 10*. Like for like, rank 0.1 is 40.6%.
  I also called Fig. 9 "TFNO-CP"; the caption says only "FNO training". The CP part is now shown by our runs, not by the caption.
- Bookkeeping: the new `preset` / `implementation` / `domain_padding` columns changed the E0 row schema, so these rows went to timestamped
  siblings `results/e0/top10_v2_<ts>.csv` (append-only rule; nothing overwritten). On a fresh machine all runs share one file.

## Checkpoint 5 — pilot and budget (Phase 5)

Pilot (N=256, k=32, C=128, B=4, FP32, inference, fully profiled incl. the NVTX check): **5.5 min**.
Training runs cost ~2.7× inference (smoke: 12.0 vs 4.5 min); ncu-B (kernel replay)
dominates because a training step has ~3× the kernels.

| | runs | per run | total |
|---|---|---|---|
| inference (E1 12 + E2 18 + E3 4) | 34 | ≤ 5.5 min | ≈ 3.1 h |
| training (E1 12 + E2 18; E3 is inference-only per the proposal) | 30 | ≈ 15 min | ≈ 7.5 h |
| timing runs (CUDA events) | 64 | 0.3–1 min | ≈ 0.6 h |
| **3090 total** | | | **≈ 11 h** |

The proposal's count (E1 11 + E2 18 + E3 3, × 2 passes = 64 runs) gives the same order:
≈ 32 × 5.5 + 32 × 15 min ≈ **11 h**. The proposal's Sec. 7 assumed ~6 min per run (≈ 6
GPU-h per cluster GPU). **The measured cost is about 2× that, because training runs are
~3× inference.** Suggest requesting ≥ 25 GPU-h per cluster GPU type, or cutting cost by
profiling only one of the four identical layers in ncu run B (≈ 4× cheaper).

---

## Phase 6 — experiments (running)

Queue: `queues/rtx3090_phase6.txt` (status in `queues/rtx3090_phase6.txt.done`), in a visible window,
log `results/logs/20261207-032415_phase6_queue.log`. Order as the task specifies:
E2 inference FP32 → E2 inference mixed → E3 → E1 inference → E2 training → E1 training.
E0 is appended once the dataset finishes downloading.

### Quick look after E2 (inference, 05:10) — figures in `results/figures/20261207-050838/`

All 18 E2 inference profiles ran; the rule-3 kernel-list check said "identical" for every one.
T_FFT / T_c per k, fitted as log ratio vs log N (3 points: N = 64, 128, 256):

| precision | k | slope (model 2) | N* measured | N* proposal | meas/pred | N* GEMM-only def. | N* corrected mixed model |
|---|---|---|---|---|---|---|---|
| fp32 | 8 | 1.96 | 62 | 49 | 1.24 | 41 | – |
| fp32 | 16 | 1.96 | 142 | 96 | 1.48 | 105 | – |
| fp32 | 32 | 1.96 | 266 | 189 | 1.40 | 141 | – |
| mixed | 8 | 1.99 | 77 | 35 | 2.21 | 31 | 56 |
| mixed | 16 | 1.98 | 170 | 68 | 2.50 | 54 | 109 |
| mixed | 32 | 1.99 | 469 | 134 | 3.50 | 105 | 216 |

(k = 8 is the control: predicted N* = 49 lies below the grid, so its crossover is extrapolated.)

- **The slope agrees with H1.** Slopes of 1.96–1.99 match the memory-bound model, where T_FFT grows like Q_FFT ∝ N² and T_c does not depend on N. Measured T_c is flat in N to within 2% (k = 32 FP32: 8.31 / 8.32 / 8.40 ms).
- **N\* (FP32) is 1.4–1.5× too high with the agreed T_c definition.** The reason is the weight permute copy inside the contraction: at k = 32 it is 6.7 ms of the 8.3 ms. It moves 2.31 GB of DRAM traffic per forward pass (4 layers), which is about 2× the compulsory weight traffic, at 345 GB/s. The GEMM alone runs at 739 GB/s (83% of measured DRAM peak) with A ≈ 1.0. With the GEMM-only definition, N\* lands at 0.74–1.09× the prediction.
- **The FFT is DRAM-bound as modelled.** h1:FFT runs at 825 GB/s (93% of measured peak), with A_FFT ≈ 3.0. The A_FFT ≈ 3 comes from the norm scale, the c2r input clone and the shifts, which the compulsory 16BCN² does not include.
- **Mixed precision contradicts the proposal's N\*/√2.** N\* goes **up**, by 1.2× to 1.76× relative to FP32. The cause is one kernel. For mixed precision neuraloperator casts the weights to half and permutes them as individual `c10::Half` scalars (`direct_copy_kernel … lambda(c10::Half)`, 4.24 ms per layer at k = 32). That copy moves only 1.16 GB of DRAM traffic but 9.47 GB of L2 traffic (8× amplification from uncoalesced 2-byte accesses), and reaches just 67 GB/s of DRAM throughput. The tensor-core GEMM itself is 2.2× faster than FP32 (724 µs against 1605 µs), and the half-precision iFFT is 1.8× faster. The corrected (observed-path) model also underestimates N\*, by 1.4–2.2×, because it counts bytes and not this kernel's poor efficiency.
- **Fig. 1 (runtime shares):** at k ≥ 16 and small N the layout copy is the largest component. At N = 256 the elementwise ops (bias, GELU, soft-gating, skip add) and the pointwise convs together take 45–55%. These lie outside both H1 terms.

### Quick look after E3 (05:31) — figures in `results/figures/20261207-053112/`

All 4 E3 profiles ran, with the rule-3 check "identical" for each. Contraction traffic
amplification A_c = DRAM bytes / Q_c, where Q_c is the compulsory 8MC(C+2B):

| C | k | 8C²M (MB) | vs L2 6.29 MB | A_c GEMM only | A_c whole contraction | T_c (µs, 4 layers) | layer time (CUDA events, ms) |
|---|---|---|---|---|---|---|---|
| 32 | 8 | 1.18 | 0.19× | **0.19** | 2.02 | 60 | 3.99 |
| 64 | 8 | 4.72 | 0.75× | **0.69** | 2.59 | 124 | 3.95 |
| 64 | 16 | 17.8 | 2.8× | **1.12** | 3.02 | 539 | 4.13 |
| 64 | 32 | 69.2 | 11× | **1.03** | 2.92 | 1668 | 5.34 |
| E2 (C=128) | 8/16/32 | 18.9–277 | 3–44× | 1.01–1.09 | 2.97–3.07 | | |

The C=32 row is the point I added to the proposal's grid.

- **H2 is supported for the GEMM.** Well below L2, the GEMM reads the permuted weight copy
  mostly from L2: A = 0.19 at 1.2 MB. At 4.7 MB (75% of L2), A = 0.69. The weights are 89% of Q_c
  there, so roughly two-thirds of the copy was already evicted before the GEMM read it.
  Above L2 it reads it from DRAM: A = 1.03–1.12 for
  all 11 profiled configs with 8C²M ≥ 17.8 MB (2 from E3, 9 from E2). That is a step at the L2 size, not a gradual trend.
- **The whole contraction shows the step at a smaller scale (2.0 → 3.0).** The permute
  copy always reads the original weights from DRAM, and its write reaches DRAM
  eventually (write-back L2). Below L2, the only saving is the GEMM's re-read.
  Amplification above 1 has a floor of about 2 that comes from the permute itself,
  not from cache capacity.
- **In time, H2 barely matters at this shape.** T_c per MB of weights is 26 / 30 / 24 µs
  at 4.7 / 17.8 / 69 MB, with no knee. At C = 64, N = 128 the contraction is only 3–32% of
  kernel time (Fig. 1 E3). The C = 32 point is launch-bound: its kernel sum is 1.74 ms but
  CUDA events measure 3.99 ms.
- **The measurement method mattered.** The below-L2 points rely on application replay for
  the byte counters. Kernel replay under-counted these points' DRAM writes by 7–14% in
  the Phase 2 test, which is why the hybrid A/B ncu scheme exists.

### Quick look after E1 inference and E4 (06:45) — figures in `results/figures/20261207-064329/`

E1 varies one factor at a time from the E0 base (N128 k32 C64 B8 FP32). Layer time is the
median of CUDA events over 4 layers; IQR ≤ 1% except N=64, where it is 2.9%.

| factor | values | layer ms | scaling |
|---|---|---|---|
| N | 64 / **128** / 256 | 3.74 / **8.81** / 28.34 | ×2.4 then ×3.2 per doubling, approaching ×4 (N², memory-bound) |
| k | 8 / 16 / **32** | 7.08 / 7.52 / **8.81** | weak: the spectral contraction is a minority at this shape |
| C | 32 / **64** / 128 | 4.05 / **8.81** / 22.46 | ×2.2 then ×2.5 (weights ∝ C² start to show) |
| B | 4 / **8** / 16 / 64 | 5.34 / **8.81** / 15.61 / 57.49 | per sample 1.34 / 1.10 / 0.98 / 0.90 ms: weight reads get amortized |
| precision (E4) | **fp32** / tf32 / mixed | **8.81** / 8.55 / 10.34 | TF32 −3%, mixed **+17%** |

No E1 inference config hit OOM; peak memory was 2.7 GB at B = 64.

**E4, precision at the E0 base (component kernel time, µs, 4 layers; bottleneck vs measured ceilings):**

| component | fp32 | tf32 | mixed | comment |
|---|---|---|---|---|
| contraction GEMM | 487 (DRAM 82%) | 429 (DRAM 93%) | 231 (DRAM 94%) | TF32 and FP16 move the GEMM onto the DRAM roof |
| contraction total | 1752 | 1695 | 3737 (L2-bound) | mixed: half-weight permute copy 2744 µs at 13% DRAM / 36% L2 |
| FFT + iFFT | 2000 (DRAM 93%) | 1999 | 1535 | half-precision iFFT |
| pointwise conv | 1704 | 1502 | 1674 | TF32 conv uses tensor cores; mixed keeps convs FP32 |
| whole layer | 8657 (DRAM 83%) | 8395 (DRAM 86%) | 10083 (DRAM 67%) | |

- **TF32 barely helps (−3%).** TF32 replaces 92% of the GEMM's FFMA instructions with tensor-core
  ops (8.86 G tensor FLOP), yet the GEMM gets only 12% faster. FP32 had it at 82% of DRAM
  bandwidth already, so it was close to memory-bound. Almost the whole layer is DRAM-bound
  in every precision.
- **Mixed is a net loss at the E0 shape, as in E2**: the half-weight cast and permute add
  more than the half-precision iFFT and the tensor-core GEMM save.

**Bug found and fixed while doing E4: tensor-core op counts were 0 in every row.** ncu prints
the unitless `sm__ops_path_tensor_*` counters with thousands separators, and the parser kept
unitless columns as text. Fixed in `fnoperf/collect.py`, with a regression test
`tests/test_ncu_parse.py`. Corrected counts for the rows already written are re-derived from each
run's saved `*_kernels.csv` by `scripts/fix_tensor_ops.py` into `results/<exp>/tensor_ops_v2.csv`.
The originals are untouched, and `analysis.load_components` overlays the corrected values.
This affects compute utilization of TF32 and mixed rows only (58 rows in E1 and E2). Times,
bytes and FP32 FLOPs were never affected. Jobs started after 06:50 use the fixed parser.

### Quick look after E2 training and E1 training timing (11:55) — figures in `results/figures/20261207-114347/`

- **H1 holds in training too.** FP32 slopes are 2.03–2.05, and N\* is 58 / 129 / 225 against 49 / 96 / 189 predicted
  (1.18 / 1.34 / 1.19×). Mixed N\* / FP32 N\* = 1.12 / 1.05 / 1.53, against the proposal's 0.707. Same verdict as inference.
- **Adam is a new, N-independent cost.** 1.69 / 6.30 / 24.3 ms at k = 8 / 16 / 32 (C = 128), the same in FP32 and mixed.
  At k = 32 it moves 19.9 GB per step: 18 B per weight byte against a floor of 7, at 819 GB/s (92% of DRAM).
  That is up to 46.5% of training kernel time (N = 64, k = 32). Added as disagreement #10 in the SUMMARY.
- **E1 training timing:** base 30.5 ms; TF32 −0.5%; mixed +27% (inference was +17%). No OOM; peak 7.2 GB at B = 64.
- Analysis change: `fig_h1` takes a `pass_type`, and the training versions are written as `fig3_h1_<prec>_training`.
  There is no training roofline, because the compulsory model is forward-only.
- LEARNING.md: new Phase 6c (training). The E0 optimizer sentence is corrected: Adam's kernels run near the roof
  but move ~2.6× the compulsory bytes. "Runs at about a quarter of the roof" mixed up those two numbers.
- **13:40, multi-GPU analysis.** Before, a second GPU's rows would have overwritten the 3090's rows with the same tag,
  and the ceilings file was chosen alphabetically. Now `run_analysis.py --gpu <slug>` filters by `gpu_name` before
  de-duplication and loads `results/roofline/<slug>.json`. Output: `results/figures/<slug>_<timestamp>/`.
  The 3090 rerun reproduces every existing number exactly; tests: `tests/test_analysis_gpu.py`.

### Phase 6 complete (14:46) — final figures `results/figures/rtx3090_20261207-144841/`

All 16 queue jobs exited 0 (queue total ≈ 11.4 h, 03:24–14:46). E1 training profile:
- the spectral path is 33% of base training kernel time;
- the contraction GEMM is ≤ 7.8% in every config;
- the optimizer is 3.8% (B = 64) to 37.7% (N = 64) of training kernel time;
- mixed precision's `layout_copy` is 33.6%.

`results/SUMMARY_rtx3090.md` is final; DRAFT removed. The GPU is free for the RTX 2070 swap.

