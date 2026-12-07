# LEARNING.md — what we measure, and how to read it

One section per phase, tied to our own numbers. Notation follows the proposal:
N = grid size, k = one-sided modes (`n_modes = 2k`), M = 2k(k+1) kept complex
modes per channel, C = channels, B = batch.

---

## Phase 0 — Environment and counter access

**What was measured.** Nothing about FNOs yet. We recorded *what machine and
software* every later number comes from (`results/env/<timestamp>_<gpu>/`).
This matters because the same PyTorch line (e.g. `torch.fft.rfft2`) can launch
different kernels on different GPUs or library versions. cuFFT and cuBLAS choose
kernels by architecture and size. So a result without its environment can't be
compared to anything.

**Hardware facts that later phases depend on (RTX 3090, from `env.json`):**

| Fact | Value | Where it shows up later |
|---|---|---|
| SMs (streaming multiprocessors) | 82 | Peak FP32 = 82 SMs × 128 FP32 lanes × 2 FLOP/FMA × clock. The FMA microbenchmark checks this (Phase 3). |
| L2 cache | 6,291,456 B = 6 MiB | The H2 threshold. Below ~6 MiB, a tensor written by one kernel can still be in L2 when the next kernel reads it. Above it, the data goes out to DRAM and comes back. |
| Memory | 24 GB GDDR6X | Decides which E1 configs (large B) can run out of memory (OOM). |
| Compute capability | 8.6 (Ampere, sm_86) | Has TF32 tensor cores. The RTX 2070 (7.5) has none. |

*Units:* the proposal's weight sizes are decimal MB (10⁶ B). The L2 is 6 MiB =
6.29 × 10⁶ B. E3's k=8 point (4.72 × 10⁶ B) is under L2 in either unit.

**Software facts that change results:**

- `torch.backends.cuda.matmul.allow_tf32 = False` by default, but
  `torch.backends.cudnn.allow_tf32 = True` by default. So a nominally "FP32" run
  can still use TF32 tensor cores in any cuDNN convolution. FP32 isn't really
  FP32 unless we set both flags. Every run sets both explicitly, and every result
  row records `tf32_matmul` and `tf32_cudnn`.
- Driver model **WDDM** (Windows Display Driver Model). Windows batches and
  schedules kernel launches itself, so each launch costs more and varies more
  than with Linux or TCC drivers. This mostly affects tiny kernels (a few µs)
  and matters when we compare the 3090 against the Linux clusters.

**Display noise.** The 3090 also drives three monitors (2560×1440) and the
desktop apps (browsers, VS Code). The Windows compositor uses GPU time and about
2 GB of VRAM, and at idle the GPU already showed 15% utilization. That doesn't
make timings wrong. It makes them *noisier*. How to read the effect: compare the
IQR (interquartile range: the spread of the middle 50% of samples) against the
median in every timing table. An IQR of a few % of the median is fine. A large
IQR, or rare outliers far above the median, points to interference.

**Performance counters.** Nsight Compute reads hardware counters built into the
SMs, the L2 slices, and the DRAM controllers. Examples: bytes read from DRAM
(`dram__bytes_read.sum`), bytes passing through L2 (`lts__t_bytes.sum`), and
FP32 instructions executed. Those counters are how we get Q^meas and
A_j = Q^meas/Q. Since 2019, NVIDIA drivers limit counter access to admins by
default (counters can leak information between processes). Non-admin `ncu`
runs therefore fail with `ERR_NVGPUCTRPERM` until the
"Allow access to the GPU performance counters to all users" setting is enabled.

---

## Phase 1 — What actually runs on the GPU in one spectral layer

**What was measured.** One forward pass of one FNO layer (N=128, k=16, C=64, B=4)
in Nsight Systems. Nsight Systems records every GPU kernel: its name, its
start/end time, and which NVTX range the CPU was in when it launched it. This
tells us *which kernels exist and how long each takes*. It says nothing yet about
*why* a kernel takes that long. Evidence: `results/phase1/*_kernels.csv`.

**How to read a kernel list.** A line from our FP32 trace:

```
10   66.40us contraction   1x1x544   op:einsum | ampere_cgemm_64x64_nn
```
- `66.40us`: GPU time of this one kernel.
- `1x1x544`: the grid, meaning 544 independent pieces of work. 544 = M, one small
  matrix product per kept Fourier mode. That is the "batched GEMM over modes".
- `op:einsum`: the torch call that launched it (our NVTX range).
- the name: who wrote the kernel and how it computes:
  - `ampere_cgemm_64x64`: cuBLAS, **c**omplex FP32, ordinary FP32 cores, 64×64 output tiles.
  - `cutlass_80_tensorop_c1688gemm`: **tensor cores** ("tensorop"), complex, TF32 MMA shape 16×8×8.
  - `wmma_tensorop_f16_s161616gemm`: tensor cores, FP16 inputs, FP32 ("s") accumulation.
  - `scudnn_128x128`: cuDNN FP32 on ordinary cores. `s1688gemm` is the TF32 tensor-core version.

**One layer is ~26 kernels, not 5.** In FP32 at this size the layer takes 955 µs.
The four cuFFT kernels (2 forward, 2 inverse) are only 176 µs of that. About
190 µs goes to bookkeeping kernels around the FFT that each read and write the
whole 17 MB spectrum: normalization scaling, two `fftshift` rolls, zero-filling
the output spectrum, and a copy of the spectrum before the inverse FFT (cuFFT's
complex-to-real transform overwrites its input). The compulsory model (Eq. 2)
counts none of these. They are what traffic amplification A_FFT will measure.

**The contraction is three steps** (this confirms the proposal's H2 assumption):
1. copy the weights into a mode-major layout: 17.8 MB read + 17.8 MB written (63 µs),
2. batched complex GEMM, which reads that copy (66 µs),
3. scatter the result into the zero-filled output spectrum (5 µs).
The weights never change during inference, but PyTorch redoes step 1 on every call.

**Executed vs. needed work: a counter you can check by hand.** The contraction
needs B·C²·M = 4·64²·544 = 8.9 M complex multiply-adds = 35.7 M real FMAs.
Nsight Compute counted **574.9 M** FFMA instructions in the FP32 GEMM, 16× more.
Why: each GEMM has only B = 4 rows, but cuBLAS computes 64-row tiles, so 60 of
every 64 rows are padding. So this kernel is **not** limited by DRAM, as the
proposal assumes. It moves only ~300 GB/s, a third of the 936 GB/s DRAM peak,
while the SMs are 60% busy. That kind of inference needs *both* numbers: the
FLOP count from the algorithm and the instruction count from the counters.

**DRAM write counters lag.** The L2 is write-back: a kernel's writes can sit
in L2 and reach DRAM only when a *later* kernel evicts them. The FP32 GEMM
"wrote" 3.4 MB to DRAM, but its output is only 1.1 MB. The rest is the previous
copy kernel's data being flushed. Per-kernel DRAM writes therefore need to be
summed over a whole component (or a whole layer) before they mean anything.

---

## Phase 2 — The measurement harness

**Three different clocks, three different questions.**

| Source | What it measures | Used for |
|---|---|---|
| CUDA events (`run_timing.py`) | GPU time from the first kernel of an iteration to the last, *including idle gaps* while the GPU waits for the CPU to launch the next kernel | end-to-end layer time, samples/s |
| Nsight Systems (`run_profile.py` step 1) | the start/end of *every kernel*; we sum them per component | per-component time T_j, runtime share s_j = T_j / Σ T |
| Nsight Compute (`run_profile.py` step 3) | hardware counters for each kernel, run in isolation at locked base clock | bytes moved (Q^meas), FLOPs executed, % of peak |

Σ (kernel durations) ≤ CUDA-event time. The difference is launch overhead. In
the smoke configuration (N=64, C=32, 4 layers, ~100 small kernels) the events
say 4.0 ms, but the kernels themselves only run a fraction of that. A WDDM
driver launches each kernel in roughly 20–40 µs of CPU time, so tiny layers are
**launch-bound**: the GPU spends most of its time waiting. That's why the proposal's
model (which only knows about bytes and FLOPs) is tested on kernel times, not
on end-to-end times. End-to-end time is still reported, because it's what a user
experiences.

Nsight Compute durations are *not* used as timings: by default ncu locks the GPU
to its base clock (1395 MHz on the 3090, vs ~1.9 GHz boost) so counter rates
are reproducible.

**Why Nsight Compute "replay mode" matters for this project.** The GPU can only
count a few metrics at a time, so ncu runs each kernel several times ("passes")
and collects a different group of counters each time. Two ways to do that:

- *kernel replay*: run the kernel, restore its memory, run it again, and so on.
  Fast. But from the second pass on, the L2 holds whatever the *previous pass of
  the same kernel* left behind, not what the *previous kernel* (its producer)
  left. That's exactly the producer→consumer reuse H2 is about.
- *application replay*: re-run the whole program once per pass. Each kernel
  sees the genuine cache state every time. Slow: every pass restarts Python.

We measured the difference (`results/phase2_replaytest/`). With large tensors
(17 MB > L2) the two agree within 0.5% on DRAM reads. With small tensors (the
E3 below-L2 points) kernel replay under-counts DRAM writes by 7–14% in total,
and the GEMM's DRAM reads changed from 1.38 MB to 1.18 MB. So we use
application replay for the **byte counters** (one pass, ~15 s) and kernel replay
only for **instruction counts and % of peak**, which don't depend on cache contents.
`--cache-control none` is on in both: by default ncu flushes the L2 before
every kernel, which would erase the very reuse we want to see.

**Reading one result row** (`results/smoke/example_row_inference_h1C.txt`: the
contraction, N=64, k=8, C=32, B=4, 4 layers, FP32, inference):

| Field | Value | Meaning |
|---|---|---|
| `t_us_median` / `t_us_iqr` | 54.5 / 0.19 µs | GPU time of all contraction kernels in one pass (4 layers), from nsys over 50 iterations. IQR is 0.35% of the median, so it's very stable. |
| `share_median` | 0.115 | s_c: 11.5% of the layer's kernel time |
| `F_comp` | 18.9 MFLOP | algorithm's FLOPs, 8BC²M × 4 layers (Eq. 3) |
| `flop_fp32_exec` | 154.5 MFLOP | FLOPs the GPU actually executed (FFMA×2 + FMUL + FADD). 8.2× F_comp: the `cgemm_32x32` tile is 32 rows tall, B is 4. |
| `Q_comp_proposal` | 5.9 MB | compulsory bytes 8MC(C+2B) × 4 (Eq. 3) |
| `dram_bytes` | 8.9 MB | measured DRAM read + write (ncu, application replay) |
| `A_proposal` | 1.51 | traffic amplification A_c = 8.9 / 5.9 |
| `l2_bytes` | 33.8 MB | bytes through L2: 3.8× the DRAM bytes, so most traffic is served from L2 |
| `I_comp_proposal` / `I_dram_meas` / `I_l2_meas` | 3.2 / 2.1 / 0.56 FLOP/B | the three intensities for the roofline plot: algorithmic, DRAM-measured, L2-measured |
| `ncu_..._pct_of_peak_..._tw` | SM 13.6%, DRAM 15.6%, L2 19.5% | Speed-of-Light: how busy each unit was (time-weighted over the component's kernels). Here nothing is near its ceiling. At this tiny size the kernels are too short to fill the GPU. |

**A_j can be below 1.** The compulsory model assumes every input comes from
DRAM. When the previous kernel (or previous layer) wrote a tensor that is still
in the 6 MiB L2, the next kernel reads it from L2, and the DRAM bytes come in
*below* the compulsory estimate. In the smoke run, the FFT had A = 0.64, and the
GEMM alone read only 0.28 MB from DRAM against 5.9 MB compulsory. A < 1 is
the cache working, not a measurement error.

---

## Phase 3 — Measured ceilings, and how to read a roofline

**What was measured.** The three "speed limits" of the RTX 3090
(`results/roofline/rtx3090.json`), each with a tiny kernel built to hit one limit and
nothing else:

| Ceiling | Kernel | Result | Datasheet |
|---|---|---|---|
| FP32 compute P | every thread runs 8 independent chains of `fma` (no memory traffic) | 37.8 TFLOP/s | 35.6 |
| DRAM bandwidth β | every thread streams through a 0.1–2 GB buffer once | 886 GB/s | 936 |
| L2 bandwidth | same, but the buffer (≤ 4.8 MiB) fits in the 6 MiB L2 and is re-read many times | 2,536 GB/s | not published |

Measured values differ from the datasheet. The card boosts above its rated clock (more
FLOP/s), and DRAM never delivers its theoretical peak (~95% is typical).

**The ridge point R = P/β = 37.8e12 / 886e9 = 42.6 FLOP/byte.** A kernel that does
fewer than 42.6 FLOPs per DRAM byte can't keep the FP32 units busy: it's
*memory-bound*, and its fastest possible time is bytes/β. Our components sit far below
R (I_c ≈ 3.8, I_FFT ≈ 4–5 in E2), so the proposal's model treats them all as
memory-bound.

**How to read the hierarchical roofline (Fig. 2).**
- x-axis: intensity = FLOPs ÷ bytes. y-axis: achieved FLOP/s = F_j / T_j. Both log scale.
- The solid line is the DRAM roof: it rises with slope 1 (FLOP/s = β · I) until it
  meets the flat compute roof at x = R. The dashed line is the L2 roof (2.9× higher).
- Each component appears **twice at the same height**: a filled dot at its DRAM
  intensity F/Q_DRAM and a hollow dot at its L2 intensity F/Q_L2. Since L2 bytes ≥ DRAM
  bytes, the hollow dot is always at or left of the filled one.
- **Read the gap to each roof.** If the filled dot sits right under the DRAM roof, the
  component is DRAM-bandwidth-bound. If the hollow dot sits under the L2 roof and the
  filled dot is far below the DRAM roof, it's L2-bound (data comes from cache).
  If both dots are far below both roofs, neither memory limits it. Look for a
  compute limit (here: the GEMM's executed FLOPs are 8–16× the algorithmic FLOPs, so it
  hits the compute roof on *executed* work) or for latency/launch overhead.
- Filled and hollow dots far apart (DRAM bytes ≪ L2 bytes) means the working set
  fits and is reused in L2. Dots close together means L2 is just a pass-through and
  every byte goes to DRAM.

**A benchmark pitfall we hit.** With more thread blocks than the GPU can hold at once
(here > 492), the blocks run in two waves. Each wave touches only half the buffer, so
a 12 MiB buffer looked like it "fit" in a 6 MiB L2. Nsight Compute showed the truth:
4.8% L2 hit rate at 12 MiB with a single wave. Effective cache capacity depends
on the access pattern *in time*, not only on the byte count. The same idea comes back in H2.

## Phase 6a — E2 and H1: reading a log-log ratio plot (our numbers)

**What H1 predicts.** For one layer, the FFTs move Q_FFT = 16BCN² bytes and the
contraction moves Q_c ≈ 8MC(C+2B) bytes (mostly weights). If both are memory-bound,
time ∝ bytes, so T_FFT / T_c ∝ N² / (something that does not depend on N).
On log-log axes this is a straight line with **slope 2**. It crosses 1 at
N\*² = M(C+2B)/(2B). Two things can be tested separately:
1. **The slope** tests the *mechanism*: is T_FFT really ∝ N² and T_c really N-independent?
2. **The crossing point N\*** tests the *constant*: are both components equally
   efficient relative to their compulsory bytes?

**What we got (Fig. 3, FP32).** Slopes of 1.96 for every k. So the mechanism is
right: the FFT is DRAM-bound (825 GB/s ≈ 93% of the measured 886 GB/s), and T_c
stays at 8.31 / 8.32 / 8.40 ms for N = 64 / 128 / 256 at k = 32. But N\* is 1.4–1.5×
higher than predicted. A line with the right slope but shifted up or down means a
**constant factor** is off: one component does more work per compulsory byte
than the model assumes.

**Finding the constant: traffic amplification A = Q_measured / Q_compulsory.**
- FFT: A ≈ 3.0. cuFFT itself is close to ideal, but the norm scale, the copy of the
  c2r input, and the two fftshift rolls each re-read the spectrum.
- Contraction (everything inside the call): A ≈ 3.0. The GEMM alone has A ≈ 1.0 and runs
  at 739 GB/s. The extra traffic comes from `torch.einsum` permuting the weight tensor
  into GEMM layout before every call. That permute is 6.7 of the 8.3 ms at k = 32.

Both A's are ≈ 3, which you might expect to cancel in the ratio. They don't, because
the permute copy runs at only 345 GB/s while the FFT runs at 825 GB/s.
Time = bytes / bandwidth, and the *achieved bandwidth* differs. If T_c is restricted to
the GEMM kernel alone, N\* ends up within 0.74–1.09× of the prediction.

**Mixed precision is a lesson in "fewer bytes ≠ faster".** The proposal expected
half-precision weights to halve Q_c, lowering N\* by √2. Instead N\* went *up* (266 → 469
at k = 32), because:
- The weights stay complex64 in memory and are cast to half on every call (1.96 ms,
  moving 1.66 GB at 848 GB/s: an efficient kernel, but pure overhead).
- The half weights are then permuted as separate 2-byte scalars. A 32-byte L2 sector
  serves only a few useful bytes per access, so L2 traffic is 9.47 GB against 1.16 GB of
  DRAM traffic (8×), and the kernel reaches only 67 GB/s. This one kernel costs
  17 ms of the 20 ms contraction.
- The tensor-core GEMM *is* 2.2× faster than FP32 (724 vs 1605 µs). The speedup
  the proposal expected exists, but it is buried under the data movement around it.

**The general rule:** a roofline model gives the bytes a computation *must* move. The
implementation decides how many bytes it *does* move (A) and how fast (the achieved
fraction of the roof). Every gap between our N\* and the proposal's N\* can be traced
to one of those two numbers on a specific kernel.

## Phase 6b — E3 and H2: when a cache "works" (our numbers)

**The idea behind H2.** Before every call, PyTorch writes a permuted copy of the weights
(8C²M bytes). The very next kernel, the GEMM, reads that copy. If the copy fits in the
6 MiB L2, the GEMM can read it from L2 and DRAM never sees those bytes again. If it
doesn't fit, the early parts of the copy are evicted before the GEMM gets to them,
so the GEMM reads everything from DRAM.

**How to see it: amplification below 1.** A = DRAM bytes / compulsory bytes. The
compulsory count assumes every weight byte comes from DRAM once. So A < 1 is not an
error. It means part of the data arrived from cache instead:

| weights per layer | fraction of L2 | GEMM A |
|---|---|---|
| 1.2 MB (C=32, k=8) | 19% | 0.19 |
| 4.7 MB (C=64, k=8) | 75% | 0.69 |
| 17.8 MB (C=64, k=16) | 280% | 1.12 |
| 69 MB (C=64, k=32) | 1100% | 1.03 |

Note the 4.7 MB row: it "fits", yet DRAM still delivered 69% of the compulsory bytes.
The weights are 89% of those bytes here (C/(C+2B) = 64/72), so roughly two-thirds of the
weight copy was evicted before the GEMM read it. The L2 is
not a perfect fully-associative 6 MiB box: it maps addresses to sets by hashing, its
replacement policy is not strict LRU, and it holds other data (activations, the
spectrum) at the same time. Usable
capacity for one tensor is noticeably less than the nominal size.

**Why the whole contraction only drops from 3.0 to 2.0.** The permute copy reads the
original weights. Those were last touched one full forward pass ago, so they always
come from DRAM. Its writes also reach DRAM eventually, because the L2 is write-back:
a dirty line is written out when evicted, even if the GEMM already read it. So the
cache saves only one of the three weight-sized transfers.

**Why the time doesn't show a knee.** Bytes are not the whole story when the work is
tiny. At C=32, k=8 the GEMM moves ~1 MB per layer in 6 µs. Kernel launch overhead
and the GPU ramping up are of the same order. CUDA events measure 3.99 ms per forward
pass while the kernels themselves add up to only 1.74 ms: the GPU is idle more than
half the time, waiting on Python to launch the next kernel. A cache effect that saves
microseconds is invisible next to that.

## Phase 4 — E0: reading a profiler "top 10" (and a trap we fell into)

**What a top-10 list is.** PyTorch Profiler records every GPU kernel. We add up the time per
kernel *name* over 5 training steps and sort. Tu et al.'s Fig. 9 is such a list. It shows
where time goes, but not *why*. To get the why, link each kernel back to the Python/ATen
operator that launched it. The Chrome trace connects them through a `correlation` id: kernel
→ `cudaLaunchKernel` call → the enclosing `aten::` ops on that CPU thread.
That is how we learned the #1 mixed-precision kernel comes from `ViewAsRealBackward0 > contiguous`.

**The trap.** The first version of our E0 script listed `Optimizer.step#AdamW.step` as the
#1 "kernel" (20.7%). It isn't a kernel. The profiler draws a *span* on the GPU timeline
covering all kernels launched inside `optimizer.step()`. Counting it alongside those kernels
counts the same 10.4 ms twice. The fix: count only trace events whose category is
`kernel`, `gpu_memcpy` or `gpu_memset`. Rule of thumb: **if the shares of a breakdown can
add up to more than 100%, something overlaps.**

**What the list tells us here (dense FP32, 39.9 ms GPU time per step):**
- No single kernel dominates: #1 is 11%. Training an FNO is a long tail of memory-bound
  elementwise kernels (adds, muls, copies, conj, GELU backward), not one big GEMM.
- The complex GEMMs of the spectral contraction are only 3.5%. Most of the cost of the
  spectral layer is *moving* complex tensors (permute copies, rolls, conj copies), not
  multiplying them.
- The optimizer is 26% of GPU time: AdamW reads and writes the parameters, the gradient
  and two moment buffers, all complex, for 34.6M spectral weights on every step. That is
  pure memory traffic, roughly 34.6M × 8 B × ~7 passes ≈ 2 GB per step.
  At 886 GB/s that would take ~2.4 ms, but we measure 10.4 ms. The optimizer runs as a
  chain of separate complex elementwise kernels (`add_`, `mul_`, `addcmul_`, `conj`, `div`),
  each re-reading the same tensors, so it takes about 4× the time its *compulsory* bytes would need.
  (Correction, 11:55: an earlier version said "runs at about a quarter of the memory roof". That mixes
  two numbers. The E2 training profile measured Adam's DRAM bytes directly. Its kernels run at 92% of
  the roof but move 2.6× the compulsory bytes; see Phase 6c. E0 has no ncu byte counts, so we can't say
  which of the two explains neuralop's AdamW, but amplification is the likely candidate.)

**Addendum (15:10): reproducing a profile means reproducing its *configuration*.** Our first E0 runs used today's
library defaults, and complex GEMMs were 3.5% of GPU time, nowhere near Tu et al.'s ~32%. Their paper says only "default
hyperparameters", so we rebuilt the *2023* defaults (`--preset tu2023`): 24×24 modes, batch 16, CP rank 1.0,
`implementation='reconstructed'`. That gave three cgemm kernels at 32.6% of the top 10, against their 32.2%. Three lessons:
- **Kernel names are evidence.** Fig. 9 shows `vector_2d_fft<128u,128u,…>`, cuFFT's kernel for a length-128 transform.
  The 2023 config pads the grid to 148 points, which cuFFT runs as `prime_fft_factor<37>` (148 = 4 × 37). So their
  profiled run had no padding. We could only tell from the kernel name.
- **Ask "which op launched this kernel?" before "what is this kernel?".** The cgemms come from `aten::mm` outside the einsum. That is
  rebuilding the full weight tensor from its CP factors (one big GEMM per layer, plus two in backward), not the
  spectral contraction. A "GEMM-heavy FNO" profile can be a *factorization* cost, not a *spectral* cost.
- **Check the denominator.** Fig. 9 is a pie of the top 10 kernels. Comparing it with a share of *all* kernels (what I first did
  for CP rank 0.1: 33.2%) is comparing different things. Like for like, that run is 40.6%.

## Phase 6c — Training: what changes when you add backward and the optimizer (our numbers)

**What a training step is.** Forward, then backward (roughly two more GEMMs per forward GEMM, and an
FFT for every FFT), then the optimizer step. We time all three together with CUDA events and
profile them with the same component classifier, so `h1:FFT` and `h1:C` now include their backward
kernels. A new component appears: `optimizer` (everything inside `opt.step()`).

**H1 survives the backward pass (Fig. 3 training).** If backward multiplies both T_FFT and T_c by
about the same factor, the ratio and N\* stay put. Measured: slopes 2.03–2.05 (FP32) and
FP32 N\* = 58 / 129 / 225 against predicted 49 / 96 / 189, so 1.2–1.3× (inference was 1.24–1.48×).
Mixed precision again *raises* N\* (×1.12 / 1.05 / 1.53) instead of lowering it (×0.707).

**The optimizer is a cost with its own scaling law.** Adam touches every parameter once per step,
however big the grid is, so its time depends on the *number of weights*, not on N:

| k (C = 128) | spectral weights | Adam time | DRAM bytes | achieved BW |
|---|---|---|---|---|
| 8 | 4 × 18.9 MB | 1.69 ms | 1.36 GB | 803 GB/s |
| 16 | 4 × 71.3 MB | 6.30 ms | 5.14 GB | 816 GB/s |
| 32 | 4 × 277 MB | 24.3 ms | 19.9 GB | 819 GB/s |

(N = 128 FP32; identical at N = 64/256 and in mixed precision, because Adam updates the FP32 master weights.)

How to read this table with two numbers from the earlier phases:
- **Achieved bandwidth** 819 GB/s = 92% of the measured 886 GB/s. The kernels are as fast as the
  memory allows. Nothing is "slow" in the roofline sense.
- **Traffic amplification** = 19.9 GB / 1.107 GB = 18 bytes moved per weight byte. The floor is 7: read
  the parameter, its gradient and the two moment buffers, then write back the parameter and the two moments.
  PyTorch's default Adam is a chain of multi-tensor elementwise kernels (`_foreach_mul_`, `_foreach_addcmul_`,
  `_foreach_sqrt`, …). Each re-reads its inputs, so A ≈ 2.6.

So **time = bytes / bandwidth** with the bandwidth near its ceiling and the bytes 2.6× too high.
A fused single-kernel Adam would move the floor amount (in principle ~2.6× faster). We do not change it,
because the study measures the library as shipped, but it is the reason the optimizer is 46.5% of the
step at N = 64, k = 32. In Fig. 1 (training) this shows up as the red band shrinking left to right
within each k group: constant milliseconds divided by a growing total.

**E1 timing in training** (base 30.5 ms): TF32 is −0.5% (nothing to gain; the GEMM was never the limit),
mixed is **+27%**, worse than in inference (+17%). The cast-and-permute of the weights now happens in the
forward pass and again for the weight gradient in backward. In E2 at N = 128, k = 32 the mixed `layout_copy` component
is 56.2 ms of a 105 ms step, at 217 GB/s.
