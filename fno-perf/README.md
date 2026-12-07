# fno-perf — cross-architecture performance characterization of FNO spectral layers

Implements the measurement plan in `../hpcRevisedProposal.pdf` (experiments E0–E4,
cost model Eqs. 1–7). The same commands run on Windows (RTX 3090 / 2070) and
on Linux clusters (A100 on Delta, H100 on Bridges-2).

> Status and checkpoint reports: see [CHECKPOINTS.md](CHECKPOINTS.md). Explanations of every metric: [LEARNING.md](LEARNING.md).

## Requirements

**Full install and configuration steps: [SETUP.md](SETUP.md)** (kept up to date). Summary:

- Python env: Python 3.11, PyTorch 2.14.1 (CUDA 12.6 build), neuraloperator 2.0.0,
  numpy, scipy, matplotlib, PyYAML, h5py, pytest. Exact list: `results/env/requirements-lock.txt`.
- Nsight Systems (`nsys`) and Nsight Compute (`ncu`). They are found on `PATH`, in the
  default install directories, or through the `NSYS` / `NCU` environment variables.
- GPU performance-counter access for your user (SETUP.md §4).

All commands below run from the `fno-perf/` directory with the env's Python
(`conda activate fno-hpc`, or call `.../envs/fno-hpc/python.exe` directly).

## 0. Record the environment (once per machine/session)

```
python scripts/capture_env.py
python -m pytest -q tests          # compulsory model reproduces proposal Tables 2 & 3
```

`capture_env.py` writes `results/env/<timestamp>_<gpu>/` (nvidia-smi, `nvidia-smi -q`,
`env.json`, pip freeze, conda list). On the first run it also writes
`results/env/requirements-lock.txt`. Nothing is overwritten.

## 1. Run an experiment

Each experiment is one YAML in `configs/` (`e0`–`e4`, plus `smoke` for a harness check).
Timing and profiling are **separate runs**, so profiler overhead never touches the timings.

```
# timing: CUDA events, 5 repeats x (10 warm-up + 50 timed) iterations
python scripts/run_timing.py  --config configs/e2.yaml --pass inference --precision fp32

# profiling: nsys (per-component GPU time over 50 iterations) + ncu (counters, 1 iteration)
python scripts/run_profile.py --config configs/e2.yaml --pass inference --precision fp32
```

Useful flags (both scripts): `--pass {inference,training}`, `--precision {fp32,tf32,mixed}`,
`--only N=128 k=16` (filter to matching configurations). `run_profile.py` also takes
`--check-nvtx` (confirm NVTX instrumentation launches the same kernels) and `--skip-ncu`.
TF32 runs are skipped automatically on GPUs without TF32 (RTX 2070).

Outputs (append-only):

| File | Content |
|---|---|
| `results/<exp>/timing.csv` | one row per (config, pass): median/IQR layer time, drift, samples/s, peak memory, all metadata |
| `results/<exp>/components.csv` | one row per (config, pass, component): nsys time median/IQR, runtime share, ncu DRAM/L2 bytes, FLOPs, compulsory F/Q, A_j, intensities |
| `results/<exp>/raw/<timestamp>_<tag>*` | `.nsys-rep`, `.sqlite`, `.ncu-repz`, raw ncu CSVs, per-kernel map, command log |

OOM configurations are recorded as rows with `status=OOM`, not shrunk.

## 2. Measured roofline ceilings (once per GPU)

```
python scripts/run_roofline.py      # -> results/roofline/<gpu>.json (+ sweep CSV), ~2 min
```

NVRTC microbenchmarks: FP32 FMA peak, DRAM and L2 streaming bandwidth, ridge point.
No CUDA toolkit is needed; on Linux the same script works (ERT can be used there instead).

## 3. E0: reproduce Tu et al. (needs the Navier-Stokes dataset, see SETUP.md §6)

```
# headline: Tu et al.'s own configuration (neuraloperator 0.3.0 defaults, CP rank 1.0 'reconstructed', no padding as in Fig. 9)
python scripts/run_e0.py --preset tu2023 --factorization cp --domain-padding 0 --data-root <dir with nsforcing_*_128.pt>
python scripts/run_e0.py --preset tu2023 --domain-padding 0 --data-root <dir>      # dense control
# the library today (2.0.0 FNO_Medium2d) and the CP rank 0.1 supplementary row
python scripts/run_e0.py --precision fp32  --data-root <dir>
python scripts/run_e0.py --precision mixed --data-root <dir>
python scripts/run_e0.py --precision fp32  --factorization cp --rank 0.1 --data-root <dir>
```

Output: `results/e0/top10_v2.csv` (+ the full ranked kernel table `*_top_kernels_v2.csv` and a Chrome
trace per run). `top10.csv` is the superseded v1 table (it counted a profiler annotation as a kernel).
With the 2.0.0 default `implementation='factorized'`, CP at rank 1.0 OOMs on a 24 GB GPU (CP rank ≈ 38k); the tu2023 preset
uses 'reconstructed', which fits. A new E0 row schema goes to a timestamped `top10_v2_<ts>.csv` sibling.

## 4. Everything for one GPU, unattended

```
python scripts/run_queue.py queues/rtx3090_phase6.txt
# Windows, in its own visible window with a log under results/logs/:
pwsh -File scripts/run_visible.ps1 -Name phase6 -Command "scripts/run_queue.py queues/rtx3090_phase6.txt"
```

A queue file is a list of the commands above (one per line). It is resumable:
finished jobs are recorded in `<queue>.done`. For another GPU copy `queues/rtx2070_phase6.txt` (it starts with
`capture_env` and `run_roofline`, then the same jobs) and change `--data-root`.
Several GPUs can share one `results/` folder: every row records `gpu_name`, and the analysis
selects one GPU with `--gpu` (its slug, e.g. `rtx3090`, the same name as `results/roofline/<gpu>.json`).
Run `scripts/run_roofline.py` on each GPU before its queue.
On a Linux cluster, run the same `python scripts/...` lines inside a batch job
(Delta: `--constraint=perf,nvperf` for counter access).

## 5. Analysis and figures

```
python scripts/run_analysis.py                 # -> results/figures/<gpu>_<timestamp>/ (PNG + PDF + CSV per figure)
python scripts/run_analysis.py --list-gpus     # GPUs that have results in results/
python scripts/run_analysis.py --gpu rtx2070   # required once results/ holds more than one GPU
```

One-time corrections, already applied to the 3090 data. They are only needed for data
profiled before 2026-12-07 06:50; later runs are correct as written:

```
python scripts/fix_tensor_ops.py                       # tensor-op counts -> results/<exp>/tensor_ops_v2.csv
python scripts/reaggregate_e0.py results/e0/raw/*_trace.json   # E0 v1 -> v2 tables
```

Fig. 1 runtime share (per experiment, pass, precision), Fig. 2 hierarchical roofline (inference only:
the compulsory F/Q model is defined for the forward pass), Fig. 3 H1 (T_FFT/T_c vs N, fitted slope and N*;
`fig3_h1_<prec>` for inference, `fig3_h1_<prec>_training` for training), Fig. 4 H2 (A_c vs weight size),
plus `component_metrics.csv` and `h1_nstar_table.csv` (all fits, both passes). Write-up: `results/SUMMARY_rtx3090.md`.

## Layout

```
configs/      one YAML per experiment (E0..E4, smoke)
fnoperf/      library: env, model, instrument, timing, compulsory, collect, experiments, analysis
scripts/      entry points: capture_env, run_timing, run_profile, run_roofline, run_e0,
              run_analysis, run_queue, run_visible.ps1; trace_layer (used by run_profile);
              fix_tensor_ops, reaggregate_e0 (one-time corrections)
queues/       job lists for run_queue.py
tests/        unit tests (compulsory model vs proposal tables; ncu CSV parsing; per-GPU analysis selection)
results/      env/ e0/ e1/ e2/ e3/ e4/ roofline/ figures/   (append-only)
```
