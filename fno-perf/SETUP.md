# SETUP.md — reproducing the experimental setup

Everything you need to download, install, and configure before running any
experiment, on the local Windows machines (RTX 3090 / RTX 2070) and on the Linux
clusters (A100 on NCSA Delta, H100 on PSC Bridges-2).

**This file is kept up to date.** Each phase that adds a requirement adds it here
and logs it in the changelog at the bottom.

---

## 1. Hardware / OS

| Item | Local (reference machine) | Clusters |
|---|---|---|
| GPU | RTX 3090 (sm_86, 24 GB, 6 MiB L2); RTX 2070 (sm_75) | A100 40 GB (Delta), H100 80 GB (Bridges-2) |
| CPU / RAM | i9-10900K, 48 GB | n/a |
| OS / driver model | Windows 11, **WDDM** | Linux |
| NVIDIA driver | 621.24 (must support CUDA ≥ 12.6) | check with `nvidia-smi`: must support CUDA ≥ 12.6 |

## 2. Python environment (identical on all platforms)

Pinned: Python 3.11, PyTorch 2.14.1 (CUDA 12.6 build), neuraloperator 2.0.0.
The full package list is in `results/env/requirements-lock.txt`.

```bash
conda create -n fno-hpc python=3.11 -y
conda activate fno-hpc
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install neuraloperator==2.0.0
# exact versions of everything else (skip the pip/setuptools/wheel lines; they are tooling):
grep -v -E "^(pip|setuptools|wheel)[ =@]" results/env/requirements-lock.txt > /tmp/req.txt
pip install -r /tmp/req.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

The PyTorch wheel bundles cuFFT, cuBLAS, cuDNN, and CUPTI. You do **not** need
a CUDA Toolkit to run the experiments.

Not installed, on purpose: `pandas` (the code uses the `csv` module).

## 3. Profiling tools

| Tool | Version used (3090) | Windows | Linux clusters |
|---|---|---|---|
| Nsight Compute (`ncu`) | **2026.4.0** | `winget install --id Nvidia.Nsight.Compute -e` (admin terminal) | Prefer the same 2026.4 release. The `.run` installer from developer.nvidia.com installs into `$HOME` without root. Otherwise use the cluster module and record its version. |
| Nsight Systems (`nsys`) | **2026.6.1** | Installer from developer.nvidia.com/nsight-systems (not in winget) | Same as above |
| CUDA Toolkit (`nvcc`) | not installed | Optional: `winget install --id Nvidia.CUDA` (Custom install). Only needed if Phase 3 uses compiled microbenchmarks. | Use the module |

The code finds the tools on `PATH`, in the default install directories, or through
the environment variables `NSYS=/path/to/nsys` and `NCU=/path/to/ncu`.
On Windows it calls `ncu.exe` directly (`...\Nsight Compute 2026.4.0\target\windows-desktop-win7-x64\ncu.exe`).
The `ncu.bat` wrapper breaks on paths that contain spaces.

The direct download links for Nsight Compute (`.../secure/...`) need a signed-in
NVIDIA Developer account. winget doesn't.

## 4. GPU performance-counter access (required for `ncu`)

- **Windows** (needs admin once): NVIDIA Control Panel → Desktop → *Enable
  Developer Settings* → Developer → *Manage GPU Performance Counters* →
  **"Allow access to the GPU performance counters to all users"**.
- **Delta**: request the `perf,nvperf` constraint in the job (`--constraint=perf,nvperf`).
- **Bridges-2**: TODO, confirm counter access with PSC.
- **Check:** a non-admin `ncu --metrics dram__bytes_read.sum <app>` must print values,
  not `ERR_NVGPUCTRPERM`.

## 5. Reducing timing noise (local Windows machines)

The local GPUs also drive the displays. Before **timing** runs:

1. Close browsers and other GPU-accelerated apps. Minimize VS Code and the Claude app.
2. Turn off the NVIDIA App in-game overlay.
3. Set the Windows power plan to **High performance**.
4. Leave the screen static (no mouse movement, no video).
5. Best option, if available: enable the iGPU in the BIOS and plug the monitors into the motherboard.

Counter measurements (`ncu`) are much less sensitive to this than timings.

## 6. Datasets (E0 only)

Navier–Stokes 128×128, Re = 500 (the dataset Tu et al. used), from the official
neuraloperator Zenodo record **12825163**, file `nsforcing_128.tgz` (1.45 GB,
md5 `70a389207ac93935d5ff3d4289d43581`). Zenodo was slow (~250 KB/s here).

```bash
mkdir -p /e/data/navier_stokes && cd /e/data/navier_stokes      # any directory outside the repo
curl -L -o nsforcing_128.tgz "https://zenodo.org/records/12825163/files/nsforcing_128.tgz?download=1"
md5sum nsforcing_128.tgz        # must match the md5 above
tar -xzf nsforcing_128.tgz nsforcing_train_128.pt nsforcing_test_128.pt   # skips the macOS ._ files
```

Expected contents: `nsforcing_train_128.pt` (1,310,720,935 B, 10,000 samples) and
`nsforcing_test_128.pt` (262,144,935 B; dict with `x`, `y`, each 2000×128×128 float32).
GNU tar prints harmless "unknown extended header keyword LIBARCHIVE.xattr…" warnings.

Then pass `--data-root` to `scripts/run_e0.py` (or set `FNO_NS_DATA`). The script
forces `torch.load(weights_only=True)` behaviour, so the files are loaded as plain
tensors only. E1–E4 use synthetic inputs and need no data.

## 7. Verify the setup

```bash
cd fno-perf
python scripts/capture_env.py   # GPU, driver, versions, tool paths -> results/env/<timestamp>_<gpu>/
python -m pytest -q tests       # 12 tests: compulsory model reproduces proposal Tables 2 and 3
python scripts/run_timing.py  --config configs/smoke.yaml            # ~30 s
python scripts/run_profile.py --config configs/smoke.yaml --check-nvtx   # ~17 min on the 3090
```

`capture_env.py` must report `nsys` and `ncu` paths (not `NOT FOUND`). The smoke
profile must print `rule-3 kernel-list check: identical` for both passes.

## 8. Running long jobs where you can see them (Windows)

```powershell
pwsh -File scripts/run_visible.ps1 -Name e2_fp32_inf -Command "scripts/run_profile.py --config configs/e2.yaml --pass inference --precision fp32"
```

This opens a separate PowerShell window titled `fno-perf: <name>` that streams progress,
and also logs everything to `results/logs/<timestamp>_<name>.log`. The log ends with
`DONE (exit N)`. Set `FNO_PYTHON` if the env's Python isn't at
`~/miniconda3/envs/fno-hpc/python.exe`. Needs PowerShell 7 (`pwsh`).

## 9. Roofline ceilings (Phase 3)

`python scripts/run_roofline.py` needs nothing beyond the Python env: it compiles its
microbenchmarks with NVRTC from the PyTorch wheel and launches them via the driver's
CUDA API. On Linux it looks for `libnvrtc.so` (system or the `nvidia-cuda-nvrtc` wheel).

## 10. Not available on the 3090 machine

- WSL2: not installed (`wsl --install` would add it; needs admin and a reboot).
- CUDA Toolkit / `nvcc`: not installed. The only `cl.exe` on PATH is Visual C++ 7
  from an unrelated project and can't build CUDA code.

---

## Changelog

- **2026-12-07**: Created. Env pinned; Nsight Compute 2026.4.0 (winget) and Nsight
  Systems 2026.6.1 installed on the 3090 machine; counter access for all users
  enabled and verified with a non-admin `ncu` run. Noted `ncu.bat` path issue.
- **2026-12-07 (Phase 2)**: Added verification commands (pytest, smoke timing/profile),
  the visible-window runner `scripts/run_visible.ps1`, and notes on WSL2/nvcc being absent.
  Nsight Compute 2026.x writes `.ncu-repz` (compressed) reports; the scripts handle both.
- **2026-12-07 (Phases 3–4)**: roofline microbenchmarks (no install), NS dataset download
  steps (Zenodo 12825163), queue runner `scripts/run_queue.py`.
- **2026-12-07 05:10**: NS 128 dataset downloaded to `E:/data/navier_stokes`, md5 verified,
  extracted; E0 jobs added to `queues/rtx3090_phase6.txt` with `--data-root E:/data/navier_stokes`.
- **2026-12-07 11:55**: No setup changes. E2 training done; analysis now also writes the training H1
  figures (`fig3_h1_<prec>_training`). Nothing new to install.
- **2026-12-07 13:40**: Multi-GPU analysis. `run_analysis.py --gpu <slug>` selects one GPU's rows and its
  `results/roofline/<slug>.json`; figures now go to `results/figures/<slug>_<timestamp>/`. For a new card
  (e.g. the RTX 2070 in this PC): power off and swap, run `scripts/capture_env.py` and `scripts/run_roofline.py`, then copy the queue
  file and run it. No reinstall is needed for Turing (same driver; PyTorch cu126 includes sm_75).
- **2026-12-07 15:15**: 3090 complete. Ready-made 2070 queue: `queues/rtx2070_phase6.txt` (captures the environment and measures the
  ceilings itself). After the swap: `pwsh -File scripts/run_visible.ps1 -Name rtx2070 -Command "scripts/run_queue.py queues/rtx2070_phase6.txt"`.
