"""Environment capture and per-row metadata.

Two uses:
  * capture_env(outdir): snapshot nvidia-smi, versions, package list, tool
    availability into a new timestamped directory (never overwrites).
  * row_metadata(): the dict of fields stamped onto every result row
    (GPU name, driver, CUDA/PyTorch/neuraloperator versions, TF32 flags...).

Portable: works on Windows and Linux; nvidia-smi and Nsight tools are looked
up on PATH, in standard install locations, or via the NSYS / NCU env vars.
"""
from __future__ import annotations

import datetime as _dt
import glob
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from functools import lru_cache
from pathlib import Path


def gpu_slug(name: str) -> str:
    """'NVIDIA GeForce RTX 3090' -> 'rtx3090'. Names results/roofline/<slug>.json and the analysis --gpu filter."""
    s = (name or "").lower().replace("nvidia", "").replace("geforce", "")
    return re.sub(r"[^a-z0-9]+", "", s) or "gpu"


def timestamp() -> str:
    """Filesystem-safe local timestamp, second resolution, sortable."""
    return _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


def _run(cmd: list[str], timeout: int = 60) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (out.stdout or "") + (("\n[stderr]\n" + out.stderr) if out.stderr.strip() else "")
    except FileNotFoundError:
        return f"[not found] {cmd[0]}"
    except Exception as ex:  # pragma: no cover - diagnostic path
        return f"[error] {cmd!r}: {ex!r}"


# --------------------------------------------------------------------------
# Tool discovery (nsys / ncu). Env vars win, then PATH, then install dirs.
# --------------------------------------------------------------------------
_TOOL_GLOBS = {
    "nsys": [
        r"C:\Program Files\NVIDIA Corporation\Nsight Systems *\target-windows-x64\nsys.exe",
        "/opt/nvidia/nsight-systems/*/bin/nsys",
        "/usr/local/cuda*/bin/nsys",
    ],
    "ncu": [
        # ncu.exe directly: the ncu.bat wrapper mis-parses paths containing spaces.
        r"C:\Program Files\NVIDIA Corporation\Nsight Compute *\target\windows-desktop-win7-x64\ncu.exe",
        "/opt/nvidia/nsight-compute/*/ncu",
        "/usr/local/cuda*/bin/ncu",
    ],
}


def find_tool(name: str) -> str | None:
    env = os.environ.get(name.upper())
    if env and Path(env).exists():
        return env
    p = shutil.which(name)
    if p:
        return p
    for pat in _TOOL_GLOBS.get(name, []):  # patterns in priority order
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[-1]  # newest version sorts last
    return None


def tool_versions() -> dict:
    out = {}
    for name in ("nsys", "ncu", "nvcc"):
        path = find_tool(name)
        out[name] = {"path": path, "version": _run([path, "--version"]).strip() if path else None}
    return out


# --------------------------------------------------------------------------
# GPU / software metadata
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _smi_fields(uuid: str | None) -> dict:
    fields = ["uuid", "name", "driver_version", "pci.bus_id", "display_active",
              "driver_model.current", "memory.total", "clocks.max.sm",
              "clocks.max.memory", "power.limit", "vbios_version"]
    raw = _run(["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"])
    rows = [[c.strip() for c in line.split(",")] for line in raw.splitlines()
            if line.strip() and not line.startswith("[")]
    rows = [r for r in rows if len(r) == len(fields)]
    if not rows:
        return {}
    pick = rows[0]
    if uuid:
        for r in rows:
            if uuid.lower() in r[0].lower():
                pick = r
                break
    return dict(zip(fields, pick))


@lru_cache(maxsize=None)
def static_metadata(device: int = 0) -> dict:
    """Things that do not change during a process: hardware + versions."""
    import torch

    rel = platform.release()
    if platform.system() == "Windows":
        try:  # Python reports Windows 11 as release "10"; build >= 22000 is Windows 11
            if int(platform.version().split(".")[2]) >= 22000:
                rel = "11"
        except (IndexError, ValueError):
            pass
    md: dict = {
        "hostname": socket.gethostname(),
        "os": f"{platform.system()} {rel} ({platform.version()})",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    try:
        import neuralop
        md["neuraloperator"] = getattr(neuralop, "__version__", "unknown")
    except Exception as ex:  # pragma: no cover
        md["neuraloperator"] = f"import failed: {ex!r}"

    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(device)
        uuid = str(getattr(p, "uuid", "") or "")
        smi = _smi_fields(("GPU-" + uuid) if uuid and not uuid.startswith("GPU-") else uuid or None)
        md.update({
            "gpu_name": p.name,
            "gpu_cc": f"{p.major}.{p.minor}",
            "gpu_sms": p.multi_processor_count,
            "gpu_mem_bytes": p.total_memory,
            "gpu_l2_bytes": getattr(p, "L2_cache_size", None),
            "gpu_uuid": smi.get("uuid", uuid),
            "driver_version": smi.get("driver_version"),
            "driver_model": smi.get("driver_model.current"),
            "display_active": smi.get("display_active"),
            "gpu_max_sm_clock_mhz": smi.get("clocks.max.sm"),
            "gpu_max_mem_clock_mhz": smi.get("clocks.max.memory"),
            "gpu_power_limit_w": smi.get("power.limit"),
        })
    return md


def precision_flags() -> dict:
    """TF32 flags as currently set. Recorded per row because they change per run."""
    import torch
    return {
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def row_metadata(device: int = 0) -> dict:
    md = dict(static_metadata(device))
    md.update(precision_flags())
    return md


# --------------------------------------------------------------------------
# Snapshot to disk
# --------------------------------------------------------------------------
def _pip_freeze() -> str:
    return _run([sys.executable, "-m", "pip", "freeze", "--all"], timeout=120)


def _conda_list() -> str | None:
    prefix = os.environ.get("CONDA_PREFIX") or (sys.prefix if Path(sys.prefix, "conda-meta").exists() else None)
    if not prefix:
        return None
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:  # env python launched directly, conda not on PATH
        base = Path(prefix).parents[1] if Path(prefix).parent.name == "envs" else Path(prefix)
        for cand in (base / "Scripts" / "conda.exe", base / "bin" / "conda", base / "condabin" / "conda.bat"):
            if cand.exists():
                conda = str(cand)
                break
    return _run([conda, "list", "-p", prefix, "--explicit"], timeout=180) if conda else None


def capture_env(results_root: str | Path) -> Path:
    """Write a new timestamped snapshot under results_root/env/. Never overwrites."""
    env_root = Path(results_root) / "env"
    env_root.mkdir(parents=True, exist_ok=True)
    md = static_metadata()
    tag = f"{timestamp()}_{(md.get('gpu_name') or 'nogpu').replace(' ', '-')}"
    out = env_root / tag
    out.mkdir(parents=False, exist_ok=False)

    (out / "nvidia-smi.txt").write_text(_run(["nvidia-smi"]), encoding="utf-8")
    (out / "nvidia-smi-q.txt").write_text(_run(["nvidia-smi", "-q"]), encoding="utf-8")
    freeze = _pip_freeze()
    (out / "requirements-lock.txt").write_text(freeze, encoding="utf-8")
    conda = _conda_list()
    if conda:
        (out / "conda-list-explicit.txt").write_text(conda, encoding="utf-8")

    info = {"captured_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "python_executable": sys.executable,
            **row_metadata(),
            "tools": tool_versions()}
    (out / "env.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")

    # Top-level lock file requested by the task: create once; if a later
    # snapshot differs, write a timestamped sibling instead of overwriting.
    top = env_root / "requirements-lock.txt"
    if not top.exists():
        top.write_text(freeze, encoding="utf-8")
    elif top.read_text(encoding="utf-8") != freeze:
        alt = env_root / f"requirements-lock_{tag}.txt"
        alt.write_text(freeze, encoding="utf-8")
        print(f"[env] WARNING: package list differs from {top.name}; wrote {alt.name}")
    return out
