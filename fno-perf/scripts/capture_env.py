"""Snapshot the environment (GPU, driver, versions, packages, Nsight tools).

Usage:  python scripts/capture_env.py [--results results]
Writes results/env/<timestamp>_<gpu>/ and results/env/requirements-lock.txt.
Run once per machine/session; it never overwrites earlier snapshots.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fnoperf.env import capture_env  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = capture_env(args.results)
    info = json.loads((out / "env.json").read_text(encoding="utf-8"))
    print(f"[env] snapshot: {out}")
    for k in ("gpu_name", "gpu_cc", "gpu_sms", "gpu_l2_bytes", "driver_version", "driver_model",
              "display_active", "cuda_runtime", "torch", "cudnn", "neuraloperator",
              "tf32_matmul", "tf32_cudnn"):
        print(f"  {k:16s} {info.get(k)}")
    for tool, d in info["tools"].items():
        print(f"  {tool:16s} {d['path'] or 'NOT FOUND'}")


if __name__ == "__main__":
    main()
