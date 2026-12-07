"""Phase 7: build component metrics, N* fits, and figures from the collected results.

  python scripts/run_analysis.py                  # the only GPU in results/
  python scripts/run_analysis.py --gpu rtx2070    # pick one when several GPUs share results/
  python scripts/run_analysis.py --list-gpus

--gpu is the slug of the row's gpu_name ('NVIDIA GeForce RTX 3090' -> rtx3090), the same name
run_roofline.py uses for results/roofline/<gpu>.json.
Writes a new folder results/figures/<gpu>_<timestamp>/ (see fnoperf/analysis.py).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fnoperf.analysis import gpus_in, run_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=str(ROOT / "results"))
    ap.add_argument("--gpu", help="GPU slug, e.g. rtx3090, rtx2070, a10040gb (see --list-gpus)")
    ap.add_argument("--list-gpus", action="store_true", help="print the GPUs that have results and exit")
    a = ap.parse_args()
    res = Path(a.results)
    if a.list_gpus:
        print("\n".join(gpus_in(res)) or "(none)")
        sys.exit(0)
    out = run_all(res, a.gpu)
    print(f"[analysis] -> {out}")
    print((out / "MANIFEST.txt").read_text())
