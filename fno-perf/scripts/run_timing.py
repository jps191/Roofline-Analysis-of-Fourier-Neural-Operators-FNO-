"""Timing runs (CUDA events, no profiler attached).

  python scripts/run_timing.py --config configs/e2.yaml --pass inference --precision fp32
  python scripts/run_timing.py --config configs/e3.yaml --only k=16        # one config

Each configuration runs in a fresh subprocess (clean allocator / cuFFT plan
cache; an OOM cannot affect the next run). Rows are appended to
results/<experiment>/timing.csv; nothing is overwritten. OOM is recorded as a
row with status=OOM (the configuration is never shrunk).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fnoperf import experiments as ex  # noqa: E402
from fnoperf.collect import write_rows_csv  # noqa: E402


def run_single(cfg_json: str, pass_type: str, warmup: int, iters: int, repeats: int) -> dict:
    import datetime as dt

    import torch

    from fnoperf.env import row_metadata
    from fnoperf.model import LayerConfig, LayerStack, build_layer
    from fnoperf.timing import make_step, time_step

    cfg = LayerConfig(**json.loads(cfg_json))
    row = {"timestamp": dt.datetime.now().isoformat(timespec="seconds")}
    try:
        blocks, x = build_layer(cfg)
        row.update(row_metadata())  # after build_layer: TF32 flags are now set
        model = LayerStack(blocks)
        step, _ = make_step(model, x, pass_type)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time_step(step, warmup, iters, repeats)
        peak = torch.cuda.max_memory_allocated()
        a = t["all"]
        row.update({"status": "ok", "layer_ms_median": a["median"], "layer_ms_q1": a["q1"],
                    "layer_ms_q3": a["q3"], "layer_ms_iqr": a["iqr"], "layer_ms_min": a["min"],
                    "layer_ms_max": a["max"], "n_samples": a["n"],
                    "iqr_pct_of_median": 100 * a["iqr"] / a["median"],
                    "repeat_medians_ms": ";".join(f"{v:.4f}" for v in t["repeat_medians"]),
                    "drift_pct": t["drift_pct"],
                    "samples_per_s": cfg.B / (a["median"] / 1e3),
                    "max_memory_allocated_bytes": peak})
    except torch.cuda.OutOfMemoryError as e:
        row.update(row_metadata())
        row.update({"status": "OOM", "error": str(e).splitlines()[0][:200]})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=False)
    ap.add_argument("--pass", dest="pass_type", choices=["inference", "training"])
    ap.add_argument("--precision", choices=["fp32", "tf32", "mixed"])
    ap.add_argument("--only", nargs="*", default=[], help="filters like N=128 k=16")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out", help="CSV path (default results/<experiment>/timing.csv)")
    ap.add_argument("--single", help=argparse.SUPPRESS)  # internal: JSON LayerConfig
    ap.add_argument("--note", default="", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.single:
        row = run_single(a.single, a.pass_type, a.warmup, a.iters, a.repeats)
        print("ROW " + json.dumps(row, default=str))
        return

    spec = ex.load(a.config)
    runs = ex.select(ex.expand(spec), a.pass_type, a.precision, a.only)
    out = Path(a.out) if a.out else Path(a.results) / spec["experiment"] / "timing.csv"
    print(f"[timing] {len(runs)} runs -> {out}")
    for i, r in enumerate(runs, 1):
        c = r["cfg"]
        from dataclasses import asdict
        d = asdict(c)
        d.pop("extra")
        if c.precision == "tf32" and not _has_tf32():
            print(f"  [{i}/{len(runs)}] {r['tag']}: skipped (no TF32 on this GPU)")
            continue
        cmd = [sys.executable, __file__, "--single", json.dumps(d), "--pass", r["pass"],
               "--warmup", str(a.warmup), "--iters", str(a.iters), "--repeats", str(a.repeats)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")), None)
        if line is None:
            print(f"  [{i}/{len(runs)}] {r['tag']}: FAILED\n{p.stderr[-2000:]}")
            continue
        row = json.loads(line[4:])
        full = {"experiment": spec["experiment"], "tag": r["tag"], "note": r["note"],
                "pass": r["pass"], **c.as_row(), **row}
        write_rows_csv([full], out)
        if row["status"] == "ok":
            print(f"  [{i}/{len(runs)}] {r['tag']}: {row['layer_ms_median']:.3f} ms "
                  f"(IQR {row['iqr_pct_of_median']:.1f}%, drift {row['drift_pct']:+.1f}%, "
                  f"peak {row['max_memory_allocated_bytes']/2**20:.0f} MiB)")
        else:
            print(f"  [{i}/{len(runs)}] {r['tag']}: {row['status']}")


def _has_tf32() -> bool:
    import torch
    return torch.cuda.get_device_capability()[0] >= 8


if __name__ == "__main__":
    main()
