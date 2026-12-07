"""Re-aggregate saved E0 Chrome traces with fnoperf.e0agg (no GPU needed).

Used once to correct the first two E0 runs (2026-12-07 06:31), whose v1 aggregation
counted the 'Optimizer.step#AdamW.step' gpu_user_annotation span as a kernel.
Run metadata (GPU, versions, flags, ...) is copied from those runs' rows in
results/e0/top10.csv; kernel statistics come from the trace. Writes new files only:
  results/e0/<ts>_<tag>_top_kernels_v2.csv   and rows appended to results/e0/top10_v2.csv

  python scripts/reaggregate_e0.py results/e0/raw/<ts>_<tag>_trace.json [...]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fnoperf.collect import write_rows_csv  # noqa: E402
from fnoperf.e0agg import aggregate_trace  # noqa: E402

KERNEL_COLS = {"rank", "kernel", "total_us", "us_per_step", "calls", "pct_of_all_kernels", "pct_of_top10",
               "all_kernels_us_per_step"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--v1", default=str(ROOT / "results" / "e0" / "top10.csv"))
    a = ap.parse_args()
    v1 = list(csv.DictReader(open(a.v1, encoding="utf-8")))
    for t in map(Path, a.traces):
        ts, tag = t.name.split("_", 1)[0], t.name.split("_", 1)[1].removesuffix("_trace.json")
        meta_rows = [r for r in v1 if r["tag"] == tag]
        if not meta_rows:
            print(f"[reagg] no v1 metadata row for {tag}; skipped")
            continue
        # the v1 row whose timestamp is closest to the trace's (same run)
        meta = {k: v for k, v in meta_rows[-1].items() if k not in KERNEL_COLS}
        steps = int(meta.get("profiled_steps") or 5)
        rows, all_us, top10_us, excluded = aggregate_trace(t, steps)
        out = t.parent.parent / f"{ts}_{tag}_top_kernels_v2.csv"
        write_rows_csv(rows, out)
        common = {**meta, "all_kernels_us_per_step": all_us / steps,
                  "aggregation": "trace_v2 (kernel+memcpy+memset; gpu_user_annotation excluded)",
                  "excluded_annotations": ";".join(excluded), "source_trace": t.name}
        write_rows_csv([{**common, **r} for r in rows[:10]], t.parent.parent / "top10_v2.csv")
        print(f"[reagg] {tag}: {all_us / steps / 1e3:.2f} ms GPU/step, top-10 = {100 * top10_us / all_us:.1f}%"
              f" (excluded: {', '.join(excluded) or 'none'}) -> {out.name}")
        for r in rows[:12]:
            print(f"  {r['rank']:2d} {r['pct_of_all_kernels']:5.1f}%  {r['us_per_step']:8.0f} us/step "
                  f"{r['calls_per_step']:5.0f}/step  {r['short_name']}")


if __name__ == "__main__":
    main()
