"""Recompute tensor-core op counts for already-profiled runs (no GPU needed).

Bug (found 2026-12-07 06:50): ncu prints the unitless counters sm__ops_path_tensor_*
with thousands separators ("1,073,741,824"). The old collect.ncu_raw_rows kept unitless
columns as text, so run_profile.py summed them as 0 -> `tensor_ops_exec` = 0 in every
components.csv row written before the fix. FP32 rows are unaffected (no tensor ops);
TF32 and mixed rows under-reported executed work.

Source of truth: each run's `<raw_prefix>_kernels.csv` (iteration-0 kernel map, which
holds the raw counter strings plus the sub/component/h1 classification). Component
predicates mirror run_profile.py stage 4. Output (new file, originals untouched):
    results/<exp>/tensor_ops_v2.csv   (raw_prefix, tag, component, tensor_ops_exec_v2, ...)
fnoperf.analysis.load_components overlays these values onto `tensor_ops_exec`.

    python scripts/fix_tensor_ops.py [--exps e1 e2 e3 smoke pilot]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fnoperf.collect import _num, write_rows_csv  # noqa: E402
from fnoperf.env import timestamp  # noqa: E402

TENSOR = ("sm__ops_path_tensor_src_tf32_dst_fp32.sum", "sm__ops_path_tensor_src_fp16_dst_fp32.sum",
          "sm__ops_path_tensor_src_fp16_dst_fp16.sum")
GROUP = {
    "layer_total": lambda k: True,
    "h1:FFT": lambda k: k["h1"] == "FFT",
    "h1:C": lambda k: k["h1"] == "C",
    "h1:FFT_kernels_only": lambda k: k["sub"] in ("fft_kernel", "ifft_kernel", "bwd_fft_kernel"),
    "h1:C_gemm_only": lambda k: k["sub"] in ("c_gemm", "bwd_c_gemm"),
}


def pred_for(component):
    if component in GROUP:
        return GROUP[component]
    if component.startswith("sub:"):
        s = component[4:]
        return lambda k: k["sub"] == s
    return lambda k: k["component"] == component


def num(v):
    n = _num(v)
    return n if isinstance(n, float) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["smoke", "pilot", "e1", "e2", "e3", "e4"])
    a = ap.parse_args()
    ts = timestamp()
    for exp in a.exps:
        comp = ROOT / "results" / exp / "components.csv"
        if not comp.exists():
            continue
        rows = list(csv.DictReader(open(comp, encoding="utf-8")))
        cache, out = {}, []
        for r in rows:
            rp = r.get("raw_prefix")
            if not rp or r.get("status") != "ok":
                continue
            km = ROOT / f"{rp}_kernels.csv"
            if not km.exists():
                continue
            if rp not in cache:
                cache[rp] = list(csv.DictReader(open(km, encoding="utf-8")))
            kms = cache[rp]
            if not kms or TENSOR[0] not in kms[0]:
                continue  # profiled without ncu
            p = pred_for(r["component"])
            sel = [k for k in kms if p(k)]
            parts = {m: sum(num(k.get(m)) for k in sel) for m in TENSOR}
            out.append({"experiment": exp, "raw_prefix": rp, "tag": r["tag"], "pass": r["pass"],
                        "precision": r["precision"], "component": r["component"],
                        "tensor_ops_exec_v1": r.get("tensor_ops_exec"),
                        "tensor_ops_exec_v2": sum(parts.values()),
                        "tensor_ops_tf32": parts[TENSOR[0]], "tensor_ops_fp16_fp32": parts[TENSOR[1]],
                        "tensor_ops_fp16_fp16": parts[TENSOR[2]], "derived_at": ts})
        if out:
            dst = write_rows_csv(out, ROOT / "results" / exp / "tensor_ops_v2.csv")
            nz = sum(1 for o in out if o["tensor_ops_exec_v2"])
            print(f"[fix] {exp}: {len(out)} rows, {nz} with tensor ops > 0 -> {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
