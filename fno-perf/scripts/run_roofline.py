"""Measure roofline ceilings for the current GPU (Phase 3).

  python scripts/run_roofline.py

Writes results/roofline/<gpu>.json (e.g. rtx3090.json; if it already exists, a
timestamped sibling is written instead) and results/roofline/<timestamp>_<gpu>_sweep.csv.

Ceilings:
  dram_GBps   best streaming-read bandwidth over working sets >= 16 x L2
  l2_GBps     best streaming-read bandwidth over working sets <= 0.8 x L2
  fp32_TFLOPs best FMA-throughput kernel result (non-tensor-core)
  ridge_point = fp32_TFLOPs / dram_GBps * 1000   [FLOP/byte]
Also recorded (context only): copy bandwidth, cuBLAS TF32 and FP16 GEMM peaks.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from fnoperf import microbench as mb  # noqa: E402
from fnoperf.collect import write_rows_csv  # noqa: E402
from fnoperf.env import gpu_slug, row_metadata, timestamp  # noqa: E402

NOMINAL = {  # proposal Table 1 (datasheet), for comparison only
    "RTX 3090": {"P_TFLOPs": 35.6, "beta_GBps": 936, "R": 38.0, "L2_MB": 6},
    "RTX 2070": {"P_TFLOPs": 7.5, "beta_GBps": 448, "R": 16.7, "L2_MB": 4},
    "A100": {"P_TFLOPs": 19.5, "beta_GBps": 1555, "R": 12.5, "L2_MB": 40},
    "H100": {"P_TFLOPs": 67, "beta_GBps": 3350, "R": 20, "L2_MB": 50},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()

    md = row_metadata()
    l2 = md.get("gpu_l2_bytes") or 6 * 2**20
    k = mb.Kernels()
    rows = []

    # working-set sweep: 1/16 L2 .. 2 GiB, streaming read
    sizes = sorted({int(l2 * f) // 4096 * 4096 for f in (1 / 16, 1 / 8, 1 / 4, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0,
                                                          1.25, 1.5, 2, 4, 8, 16, 32, 64, 128, 256)} |
                   {2**30, 2 * 2**30})
    free = torch.cuda.mem_get_info()[0]
    for nb in sizes:
        if nb * 1.2 > free:
            continue
        for kern in ("read_bw", "read_bw_ilp4"):
            for gm in (0.25, 0.5, 1, 2):
                r = mb.read_bandwidth(k, nb, kernel=kern, grid_mult=gm)
                rows.append({**r, "ws_over_l2": nb / l2})
        print(f"  read ws={nb/2**20:8.2f} MiB  best {max(x['GBps_best'] for x in rows if x['working_set_bytes']==nb//16*16):7.0f} GB/s")
    for nb in (64 * 2**20, 256 * 2**20, 512 * 2**20):
        r = mb.copy_bandwidth(k, nb)
        rows.append({**r, "ws_over_l2": r["working_set_bytes"] / l2})
        print(f"  copy ws={r['working_set_bytes']/2**20:8.0f} MiB  {r['GBps_best']:7.0f} GB/s")
    fma = [mb.fma_peak(k) for _ in range(3)]
    for f in fma:
        rows.append(f)
    print(f"  fp32 FMA: {max(f['TFLOPs_best'] for f in fma):.2f} TFLOP/s")
    gemms = []
    if torch.cuda.get_device_capability()[0] >= 8:
        gemms.append(mb.gemm_peak(torch.float32, tf32=True))
    gemms.append(mb.gemm_peak(torch.float16))
    gemms.append(mb.gemm_peak(torch.float32, tf32=False))
    for g in gemms:
        rows.append(g)
        print(f"  {g['kind']}: {g['TFLOPs_best']:.1f} TFLOP/s")

    reads = [r for r in rows if r["kind"] == "read"]
    dram = max(r["GBps_best"] for r in reads if r["working_set_bytes"] >= 16 * l2)
    l2bw = max(r["GBps_best"] for r in reads if r["working_set_bytes"] <= 0.8 * l2)
    p32 = max(f["TFLOPs_best"] for f in fma)
    nominal = next((v for kname, v in NOMINAL.items() if kname.lower() in md["gpu_name"].lower()), None)
    out = {
        "gpu_name": md["gpu_name"], "driver_version": md["driver_version"], "gpu_l2_bytes": l2,
        "gpu_sms": md["gpu_sms"], "measured_at": timestamp(), "method": "NVRTC microbenchmarks (fnoperf/microbench.py)",
        "dram_GBps": dram, "l2_GBps": l2bw, "fp32_TFLOPs": p32,
        "ridge_point_FLOP_per_byte": p32 * 1e12 / (dram * 1e9),
        "l2_ridge_point_FLOP_per_byte": p32 * 1e12 / (l2bw * 1e9),
        "copy_GBps": max(r["GBps_best"] for r in rows if r["kind"] == "copy"),
        "practical_gemm_TFLOPs": {g["kind"]: g["TFLOPs_best"] for g in gemms},
        "nominal_table1": nominal,
        "metadata": md,
    }
    if nominal:
        out["measured_over_nominal"] = {"P": p32 / nominal["P_TFLOPs"], "beta": dram / nominal["beta_GBps"],
                                        "R": out["ridge_point_FLOP_per_byte"] / nominal["R"]}
    rdir = Path(a.results) / "roofline"
    rdir.mkdir(parents=True, exist_ok=True)
    slug = gpu_slug(md["gpu_name"])
    jp = rdir / f"{slug}.json"
    if jp.exists():
        jp = rdir / f"{slug}_{out['measured_at']}.json"
    jp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    write_rows_csv([{k_: v for k_, v in r.items()} for r in rows], rdir / f"{out['measured_at']}_{slug}_sweep.csv")
    print(json.dumps({k_: out[k_] for k_ in ("dram_GBps", "l2_GBps", "fp32_TFLOPs", "ridge_point_FLOP_per_byte",
                                              "l2_ridge_point_FLOP_per_byte", "copy_GBps", "measured_over_nominal")
                      if k_ in out}, indent=2))
    print(f"-> {jp}")


if __name__ == "__main__":
    main()
