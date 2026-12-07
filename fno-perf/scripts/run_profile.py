"""Profiling runs: Nsight Systems (per-component GPU time) + Nsight Compute (counters).

  python scripts/run_profile.py --config configs/e2.yaml --pass inference --precision fp32
  python scripts/run_profile.py --config configs/e3.yaml --only k=16 --check-nvtx

Per run (configuration x pass):
 1. nsys, NVTX op ranges on, `--warmup` + `--iters` captured iterations
    -> per-iteration component times (median, IQR)            [timing source]
 2. (--check-nvtx) nsys with NVTX off, kernel lists must match   [rule 3]
 3. ncu on ONE steady-state iteration (after warm-up, cudaProfilerApi range),
    always --cache-control none, as two runs (Phase 2 replay test,
    results/phase2_replaytest):
    A. --replay-mode application, byte counters + duration only (1 pass). The
       program re-runs per pass, so each kernel sees the real L2 state its
       producer left. This is the trusted source for DRAM/L2 bytes (Q_meas, A_j).
    B. --replay-mode kernel: FLOP instruction counts, tensor ops, SOL %, and
       hierarchical roofline sections. Kernel replay disturbs L2 state between
       passes (small-working-set DRAM writes off by 7-14%), but instruction
       counts don't depend on cache state. Bytes from run B are not used.
 4. join -> one row per component into results/<exp>/components.csv
Raw artifacts (.nsys-rep, .sqlite, .ncu-rep, raw CSV, kernel map) go to
results/<exp>/raw/<timestamp>_<tag>.*  Nothing is overwritten.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fnoperf import collect as col  # noqa: E402
from fnoperf import compulsory as cm  # noqa: E402
from fnoperf import experiments as ex  # noqa: E402
from fnoperf.env import find_tool, row_metadata, timestamp  # noqa: E402

TRACE = str(ROOT / "scripts" / "trace_layer.py")

NCU_SECTIONS = ["SpeedOfLight", "SpeedOfLight_HierarchicalSingleRooflineChart",
                "SpeedOfLight_HierarchicalHalfRooflineChart",
                "SpeedOfLight_HierarchicalTensorRooflineChart"]
NCU_METRICS = [
    "gpu__time_duration.sum",
    "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum",
    *[f"smsp__sass_thread_inst_executed_op_{p}{o}_pred_on.sum"
      for p in ("f", "d", "h") for o in ("add", "mul", "fma")],
    "sm__inst_executed_pipe_tensor_op_hmma.sum",
    "sm__ops_path_tensor_src_tf32_dst_fp32.sum",
    "sm__ops_path_tensor_src_fp16_dst_fp32.sum",
    "sm__ops_path_tensor_src_fp16_dst_fp16.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "lts__throughput.avg.pct_of_peak_sustained_elapsed",
]
SUM_METRICS = [m for m in NCU_METRICS if "pct_of_peak" not in m]
PCT_METRICS = [m for m in NCU_METRICS if "pct_of_peak" in m]
BYTE_METRICS = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum"]


def _rep_file(stem: Path) -> Path | None:
    for ext in (".ncu-repz", ".ncu-rep"):  # ncu 2026.x writes compressed .ncu-repz
        if Path(f"{stem}{ext}").exists():
            return Path(f"{stem}{ext}")
    return None


def _run(cmd, log):
    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"$ {' '.join(map(str, cmd))}\n{p.stdout}\n{p.stderr}\n[exit {p.returncode}, {time.time()-t0:.1f}s]\n\n")
    return p, time.time() - t0


def available_metrics(ncu: str) -> set[str]:
    p = subprocess.run([ncu, "--query-metrics"], capture_output=True, text=True)
    names = set()
    for ln in p.stdout.splitlines():
        tok = ln.split()
        if tok and "__" in tok[0]:
            names.add(tok[0])
    return names


def _ok_metric(m: str, avail: set[str]) -> bool:
    base = m.rsplit(".", 1)[0] if m.endswith(".sum") else m.split(".")[0]
    return not avail or base in avail


def is_oom(p) -> bool:
    return "OutOfMemoryError" in (p.stderr or "") or "out of memory" in (p.stderr or "").lower()


def profile_one(run, args, nsys, ncu, avail, spec):
    c = run["cfg"]
    tag, pass_type = run["tag"], run["pass"]
    exp_dir = Path(args.results) / spec["experiment"]
    raw = exp_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    base = raw / f"{timestamp()}_{tag}"
    log = base.with_suffix(".log")
    d = asdict(c)
    d.pop("extra")
    cfg_json = json.dumps(d)
    t_start = time.time()
    stage_s = {}
    common = [sys.executable, TRACE, "--cfg-json", cfg_json, "--pass", pass_type,
              "--warmup", str(args.warmup)]

    def oom_row(stage):
        r = {"experiment": spec["experiment"], "tag": tag, "note": run["note"], "pass": pass_type,
             **c.as_row(), **row_metadata(), "component": "layer_total", "status": f"OOM ({stage})"}
        col.write_rows_csv([r], exp_dir / "components.csv")
        print(f"    OOM in {stage}; recorded")

    # ---- 1. nsys with NVTX ops ------------------------------------------------
    rep = Path(f"{base}_nsys")
    p, stage_s["nsys"] = _run([nsys, "profile", "-t", "cuda,nvtx", "--capture-range=cudaProfilerApi",
                               "--capture-range-end=stop", "--sample=none", "--cpuctxsw=none",
                               "-o", rep, *common, "--nvtx", "ops", "--iters", str(args.iters)], log)
    if is_oom(p):
        return oom_row("nsys")
    if p.returncode != 0:
        raise RuntimeError(f"nsys failed for {tag}; see {log}")
    sqlite = Path(f"{rep}.sqlite")
    _run([nsys, "export", "--type", "sqlite", "-o", sqlite, f"{rep}.nsys-rep"], log)
    acts = col.kernels_from_nsys_sqlite(sqlite)
    per_iter = col.per_iteration_times(acts)
    iters = sorted(per_iter)

    # ---- 2. rule-3 check: same kernels without NVTX ------------------------------
    nvtx_check = ""
    if args.check_nvtx:
        rep0 = Path(f"{base}_nsys_nonvtx")
        _, stage_s["nsys_check"] = _run([nsys, "profile", "-t", "cuda", "--capture-range=cudaProfilerApi",
                                         "--capture-range-end=stop", "--sample=none", "--cpuctxsw=none",
                                         "-o", rep0, *common, "--nvtx", "none", "--iters", "1"], log)
        _run([nsys, "export", "--type", "sqlite", "-o", f"{rep0}.sqlite", f"{rep0}.nsys-rep"], log)
        a0 = col.kernels_from_nsys_sqlite(f"{rep0}.sqlite")
        seq0 = [(a["name"], a["grid"]) for a in a0]
        seq1 = [(a["name"], a["grid"]) for a in acts if a["iter"] == 0]
        nvtx_check = "identical" if seq0 == seq1 else f"DIFFERENT ({len(seq0)} vs {len(seq1)})"
        print(f"    rule-3 kernel-list check: {nvtx_check}")

    # ---- 3. ncu, one steady-state iteration ---------------------------------------
    ncu_pairs = []
    if not args.skip_ncu:
        def ncu_run(suffix, replay, metrics, sections):
            stem = Path(f"{base}_ncu_{suffix}")
            cmd = [ncu, "--profile-from-start", "off", "--cache-control", "none",
                   "--replay-mode", replay, "--clock-control", "base",
                   *sum((["--section", s] for s in sections), []),
                   "--metrics", ",".join(metrics), "-o", stem,
                   *common, "--nvtx", "none", "--iters", "1"]
            p, stage_s[f"ncu_{suffix}"] = _run(cmd, log)
            if is_oom(p):
                return "OOM"
            rep_f = _rep_file(stem)
            if p.returncode != 0 or rep_f is None:
                raise RuntimeError(f"ncu ({suffix}) failed for {tag}; see {log}")
            raw_csv = Path(f"{stem}_raw.csv")
            p2, _ = _run([ncu, "--import", rep_f, "--csv", "--page", "raw", "--print-units", "base"], log)
            raw_csv.write_text(p2.stdout, encoding="utf-8")
            return col.ncu_raw_rows(raw_csv)

        rows_a = ncu_run("A_app_bytes", "application", BYTE_METRICS, [])
        if rows_a == "OOM":
            return oom_row("ncu A")
        rows_b = ncu_run("B_kernel_counts", "kernel",
                         [m for m in NCU_METRICS if m not in BYTE_METRICS[1:] and _ok_metric(m, avail)],
                         NCU_SECTIONS)
        if rows_b == "OOM":
            return oom_row("ncu B")
        if len(rows_a) != len(rows_b):
            raise RuntimeError(f"ncu A/B kernel counts differ ({len(rows_a)} vs {len(rows_b)}) for {tag}")
        merged = []
        for ra, rb in zip(rows_a, rows_b):
            m = dict(rb)
            m["gpu__time_duration.sum_kernel_replay"] = rb.get("gpu__time_duration.sum")
            for k in BYTE_METRICS:  # bytes + duration from the application-replay run
                m[k] = ra.get(k)
            merged.append(m)
        ncu_pairs = col.match_ncu_to_nsys(merged, [a for a in acts if a["iter"] == 0])

    # ---- kernel map for iteration 0 -------------------------------------------------
    kmap = []
    pairs = ncu_pairs or [(a, None) for a in acts if a["iter"] == 0]
    for i, (a, r) in enumerate(pairs):
        cl = col.classify(a)
        row = {"idx": i, "phase": a["phase"], **cl, "kind": a["kind"], "dur_us_nsys": a["dur_ns"] / 1e3,
               "op": col.innermost(a["nvtx"], "op:") or "", "module": col.innermost(a["nvtx"], "mod:") or "",
               "grid": a["grid"], "block": a["block"], "kernel": a["name"], "memcpy_bytes": a["bytes"]}
        if r:
            row.update({m: r.get(m) for m in NCU_METRICS})
        kmap.append(row)
    col.write_rows_csv(kmap, f"{base}_kernels.csv")

    # ---- 4. join into component rows -----------------------------------------------
    keys = set()
    for v in per_iter.values():
        keys |= set(v)
    comp_keys = [k for k in (*col.COMPONENTS, *col.GROUPS) if k in keys]
    sub_keys = sorted(k for k in keys if k.startswith("sub:"))

    def counters_for(pred):
        tot = {m: 0.0 for m in SUM_METRICS}
        pct = {m: 0.0 for m in PCT_METRICS}
        dur = 0.0
        memcpy_b = 0
        for a, r in ncu_pairs:
            if not pred(a):
                continue
            if r is None:
                memcpy_b += a["bytes"]
                continue
            for m in SUM_METRICS:
                v = r.get(m)
                tot[m] += v if isinstance(v, float) else 0.0
            w = r.get("gpu__time_duration.sum") or 0.0
            dur += w
            for m in PCT_METRICS:
                v = r.get(m)
                pct[m] += (v if isinstance(v, float) else 0.0) * w
        if ncu_pairs:
            # memcpy/memset are invisible to ncu: count each copied byte as one read + one write
            tot["dram__bytes_read.sum"] += memcpy_b
            tot["dram__bytes_write.sum"] += memcpy_b
            tot["lts__t_bytes.sum"] += 2 * memcpy_b
        out = {f"ncu_{m}": tot[m] for m in SUM_METRICS} if ncu_pairs else {}
        if ncu_pairs:
            out.update({f"ncu_{m}_tw": (pct[m] / dur if dur else None) for m in PCT_METRICS})
            out["memcpy_bytes_estimated"] = memcpy_b
            g = lambda m: tot.get(f"smsp__sass_thread_inst_executed_op_{m}_pred_on.sum", 0.0)  # noqa: E731
            out["flop_fp32_exec"] = g("fadd") + g("fmul") + 2 * g("ffma")
            out["flop_fp16_exec"] = g("hadd") + g("hmul") + 2 * g("hfma")
            out["flop_fp64_exec"] = g("dadd") + g("dmul") + 2 * g("dfma")
            out["tensor_ops_exec"] = sum(tot.get(m, 0.0) for m in SUM_METRICS if "ops_path_tensor" in m)
            out["dram_bytes"] = tot["dram__bytes_read.sum"] + tot["dram__bytes_write.sum"]
            out["l2_bytes"] = tot["lts__t_bytes.sum"]
        return out

    preds = {
        "layer_total": lambda a: True,
        "h1:FFT": lambda a: col.classify(a)["h1"] == "FFT",
        "h1:C": lambda a: col.classify(a)["h1"] == "C",
        "h1:FFT_kernels_only": lambda a: col.classify(a)["sub"] in ("fft_kernel", "ifft_kernel", "bwd_fft_kernel"),
        "h1:C_gemm_only": lambda a: col.classify(a)["sub"] in ("c_gemm", "bwd_c_gemm"),
    }
    comp_for = {"fft": "fft", "ifft": "ifft", "contraction": "contraction", "h1:FFT": "fft_total",
                "h1:C": "contraction", "h1:FFT_kernels_only": "fft_total", "h1:C_gemm_only": "contraction"}
    q_prop = cm.compulsory(c.N, c.k, c.C, c.B, c.precision, "proposal", c.n_layers)
    q_obs = cm.compulsory(c.N, c.k, c.C, c.B, c.precision, "observed", c.n_layers)

    md = row_metadata()
    md.update({"tf32_matmul": c.precision == "tf32", "tf32_cudnn": c.precision == "tf32",
               "float32_matmul_precision": "high" if c.precision == "tf32" else "highest"})
    rows = []
    totals = [per_iter[i].get("layer_total", 0.0) for i in iters]
    for key in comp_keys + sub_keys:
        vals = [per_iter[i].get(key, 0.0) for i in iters]
        shares = [v / t if t else 0.0 for v, t in zip(vals, totals)]
        q = statistics.quantiles(vals, n=4, method="inclusive") if len(vals) > 1 else [vals[0]] * 3
        row = {"experiment": spec["experiment"], "tag": tag, "note": run["note"], "pass": pass_type,
               **c.as_row(), **md, "status": "ok", "component": key,
               "t_us_median": q[1], "t_us_q1": q[0], "t_us_q3": q[2], "t_us_iqr": q[2] - q[0],
               "n_iters": len(vals), "share_median": statistics.median(shares),
               "nvtx_check": nvtx_check}
        if ncu_pairs:
            if key in preds:
                pred = preds[key]
            elif key.startswith("sub:"):
                pred = (lambda s: (lambda a: col.classify(a)["sub"] == s))(key[4:])
            else:
                pred = (lambda k_: (lambda a: col.classify(a)["component"] == k_))(key)
            row.update(counters_for(pred))
        ck = comp_for.get(key)
        if ck and pass_type == "inference":
            F = q_prop[ck]["F"]
            row.update({"F_comp": F, "Q_comp_proposal": q_prop[ck]["Q"], "Q_comp_observed": q_obs[ck]["Q"],
                        "I_comp_proposal": F / q_prop[ck]["Q"]})
            if ncu_pairs and row.get("dram_bytes"):
                row.update({"A_proposal": row["dram_bytes"] / q_prop[ck]["Q"],
                            "A_observed": row["dram_bytes"] / q_obs[ck]["Q"],
                            "I_dram_meas": F / row["dram_bytes"],
                            "I_l2_meas": F / row["l2_bytes"] if row["l2_bytes"] else None})
        if ncu_pairs and row.get("dram_bytes") is not None and row["t_us_median"]:
            row["dram_GBps_achieved"] = row["dram_bytes"] / (row["t_us_median"] * 1e3)
            row["l2_GBps_achieved"] = row["l2_bytes"] / (row["t_us_median"] * 1e3)
        row.update({"profile_wall_s": round(time.time() - t_start, 1),
                    **{f"stage_{k}_s": round(v, 1) for k, v in stage_s.items()},
                    "raw_prefix": str(base.relative_to(ROOT))})
        rows.append(row)
    out = col.write_rows_csv(rows, exp_dir / "components.csv")
    lt = next(r for r in rows if r["component"] == "layer_total")
    print(f"    layer {lt['t_us_median']:.1f} us (IQR {lt['t_us_iqr']:.1f}); "
          f"wall {lt['profile_wall_s']}s {stage_s} -> {out.name}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pass", dest="pass_type", choices=["inference", "training"])
    ap.add_argument("--precision", choices=["fp32", "tf32", "mixed"])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50, help="nsys captured iterations")
    ap.add_argument("--check-nvtx", action="store_true", help="also verify NVTX does not change kernels")
    ap.add_argument("--skip-ncu", action="store_true")
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()

    nsys, ncu = find_tool("nsys"), find_tool("ncu")
    if not nsys or (not ncu and not a.skip_ncu):
        sys.exit(f"nsys={nsys} ncu={ncu}: install Nsight tools (see SETUP.md)")
    avail = available_metrics(ncu) if ncu else set()
    spec = ex.load(a.config)
    runs = ex.select(ex.expand(spec), a.pass_type, a.precision, a.only)
    import torch
    tf32_ok = torch.cuda.get_device_capability()[0] >= 8
    print(f"[profile] {len(runs)} runs, experiment {spec['experiment']}")
    for i, r in enumerate(runs, 1):
        if r["cfg"].precision == "tf32" and not tf32_ok:
            print(f"  [{i}/{len(runs)}] {r['tag']}: skipped (no TF32)")
            continue
        print(f"  [{i}/{len(runs)}] {r['tag']}")
        profile_one(r, a, nsys, ncu, avail, spec)


if __name__ == "__main__":
    main()
