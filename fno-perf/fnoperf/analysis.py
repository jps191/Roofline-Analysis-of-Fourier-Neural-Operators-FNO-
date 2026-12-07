"""Phase 7 analysis: runtime share, intensities, A_j, bottlenecks, N* fits, figures.

Input : results/<exp>/components.csv (run_profile.py), results/<exp>/timing.csv,
        results/roofline/<gpu>.json (run_roofline.py)
Output: results/figures/<gpu>_<timestamp>/  (never overwrites)
GPU selection: every row carries gpu_name; analysis runs on one GPU at a time (gpu_slug, e.g. rtx3090).
With several GPUs in results/, pass --gpu to scripts/run_analysis.py.
          fig1_runtime_share_<exp>_<pass>.{png,pdf,csv}
          fig2_hroofline_<exp>_<precision>.{png,pdf,csv}
          fig3_h1_<precision>.{png,pdf,csv} + h1_nstar_table.csv
          fig4_h2_amplification.{png,pdf,csv}
          component_metrics.csv  (s_j, I_j, measured intensities, A_j, bottleneck, % of peak)
Definitions follow the proposal (Sec. 2, 4) and Checkpoint 1 decision 2:
  T_FFT = "h1:FFT" (rfftn+irfftn calls), T_c = "h1:C" (everything inside the
  contraction call); kernel-only variants "h1:FFT_kernels_only"/"h1:C_gemm_only".
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import compulsory as cm
from .env import gpu_slug, timestamp

# reference categorical palette (dataviz skill references/palette.md), fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COMPONENT_ORDER = ["fft", "ifft", "truncation_copy", "contraction", "layout_copy",
                   "pointwise_conv", "elementwise", "optimizer"]
COMPONENT_LABEL = {"fft": "FFT", "ifft": "iFFT", "truncation_copy": "truncation/copy",
                   "contraction": "contraction GEMM", "layout_copy": "layout copy",
                   "pointwise_conv": "pointwise conv", "elementwise": "elementwise",
                   "optimizer": "optimizer"}


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_components(results: Path, exp: str, gpu: str | None = None) -> list[dict]:
    """Latest row per (tag, component) - reruns append, the newest wins.
    gpu: keep only rows whose gpu_slug(gpu_name) matches (applied before de-duplication,
    so the same tag measured on two GPUs never collides)."""
    p = results / exp / "components.csv"
    if not p.exists():
        return []
    rows = []
    for q in sorted(p.parent.glob("components*.csv")):
        with open(q, newline="", encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    if gpu:
        rows = [r for r in rows if gpu_slug(r.get("gpu_name", "")) == gpu]
    latest = {}
    for r in rows:
        key = (r["tag"], r["component"])
        if key not in latest or r.get("raw_prefix", "") >= latest[key].get("raw_prefix", ""):
            latest[key] = r
    # overlay corrected tensor-op counts (scripts/fix_tensor_ops.py; ncu thousands-separator bug)
    fix = p.parent / "tensor_ops_v2.csv"
    if fix.exists():
        with open(fix, newline="", encoding="utf-8") as fh:
            corr = {(r["raw_prefix"], r["component"]): r["tensor_ops_exec_v2"] for r in csv.DictReader(fh)}
        for r in latest.values():
            v = corr.get((r.get("raw_prefix"), r["component"]))
            if v is not None:
                r["tensor_ops_exec"] = v
                r["tensor_ops_source"] = "tensor_ops_v2"
    return list(latest.values())


def load_timing(results: Path, exp: str, gpu: str | None = None) -> dict:
    p = results / exp / "timing.csv"
    out = {}
    if p.exists():
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if gpu and gpu_slug(r.get("gpu_name", "")) != gpu:
                    continue
                out[r["tag"]] = r  # newest wins
    return out


def load_ceilings(results: Path, gpu: str) -> dict:
    """results/roofline/<gpu>.json, the canonical file run_roofline.py writes first.
    (Re-measurements are kept as <gpu>_<timestamp>.json and are not used automatically.)"""
    p = results / "roofline" / f"{gpu}.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/run_roofline.py on the {gpu} first")
    return json.loads(p.read_text(encoding="utf-8"))


def gpu_label(name: str) -> str:
    """'NVIDIA GeForce RTX 3090' -> 'RTX 3090' for figure titles."""
    return (name or "GPU").replace("NVIDIA", "").replace("GeForce", "").strip()


def gpus_in(results: Path) -> list[str]:
    """GPU slugs that have component rows in results/."""
    found = set()
    for q in results.glob("e*/components*.csv"):
        with open(q, newline="", encoding="utf-8") as fh:
            found.update(gpu_slug(r.get("gpu_name", "")) for r in csv.DictReader(fh))
    return sorted(found)


def by_tag(rows):
    d = defaultdict(dict)
    for r in rows:
        d[r["tag"]][r["component"]] = r
    return d


def write_csv(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:  # new timestamped folder: no overwrite
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.dpi": 160, "figure.dpi": 100, "axes.axisbelow": True,
    })
    return plt


def _save(fig, out: Path, stem: str):
    fig.savefig(out / f"{stem}.png", bbox_inches="tight")
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")


# ----------------------------------------------------------------------------
# per-component metrics (s_j, I_j, A_j, bottleneck)
# ----------------------------------------------------------------------------
def component_metrics(rows: list[dict], ceil: dict) -> list[dict]:
    P = ceil["fp32_TFLOPs"] * 1e12
    beta = ceil["dram_GBps"] * 1e9
    l2bw = ceil["l2_GBps"] * 1e9
    tens = ceil.get("practical_gemm_TFLOPs", {})
    out = []
    for r in rows:
        if r.get("status") not in ("ok", None):
            out.append({"experiment": r["experiment"], "tag": r["tag"], "pass": r["pass"],
                        "precision": r["precision"], "component": r["component"], "status": r.get("status")})
            continue
        t = (f(r.get("t_us_median")) or 0) * 1e-6
        dram, l2 = f(r.get("dram_bytes")), f(r.get("l2_bytes"))
        fp32 = f(r.get("flop_fp32_exec")) or 0.0
        fp16 = f(r.get("flop_fp16_exec")) or 0.0
        tops = f(r.get("tensor_ops_exec")) or 0.0
        F = f(r.get("F_comp"))
        m = {"experiment": r["experiment"], "tag": r["tag"], "pass": r["pass"], "precision": r["precision"],
             "N": r["N"], "k": r["k"], "C": r["C"], "B": r["B"], "n_layers": r["n_layers"],
             "component": r["component"], "status": "ok", "t_us": f(r.get("t_us_median")),
             "t_iqr_us": f(r.get("t_us_iqr")), "share": f(r.get("share_median")),
             "F_comp": F, "Q_comp": f(r.get("Q_comp_proposal")), "Q_comp_observed": f(r.get("Q_comp_observed")),
             "I_comp": f(r.get("I_comp_proposal")), "dram_bytes": dram, "l2_bytes": l2,
             "A": f(r.get("A_proposal")), "A_observed_model": f(r.get("A_observed")),
             "I_dram_meas": f(r.get("I_dram_meas")), "I_l2_meas": f(r.get("I_l2_meas")),
             "flop_exec": fp32 + fp16 + tops}
        if t > 0 and dram is not None:
            tensor_peak = max(tens.values()) * 1e12 if tens else P
            comp_util = max(fp32 / t / P, (fp16 + tops) / t / tensor_peak if (fp16 + tops) else 0.0)
            utils = {"compute": comp_util, "DRAM": dram / t / beta, "L2": (l2 or 0) / t / l2bw}
            b = max(utils, key=utils.get)
            m.update({"pct_peak_compute": 100 * utils["compute"], "pct_peak_dram": 100 * utils["DRAM"],
                      "pct_peak_l2": 100 * utils["L2"], "bottleneck": b, "bottleneck_pct_of_peak": 100 * utils[b],
                      "sol_sm_pct": f(r.get("ncu_sm__throughput.avg.pct_of_peak_sustained_elapsed_tw")),
                      "sol_dram_pct": f(r.get("ncu_dram__throughput.avg.pct_of_peak_sustained_elapsed_tw")),
                      "sol_l2_pct": f(r.get("ncu_lts__throughput.avg.pct_of_peak_sustained_elapsed_tw"))})
        out.append(m)
    return out


# ----------------------------------------------------------------------------
# Fig 1: stacked runtime share
# ----------------------------------------------------------------------------
def _cfg_label(r, exp):
    if exp == "e2":
        return f"N{r['N']} k{r['k']}"
    if exp == "e3":
        return f"k{r['k']} C{r['C']}"
    return f"N{r['N']} k{r['k']} C{r['C']} B{r['B']} {r['precision']}"


# E1 one-factor sweeps: base = E0 config; each other run differs from it in exactly one factor
E1_BASE = {"N": 128, "k": 32, "C": 64, "B": 8, "precision": "fp32"}
_E1_GROUPS = ("N", "k", "C", "B", "precision")


def e1_factor(r):
    """(group index, sort value, label) of the factor this E1 run varies from the base."""
    for gi, key in enumerate(_E1_GROUPS):
        v = r[key] if key == "precision" else int(r[key])
        if v != E1_BASE[key]:
            sv = ("fp32", "tf32", "mixed").index(v) if key == "precision" else v
            return (gi + 1, sv, v if key == "precision" else f"{key}={v}")
    return (0, 0, "base")


def fig_runtime_share(rows, exp, pass_type, out, precision=None, gpu_name="GPU"):
    plt = _plt()
    tags = by_tag([r for r in rows if r["experiment"] == exp and r["pass"] == pass_type
                   and r.get("status") == "ok" and (precision is None or r["precision"] == precision)])
    if not tags:
        return None
    if exp == "e1":
        order = sorted(tags, key=lambda t: e1_factor(next(iter(tags[t].values())))[:2])
    else:
        order = sorted(tags, key=lambda t: (next(iter(tags[t].values()))["precision"],
                                            int(next(iter(tags[t].values()))["k"]),
                                            int(next(iter(tags[t].values()))["N"]),
                                            int(next(iter(tags[t].values()))["C"]),
                                            int(next(iter(tags[t].values()))["B"])))
    comps = [c for c in COMPONENT_ORDER if any(c in tags[t] for t in order)]
    data = []
    for t in order:
        r0 = next(iter(tags[t].values()))
        row = {"tag": t, "label": e1_factor(r0)[2] if exp == "e1" else _cfg_label(r0, exp),
               "precision": r0["precision"],
               "layer_us": f(tags[t].get("layer_total", {}).get("t_us_median"))}
        for c in comps:
            row[c] = f(tags[t].get(c, {}).get("share_median")) or 0.0
        data.append(row)
    fig, ax = plt.subplots(figsize=(max(5, 0.55 * len(order) + 2), 3.6))
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for i, c in enumerate(comps):
        v = np.array([d[c] for d in data])
        ax.bar(x, v, bottom=bottom, width=0.7, color=SERIES[COMPONENT_ORDER.index(c)],
               edgecolor="white", linewidth=1.0, label=COMPONENT_LABEL[c])
        bottom += v
    ax.set_xticks(x, [d["label"] for d in data], rotation=45, ha="right")
    ax.set_ylabel("runtime share s_j (of summed kernel time)")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ttl = f"{exp.upper()} {pass_type}" + (f", {precision}" if precision else "")
    ax.set_title(f"Runtime share per component - {ttl} ({gpu_label(gpu_name)})", color=TEXT, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    stem = f"fig1_runtime_share_{exp}_{pass_type}" + (f"_{precision}" if precision else "")
    _save(fig, out, stem)
    plt.close(fig)
    write_csv(data, out / f"{stem}.csv")
    return stem


# ----------------------------------------------------------------------------
# Fig 2: hierarchical roofline
# ----------------------------------------------------------------------------
def fig_hroofline(rows, ceil, exp, out, precision="fp32", pass_type="inference"):
    plt = _plt()
    sel = [r for r in rows if r["experiment"] == exp and r["pass"] == pass_type and r["precision"] == precision
           and r["component"] in ("h1:FFT", "h1:C", "h1:C_gemm_only") and f(r.get("F_comp"))
           and f(r.get("dram_bytes")) and r.get("status") == "ok"]
    if not sel:
        return None
    P = ceil["fp32_TFLOPs"] * 1e3  # GFLOP/s
    beta, l2bw = ceil["dram_GBps"], ceil["l2_GBps"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    xs = np.logspace(-2, 3, 200)
    ax.plot(xs, np.minimum(P, beta * xs), color=TEXT, lw=1.5)
    ax.plot(xs, np.minimum(P, l2bw * xs), color=TEXT2, lw=1.2, ls="--")
    ax.text(0.012, beta * 0.012 * 1.25, f"DRAM {beta:.0f} GB/s", color=TEXT, fontsize=8, rotation=0)
    ax.text(0.012, l2bw * 0.012 * 1.25, f"L2 {l2bw:.0f} GB/s", color=TEXT2, fontsize=8)
    ax.text(200, P * 1.1, f"FP32 {P/1e3:.1f} TFLOP/s", color=TEXT, fontsize=8, ha="right")
    comp_style = {"h1:FFT": (SERIES[0], "FFT+iFFT (T_FFT)"), "h1:C": (SERIES[1], "contraction incl. copies (T_c)"),
                  "h1:C_gemm_only": (SERIES[2], "contraction GEMM only")}
    data = []
    for comp, (col, lab) in comp_style.items():
        pts = [r for r in sel if r["component"] == comp]
        for j, r in enumerate(pts):
            F, t = f(r["F_comp"]), f(r["t_us_median"]) * 1e-6
            y = F / t / 1e9
            xd, xl = F / f(r["dram_bytes"]), F / f(r["l2_bytes"])
            ax.plot([xl, xd], [y, y], color=col, lw=0.8, alpha=0.6)
            # hollow (L2) drawn larger and first, filled (DRAM) smaller on top: both stay visible when equal
            ax.plot(xl, y, "o", ms=9, mfc="white", mec=col, mew=1.5, label=f"{lab} - L2 intensity" if j == 0 else None)
            ax.plot(xd, y, "o", ms=5, color=col, mec=col, label=f"{lab} - DRAM intensity" if j == 0 else None)
            data.append({"tag": r["tag"], "component": comp, "N": r["N"], "k": r["k"], "C": r["C"], "B": r["B"],
                         "F_comp": F, "t_s": t, "GFLOPs": y, "I_dram": xd, "I_l2": xl,
                         "I_comp": f(r.get("I_comp_proposal"))})
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-2, 1e3)
    ax.set_ylim(1, P * 3)
    ax.set_xlabel("intensity F_j / Q [FLOP/byte]  (filled: DRAM bytes, hollow: L2 bytes)")
    ax.set_ylabel("achieved algorithmic GFLOP/s (F_j / T_j)")
    ax.set_title(f"Hierarchical roofline, {gpu_label(ceil.get('gpu_name'))} - {exp.upper()} {pass_type} {precision}",
                 color=TEXT, loc="left")
    ax.legend(fontsize=7, loc="lower right")
    stem = f"fig2_hroofline_{exp}_{pass_type}_{precision}"
    _save(fig, out, stem)
    plt.close(fig)
    write_csv(data, out / f"{stem}.csv")
    return stem


# ----------------------------------------------------------------------------
# Fig 3 / H1: T_FFT/T_c vs N, slope and N* per k
# ----------------------------------------------------------------------------
def h1_fits(rows, precision, fft_key="h1:FFT", c_key="h1:C", pass_type="inference"):
    tags = by_tag([r for r in rows if r["experiment"] == "e2" and r["pass"] == pass_type
                   and r["precision"] == precision and r.get("status") == "ok"])
    per_k = defaultdict(list)
    for t, comps in tags.items():
        if fft_key in comps and c_key in comps:
            r = comps[fft_key]
            per_k[int(r["k"])].append((int(r["N"]), f(comps[fft_key]["t_us_median"]), f(comps[c_key]["t_us_median"]),
                                       int(r["C"]), int(r["B"])))
    res = []
    for k in sorted(per_k):
        pts = sorted(per_k[k])
        N = np.array([p[0] for p in pts], float)
        ratio = np.array([p[1] / p[2] for p in pts])
        C, B = pts[0][3], pts[0][4]
        row = {"precision": precision, "pass": pass_type, "k": k, "C": C, "B": B, "definition": f"{fft_key} / {c_key}",
               "N_values": ";".join(str(int(n)) for n in N), "ratios": ";".join(f"{v:.4g}" for v in ratio)}
        if len(N) >= 2:
            b, a = np.polyfit(np.log(N), np.log(ratio), 1)
            nstar = math.exp(-a / b) if b != 0 else float("nan")
            resid = np.log(ratio) - (a + b * np.log(N))
            row.update({"slope_fit": b, "intercept_fit": a, "nstar_measured": nstar,
                        "fit_rms_log": float(np.sqrt(np.mean(resid ** 2))),
                        "brackets_crossover": bool((ratio < 1).any() and (ratio > 1).any())})
        row["nstar_pred_fp32"] = cm.n_star(k, C, B, "fp32")
        if precision == "mixed":
            row["nstar_pred_proposal"] = cm.n_star(k, C, B, "mixed", "proposal")
            row["nstar_pred_observed_model"] = cm.n_star(k, C, B, "mixed", "observed")
        else:
            row["nstar_pred_proposal"] = row["nstar_pred_fp32"]
        if row.get("nstar_measured"):
            row["measured_over_pred"] = row["nstar_measured"] / row["nstar_pred_proposal"]
        row["control_row"] = k == 8
        res.append(row)
    return res, per_k


def fig_h1(rows, out, precision="fp32", pass_type="inference"):
    plt = _plt()
    fits, per_k = h1_fits(rows, precision, pass_type=pass_type)
    if not fits:
        return None, []
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    data = []
    Ns = np.logspace(math.log10(48), math.log10(320), 50)
    for i, row in enumerate(fits):
        k = row["k"]
        col = SERIES[i]
        pts = sorted(per_k[k])
        N = np.array([p[0] for p in pts], float)
        r = np.array([p[1] / p[2] for p in pts])
        ax.plot(N, r, "o", ms=7, color=col, mec="white", mew=1.0, label=f"k={k} measured")
        if "slope_fit" in row:
            ax.plot(Ns, np.exp(row["intercept_fit"]) * Ns ** row["slope_fit"], color=col, lw=1.6,
                    label=f"k={k} fit: slope {row['slope_fit']:.2f}, N*={row['nstar_measured']:.0f}")
        ns = row["nstar_pred_proposal"]
        lbl = "proposal model" if precision == "mixed" else "model"
        ax.plot(Ns, (Ns / ns) ** 2, color=col, lw=1.0, ls=":", label=f"k={k} {lbl}: slope 2, N*={ns:.0f}")
        ns_obs = row.get("nstar_pred_observed_model")
        if ns_obs:
            ax.plot(Ns, (Ns / ns_obs) ** 2, color=col, lw=1.0, ls="--", dashes=(4, 3),
                    label=f"k={k} observed-path model: N*={ns_obs:.0f}")
        for n_, r_ in zip(N, r):
            d = {"precision": precision, "pass": pass_type, "k": k, "N": int(n_), "T_FFT_over_T_c": r_,
                 "model_ratio": (n_ / ns) ** 2}
            if ns_obs:
                d["model_ratio_observed"] = (n_ / ns_obs) ** 2
            data.append(d)
    ax.axhline(1, color=TEXT2, lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([64, 128, 256], ["64", "128", "256"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("grid size N")
    ax.set_ylabel("T_FFT / T_c")
    ax.set_title(f"H1: FFT vs contraction time, E2 {pass_type} {precision} (B=4, C=128)", color=TEXT, loc="left")
    ax.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    stem = f"fig3_h1_{precision}" + ("" if pass_type == "inference" else f"_{pass_type}")
    _save(fig, out, stem)
    plt.close(fig)
    write_csv(data, out / f"{stem}.csv")
    return stem, fits


# ----------------------------------------------------------------------------
# Fig 4 / H2: A_c vs weight size
# ----------------------------------------------------------------------------
def fig_h2(rows, ceil, out):
    plt = _plt()
    sel = [r for r in rows if r["pass"] == "inference" and r["precision"] == "fp32" and r.get("status") == "ok"
           and r["component"] in ("h1:C", "h1:C_gemm_only") and f(r.get("A_proposal"))
           and r["experiment"] in ("e3", "e2", "e1")]
    if not sel:
        return None
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    data = []
    marker = {"e3": "o", "e2": "s", "e1": "^"}
    for ci, comp in enumerate(("h1:C", "h1:C_gemm_only")):
        for exp in ("e3", "e2", "e1"):
            pts = [r for r in sel if r["component"] == comp and r["experiment"] == exp]
            if not pts:
                continue
            w = [cm.weight_bytes(int(r["C"]), int(r["k"])) / 1e6 for r in pts]
            A = [f(r["A_proposal"]) for r in pts]
            ax.plot(w, A, marker[exp], ms=7, color=SERIES[ci], mec="white", mew=1.0,
                    label=f"{'A_c incl. copies' if comp == 'h1:C' else 'A_c GEMM only'} ({exp.upper()})")
            for r, wi, ai in zip(pts, w, A):
                data.append({"experiment": exp, "component": comp, "tag": r["tag"], "N": r["N"], "k": r["k"],
                             "C": r["C"], "B": r["B"], "weight_MB": wi, "A_c": ai})
    l2mb = ceil["gpu_l2_bytes"] / 1e6
    ax.axvline(l2mb, color=TEXT, lw=1.2, ls="--")
    # label left of the line at mid-height (data points sit near A=1 and A=2-3)
    ax.text(l2mb / 1.06, 0.42, f"L2 = {l2mb:.2f} MB", transform=ax.get_xaxis_transform(),
            fontsize=8, color=TEXT, ha="right", va="center")
    ax.axhline(1, color=TEXT2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("per-layer spectral weight size 8 C^2 M [MB]")
    ax.set_ylabel("traffic amplification A_c = Q_meas / Q_c")
    ax.set_title(f"H2: contraction DRAM traffic vs weight size ({gpu_label(ceil.get('gpu_name'))}, FP32 inference)",
                 color=TEXT, loc="left")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    stem = "fig4_h2_amplification"
    _save(fig, out, stem)
    plt.close(fig)
    write_csv(data, out / f"{stem}.csv")
    return stem


# ----------------------------------------------------------------------------
def run_all(results: Path, gpu: str | None = None) -> Path:
    present = gpus_in(results)
    if gpu is None:
        if len(present) != 1:
            raise SystemExit(f"results/ holds data for {present or 'no GPU'}; choose one with --gpu")
        gpu = present[0]
    elif gpu not in present:
        raise SystemExit(f"no component rows for --gpu {gpu}; available: {present}")
    ceil = load_ceilings(results, gpu)
    out = results / "figures" / f"{gpu}_{timestamp()}"
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for exp in ("e1", "e2", "e3"):
        rows.extend(load_components(results, exp, gpu))
    made = []
    metrics = component_metrics(rows, ceil)
    write_csv(metrics, out / "component_metrics.csv")
    for exp in ("e2", "e1", "e3"):
        for pt in ("inference", "training"):
            if exp == "e2":
                for prec in ("fp32", "mixed"):
                    made.append(fig_runtime_share(rows, exp, pt, out, prec, ceil.get("gpu_name")))
            else:
                made.append(fig_runtime_share(rows, exp, pt, out, gpu_name=ceil.get("gpu_name")))
    # roofline is inference-only: the compulsory F/Q model (Eqs 1-4) is defined for the forward pass
    for prec in ("fp32", "mixed"):
        made.append(fig_hroofline(rows, ceil, "e2", out, prec))
    made.append(fig_hroofline(rows, ceil, "e3", out, "fp32"))
    allfits = []
    for prec in ("fp32", "mixed"):
        stem, fits = fig_h1(rows, out, prec)
        made.append(stem)
        allfits.extend(fits)
        for fk, ck in (("h1:FFT_kernels_only", "h1:C_gemm_only"), ("h1:FFT", "h1:C_gemm_only")):
            allfits.extend(h1_fits(rows, prec, fk, ck)[0])
        stem, fits = fig_h1(rows, out, prec, "training")
        made.append(stem)
        allfits.extend(fits)
        for fk, ck in (("h1:FFT_kernels_only", "h1:C_gemm_only"), ("h1:FFT", "h1:C_gemm_only")):
            allfits.extend(h1_fits(rows, prec, fk, ck, pass_type="training")[0])
    write_csv(allfits, out / "h1_nstar_table.csv")
    made.append(fig_h2(rows, ceil, out))
    (out / "MANIFEST.txt").write_text(f"gpu: {gpu} ({ceil.get('gpu_name')})" + chr(10) + "\n".join(m for m in made if m) + "\n", encoding="utf-8")
    return out
