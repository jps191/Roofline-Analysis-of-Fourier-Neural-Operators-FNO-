"""Parse Nsight Systems / Nsight Compute exports into flat rows.

nsys:  kernels_from_nsys_sqlite(path) -> one dict per GPU activity (kernel,
       memcpy, memset) in GPU start order. Each carries
         nvtx   - NVTX stack open on the launching CPU thread at launch time
         iter   - "iter:<i>" index (looked up across threads, so kernels the
                  autograd thread launches during backward are still assigned)
         phase  - forward / backward / optimizer (training) or "" (inference)
       Launch time comes from the CUDA runtime call with the same correlationId.
classify(act) -> {"sub", "component", "h1"} (Checkpoint 1 decision 2):
       component in COMPONENTS (proposal Sec. 2 list + truncation_copy, optimizer)
       h1 in {"FFT", "C", ""}: what counts toward T_FFT and T_c
ncu:   ncu_raw_rows(csv) -> per-kernel metric dicts; match_ncu_to_nsys() aligns
       them with the nsys kernel order (validated by grid size).
"""
from __future__ import annotations

import bisect
import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

COMPONENTS = ("fft", "ifft", "truncation_copy", "contraction", "layout_copy",
              "pointwise_conv", "elementwise", "optimizer", "other")


def _tables(db):
    return {r[0] for r in db.execute("select name from sqlite_master where type='table'")}


# ----------------------------------------------------------------------------
# Nsight Systems
# ----------------------------------------------------------------------------
def kernels_from_nsys_sqlite(path: str | Path) -> list[dict]:
    db = sqlite3.connect(str(path))
    tabs = _tables(db)
    strings = dict(db.execute("select id, value from StringIds"))
    rt = {cid: (s, tid, strings.get(nid, "")) for s, tid, cid, nid in
          db.execute("select start, globalTid, correlationId, nameId from CUPTI_ACTIVITY_KIND_RUNTIME")}

    by_tid: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    global_ranges: list[tuple[int, int, str]] = []  # iter:/phase: ranges, any thread
    if "NVTX_EVENTS" in tabs:
        for s, e, txt, tid_ in db.execute(
                "select n.start, n.end, coalesce(n.text, s.value), n.globalTid "
                "from NVTX_EVENTS n left join StringIds s on n.textId = s.id "
                "where n.eventType in (59, 60) and n.end is not null"):
            txt = txt or ""
            by_tid[tid_].append((s, e, txt))
            if txt.startswith(("iter:", "phase:")):
                global_ranges.append((s, e, txt))
    for v in by_tid.values():
        v.sort()
    starts = {t: [r[0] for r in v] for t, v in by_tid.items()}
    global_ranges.sort()

    def stack_at(t_cpu, tid_):
        v = by_tid.get(tid_)
        if not v:
            return []
        i = bisect.bisect_right(starts[tid_], t_cpu)
        return [r[2] for r in v[:i] if r[1] >= t_cpu]

    def global_at(t_cpu):
        return [r[2] for r in global_ranges if r[0] <= t_cpu <= r[1]]

    acts = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tabs:
        q = ("select start, end, correlationId, shortName, demangledName, gridX, gridY, gridZ, "
             "blockX, blockY, blockZ from CUPTI_ACTIVITY_KIND_KERNEL")
        for (s, e, cid, sn, dn, gx, gy, gz, bx, by, bz) in db.execute(q):
            acts.append({"kind": "kernel", "start_ns": s, "end_ns": e, "dur_ns": e - s,
                         "correlation_id": cid, "short_name": strings.get(sn, ""),
                         "name": strings.get(dn, ""), "grid": (gx, gy, gz), "block": (bx, by, bz),
                         "bytes": 0})
    for table, kind in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
        if table in tabs:
            for s, e, cid, nbytes in db.execute(f"select start, end, correlationId, bytes from {table}"):
                acts.append({"kind": kind, "start_ns": s, "end_ns": e, "dur_ns": e - s,
                             "correlation_id": cid, "short_name": kind,
                             "name": f"[{kind} {nbytes} B]", "grid": None, "block": None,
                             "bytes": nbytes})
    for a in acts:
        r = rt.get(a["correlation_id"])
        if r:
            a["launch_api"] = r[2]
            a["nvtx"] = stack_at(r[0], r[1])
            g = global_at(r[0])
        else:
            a["launch_api"], a["nvtx"], g = "", [], []
        it = next((x for x in g if x.startswith("iter:")), None)
        ph = next((x for x in g if x.startswith("phase:")), None)
        a["iter"] = int(it.split(":")[1]) if it else -1
        a["phase"] = ph.split(":")[1] if ph else ""
    acts.sort(key=lambda a: a["start_ns"])
    return acts


# ----------------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------------
_FFT = re.compile(r"fft", re.I)
_GEMM = re.compile(r"gemm|cutlass|xmma|bmm", re.I)
_CPLX_OR_HALF_GEMM = re.compile(r"cgemm|c1688|c16816|zgemm|complex.*gemm|gemm.*complex|"
                                r"f16_s16|s161616|h1688|h16816|hgemm|f16.*gemm", re.I)
_CONV = re.compile(r"cudnn|conv|fprop|dgrad|wgrad", re.I)
_FFT_OPS = {"rfftn", "rfft2", "fftn", "fft2", "rfft", "fft"}
_IFFT_OPS = {"irfftn", "irfft2", "ifftn", "ifft2", "irfft", "ifft"}


def innermost(stack: list[str], prefix: str) -> str | None:
    for s in reversed(stack):
        if s.startswith(prefix):
            return s[len(prefix):]
    return None


def _norm_op(op: str) -> str:
    return op[4:] if op.startswith("fft_") else op  # torch.fft.* report as fft_rfftn etc.


def classify(act: dict) -> dict:
    stack = act.get("nvtx", [])
    name = act.get("name", "")
    kind = act["kind"]
    phase = act.get("phase", "")
    op = _norm_op(innermost(stack, "op:") or "")
    mod = innermost(stack, "mod:") or ""

    if phase == "optimizer":
        return {"sub": "optimizer", "component": "optimizer", "h1": ""}

    # --- forward kernels with op context (inference, and training forward) ---
    if "op:contract" in stack:
        if kind == "kernel" and _GEMM.search(name):
            return {"sub": "c_gemm", "component": "contraction", "h1": "C"}
        if op in ("half", "to", "float", "type"):
            return {"sub": "c_weight_cast", "component": "elementwise", "h1": "C"}
        if op in ("sub", "add", "stack", "mul", "view_as_complex"):
            return {"sub": "c_recombine", "component": "elementwise", "h1": "C"}
        return {"sub": "c_layout_copy", "component": "layout_copy", "h1": "C"}
    if op in _FFT_OPS:
        sub = "fft_kernel" if (kind == "kernel" and _FFT.search(name)) else "fft_scale"
        return {"sub": sub, "component": "fft", "h1": "FFT"}
    if op in _IFFT_OPS:
        if kind != "kernel":
            sub = "ifft_input_copy"
        else:
            sub = "ifft_kernel" if _FFT.search(name) else "ifft_other"
        return {"sub": sub, "component": "ifft", "h1": "FFT"}
    if op in ("fftshift", "ifftshift"):
        return {"sub": "fftshift", "component": "truncation_copy", "h1": ""}
    if op in ("zeros", "zeros_like"):
        return {"sub": "zero_fill", "component": "truncation_copy", "h1": ""}
    if op == "__setitem__":
        return {"sub": "scatter", "component": "truncation_copy", "h1": ""}
    if op in ("conv1d", "conv2d", "linear"):
        sub = ("skip_conv" if "fno_skips" in mod else
               "channel_mlp_conv" if "channel_mlp." in mod or mod.endswith("channel_mlp") else "conv")
        return {"sub": sub, "component": "pointwise_conv", "h1": ""}
    if op in ("chalf", "half"):
        return {"sub": "spectrum_cast", "component": "elementwise", "h1": ""}
    if op:
        if phase == "forward" and not mod:
            return {"sub": "loss", "component": "elementwise", "h1": ""}
        return {"sub": op, "component": "elementwise", "h1": ""}

    # --- no op context: backward thread, or an uninstrumented trace ---
    pre = "bwd_" if phase == "backward" else ""
    if kind in ("memcpy", "memset"):
        return {"sub": pre + kind, "component": "layout_copy", "h1": ""}
    if _FFT.search(name):
        return {"sub": pre + "fft_kernel", "component": "fft", "h1": "FFT"}
    if _GEMM.search(name) and _CPLX_OR_HALF_GEMM.search(name):
        return {"sub": pre + "c_gemm", "component": "contraction", "h1": "C"}
    if _CONV.search(name) or _GEMM.search(name):
        return {"sub": pre + "conv", "component": "pointwise_conv", "h1": ""}
    if "roll" in name:
        return {"sub": pre + "fftshift", "component": "truncation_copy", "h1": ""}
    if "FillFunctor" in name:
        return {"sub": pre + "fill", "component": "truncation_copy", "h1": ""}
    if "direct_copy" in name or "copy" in name.lower():
        return {"sub": pre + "copy", "component": "layout_copy", "h1": ""}
    return {"sub": pre + "elementwise", "component": "elementwise", "h1": ""}


def classify_kernel(act: dict) -> str:  # backwards-compatible helper
    return classify(act)["component"]


# ----------------------------------------------------------------------------
# Per-iteration aggregation (nsys)
# ----------------------------------------------------------------------------
GROUPS = ("layer_total", "h1:FFT", "h1:C", "h1:FFT_kernels_only", "h1:C_gemm_only")


def per_iteration_times(acts: list[dict]) -> dict[int, dict[str, float]]:
    """{iter: {component or group: summed GPU time in us}}; kernels outside iterations ignored."""
    out: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for a in acts:
        if a["iter"] < 0:
            continue
        c = classify(a)
        us = a["dur_ns"] / 1e3
        d = out[a["iter"]]
        d["layer_total"] += us
        d[c["component"]] += us
        d["sub:" + c["sub"]] += us
        if c["h1"]:
            d["h1:" + c["h1"]] += us
        if c["sub"] in ("fft_kernel", "ifft_kernel", "bwd_fft_kernel"):
            d["h1:FFT_kernels_only"] += us
        if c["sub"] in ("c_gemm", "bwd_c_gemm"):
            d["h1:C_gemm_only"] += us
    return {i: dict(v) for i, v in out.items()}


# ----------------------------------------------------------------------------
# Nsight Compute
# ----------------------------------------------------------------------------
def _num(s: str):
    s = (s or "").strip().replace(",", "")
    if s in ("", "n/a", "N/A"):
        return None
    try:
        return float(s)
    except ValueError:
        return s


def ncu_raw_rows(path: str | Path) -> list[dict]:
    """Parse `ncu --import x.ncu-rep --csv --page raw --print-units base` output."""
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = [r for r in csv.reader(f)]
    i0 = next(i for i, r in enumerate(rows) if r and r[0] == "ID")
    header, units, data = rows[i0], rows[i0 + 1], rows[i0 + 2:]
    out = []
    for r in data:
        if len(r) != len(header):
            continue
        d = {}
        for h, u, v in zip(header, units, r):
            if u:
                d[h] = _num(v)
            else:
                # unitless columns: names/strings stay verbatim, but unitless *counters*
                # (e.g. sm__ops_path_tensor_*) are printed with thousands separators
                # ("1,073,741,824") and must be parsed as numbers too.
                # Only metric columns (names contain "__") are converted; text columns such
                # as "Kernel Name" keep their commas.
                n = _num(v) if "__" in h else v
                d[h] = n if isinstance(n, float) or n is None else v
        out.append(d)
    return out


def _grid_tuple(s) -> tuple | None:
    if not isinstance(s, str):
        return None
    nums = re.findall(r"\d+", s)
    return tuple(int(n) for n in nums[:3]) if len(nums) >= 3 else None


def match_ncu_to_nsys(ncu_rows: list[dict], nsys_iter_acts: list[dict]) -> list[tuple[dict, dict | None]]:
    """Align nsys activities of one iteration with ncu kernel rows (same order).

    memcpy/memset have no ncu row (ncu profiles kernels only) -> paired with None.
    Raises if kernel counts or grid sizes disagree.
    """
    kern = [a for a in nsys_iter_acts if a["kind"] == "kernel"]
    if len(kern) != len(ncu_rows):
        raise ValueError(f"kernel count mismatch: nsys {len(kern)} vs ncu {len(ncu_rows)}")
    it = iter(ncu_rows)
    pairs = []
    for a in nsys_iter_acts:
        if a["kind"] != "kernel":
            pairs.append((a, None))
            continue
        r = next(it)
        g = _grid_tuple(r.get("Grid Size"))
        if g and tuple(a["grid"]) != g:
            raise ValueError(f"grid mismatch: nsys {a['short_name']} {a['grid']} vs ncu {r.get('Kernel Name')} {g}")
        pairs.append((a, r))
    return pairs


# ----------------------------------------------------------------------------
# CSV output (append-only)
# ----------------------------------------------------------------------------
def write_rows_csv(rows: list[dict], path: str | Path) -> Path:
    """Append rows to a CSV. If the existing header differs, write a timestamped sibling."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return path
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != keys and not set(keys) <= set(header):
            from .env import timestamp
            path = path.with_name(f"{path.stem}_{timestamp()}{path.suffix}")
        else:
            keys = header
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)
    return path
