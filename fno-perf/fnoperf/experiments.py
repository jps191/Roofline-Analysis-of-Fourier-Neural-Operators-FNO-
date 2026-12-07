"""Expand an experiment YAML (configs/e*.yaml) into a list of runs.

YAML schema:
  experiment: e2
  description: ...
  defaults:   {N:, k:, C:, B:, n_layers:, precision:, ...}   # LayerConfig fields
  grid:       {N: [...], k: [...]}            # full Cartesian product (optional)
  one_factor: {N: [...], C: [...], ...}       # vary one field at a time from defaults (optional)
  precisions: [fp32, mixed]                   # crossed with everything (optional)
  passes:     [inference, training]
  extra:      [{...overrides..., note: "addition to proposal"}]   # appended runs (optional)

Each run is a dict: {"cfg": LayerConfig, "pass": str, "tag": str, "note": str}.
"""
from __future__ import annotations

import itertools
from dataclasses import fields, replace
from pathlib import Path

import yaml

from .model import LayerConfig

_CFG_FIELDS = {f.name for f in fields(LayerConfig)}


def load(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _mk(base: dict, over: dict) -> tuple[LayerConfig, str]:
    d = {**base, **{k: v for k, v in over.items() if k in _CFG_FIELDS}}
    return LayerConfig(**d), over.get("note", "")


def expand(spec: dict) -> list[dict]:
    base = {k: v for k, v in (spec.get("defaults") or {}).items() if k in _CFG_FIELDS}
    cfgs: list[tuple[LayerConfig, str]] = []
    seen = set()

    def add(c: LayerConfig, note: str = ""):
        key = tuple(sorted(c.as_row().items()))
        if key not in seen:
            seen.add(key)
            cfgs.append((c, note))

    if spec.get("grid"):
        keys = list(spec["grid"])
        for vals in itertools.product(*(spec["grid"][k] for k in keys)):
            add(*_mk(base, dict(zip(keys, vals))))
    if spec.get("one_factor"):
        add(LayerConfig(**base), "base")
        for k, vals in spec["one_factor"].items():
            for v in vals:
                add(*_mk(base, {k: v}))
    if not spec.get("grid") and not spec.get("one_factor"):
        add(LayerConfig(**base))
    for over in spec.get("extra") or []:
        add(*_mk(base, over))

    precs = spec.get("precisions")
    if precs:
        cfgs = [(replace(c, precision=p), n) for c, n in cfgs for p in precs]
        # de-duplicate again (one_factor may already contain precision variants)
        uniq, s2 = [], set()
        for c, n in cfgs:
            key = tuple(sorted(c.as_row().items()))
            if key not in s2:
                s2.add(key)
                uniq.append((c, n))
        cfgs = uniq

    runs = []
    for p in spec.get("passes", ["inference"]):
        for c, note in cfgs:
            runs.append({"cfg": c, "pass": p, "tag": run_tag(c, p), "note": note})
    return runs


def run_tag(c: LayerConfig, pass_type: str) -> str:
    fac = "" if not c.factorization else f"_{c.factorization}{c.rank:g}"
    return (f"N{c.N}_k{c.k}_C{c.C}_B{c.B}_L{c.n_layers}_{c.precision}{fac}"
            f"{'' if c.use_channel_mlp else '_nomlp'}_{pass_type[:3]}")


def select(runs: list[dict], pass_type: str | None = None, precision: str | None = None,
           only: list[str] | None = None) -> list[dict]:
    """Filter by pass, precision, and 'key=value' terms (e.g. ['N=128', 'k=16'])."""
    out = []
    for r in runs:
        c = r["cfg"]
        if pass_type and r["pass"] != pass_type:
            continue
        if precision and c.precision != precision:
            continue
        ok = True
        for term in only or []:
            k, v = term.split("=")
            if str(getattr(c, k)) != v:
                ok = False
        if ok:
            out.append(r)
    return out
