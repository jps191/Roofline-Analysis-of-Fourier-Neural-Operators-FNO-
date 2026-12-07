"""NVTX instrumentation without touching neuraloperator source.

Two layers of NVTX ranges, both added from *our* code:
  * module ranges  "mod:<name>"   via forward pre/post hooks on submodules
                                  (convs.i, fno_skips.i, channel_mlp.i, ...)
  * op ranges      "op:<torch fn>" via a TorchFunctionMode that wraps every
                                  torch call made inside the layer
                                  (rfftn, fftshift, einsum, __setitem__, ...)

Neither changes what runs on the GPU. Both are host-side only. This is checked by
comparing Nsight Systems kernel lists with and without instrumentation
(scripts/trace_layer.py --nvtx none vs --nvtx ops).

Kernel -> component mapping (proposal "Component") is done afterwards in
collect.classify_kernel() from (innermost op range, module range, kernel name).
"""
from __future__ import annotations

import contextlib

import torch
from torch.overrides import TorchFunctionMode

_nvtx = torch.cuda.nvtx

# Ops that never launch a kernel: skip them to keep the trace readable.
_SILENT = {
    "__get__", "size", "dim", "ndim", "shape", "dtype", "device", "is_complex",
    "__getitem__", "view", "reshape", "view_as_real", "view_as_complex",
    "is_floating_point", "numel", "__len__", "__iter__", "__repr__", "__format__",
    "is_tensor", "stride", "storage_offset", "is_contiguous", "requires_grad",
    "data_ptr", "_is_view", "names", "layout", "__hash__", "__bool__", "__index__",
    "grad_fn", "_version", "is_leaf", "untyped_storage", "output_nr", "_base",
}


def _fn_name(func) -> str:
    name = getattr(func, "__name__", None)
    if name is None:
        name = getattr(func, "__qualname__", None) or str(func)
    return name


class NVTXOpMode(TorchFunctionMode):
    """Push an NVTX range around every torch-level call ("op:<name>")."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = _fn_name(func)
        if name in _SILENT:
            return func(*args, **kwargs)
        _nvtx.range_push(f"op:{name}")
        try:
            return func(*args, **kwargs)
        finally:
            _nvtx.range_pop()


def add_module_ranges(root: torch.nn.Module, depth: int = 2) -> list:
    """Hook submodules up to `depth` dots deep (e.g. 'blocks.convs.0')."""
    handles = []
    for name, mod in root.named_modules():
        if not name or name.count(".") >= depth + 1:
            continue
        label = f"mod:{name}"

        def pre(m, inp, _l=label):
            _nvtx.range_push(_l)

        def post(m, inp, out):
            _nvtx.range_pop()

        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(post))
    return handles


def wrap_contractions(root: torch.nn.Module) -> list:
    """Put one NVTX range "op:contract" around each SpectralConv contraction call.

    SpectralConv stores its contraction function as an instance attribute
    (self._contract = get_contract_fun(...)), so we wrap that attribute on the
    instance. The library source is untouched and the same function runs. The
    range covers everything the contraction launches: permute copies, the GEMM,
    and in mixed precision the weight cast and complex recombination.
    Returns a list of (module, original) for restore.
    """
    saved = []
    for mod in root.modules():
        fn = getattr(mod, "_contract", None)
        if fn is None or not callable(fn):
            continue

        def wrapped(*a, _fn=fn, **kw):
            _nvtx.range_push("op:contract")
            try:
                return _fn(*a, **kw)
            finally:
                _nvtx.range_pop()

        mod._contract = wrapped
        saved.append((mod, fn))
    return saved


@contextlib.contextmanager
def nvtx_range(label: str, enabled: bool = True):
    if enabled:
        _nvtx.range_push(label)
    try:
        yield
    finally:
        if enabled:
            _nvtx.range_pop()


@contextlib.contextmanager
def instrumented(module: torch.nn.Module, mode: str = "ops"):
    """mode: 'none' (no NVTX), 'modules' (module ranges), 'ops' (modules + ops + contract)."""
    handles = add_module_ranges(module) if mode in ("modules", "ops") else []
    saved = wrap_contractions(module) if mode == "ops" else []
    ctx = NVTXOpMode() if mode == "ops" else contextlib.nullcontext()
    try:
        with ctx:
            yield
    finally:
        for h in handles:
            h.remove()
        for mod, fn in saved:
            mod._contract = fn
