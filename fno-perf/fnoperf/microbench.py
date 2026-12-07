"""Measured roofline ceilings without installing anything (Phase 3).

The Empirical Roofline Toolkit needs Linux + nvcc. Instead we compile small CUDA
kernels at runtime with NVRTC (shipped inside the PyTorch wheel) and launch them
through the CUDA driver API (shipped with the NVIDIA driver), via ctypes. They
run on PyTorch's current stream and are timed with CUDA events.

Kernels (all FP32, non-tensor-core):
  read_bw  : grid-stride streaming read of a buffer, repeated `reps` times.
             Loads use __ldcg (cache in L2 only, bypass L1), so a buffer smaller
             than L2 measures L2 bandwidth and a large buffer measures DRAM.
  copy_bw  : grid-stride copy (read + write, __ldcg/__stcg).
  fma_peak : 8 independent FMA chains per thread, unrolled; FLOP = 2 per FMA.
Portable: works on Linux too (libnvrtc.so / libcuda.so).
"""
from __future__ import annotations

import ctypes
import glob
import os
import sys
from pathlib import Path

import torch

SRC = r"""
extern "C" __global__ void read_bw(const float4* __restrict__ a, unsigned long long n4, int reps, float* out) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    unsigned long long tid = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (int r = 0; r < reps; ++r) {
        for (unsigned long long i = tid; i < n4; i += stride) {
            float4 v = __ldcg(a + i);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    float s = acc.x + acc.y + acc.z + acc.w;
    if (s == -1.2345e30f) out[0] = s;   // never true; keeps the loads alive
}

// Same, but 4 independent loads in flight per thread (more memory-level parallelism).
extern "C" __global__ void read_bw_ilp4(const float4* __restrict__ a, unsigned long long n4, int reps, float* out) {
    float4 c0 = make_float4(0.f,0.f,0.f,0.f), c1 = c0, c2 = c0, c3 = c0;
    unsigned long long tid = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (int r = 0; r < reps; ++r) {
        unsigned long long i = tid;
        for (; i + 3 * stride < n4; i += 4 * stride) {
            float4 v0 = __ldcg(a + i), v1 = __ldcg(a + i + stride);
            float4 v2 = __ldcg(a + i + 2 * stride), v3 = __ldcg(a + i + 3 * stride);
            c0.x += v0.x; c0.y += v0.y; c0.z += v0.z; c0.w += v0.w;
            c1.x += v1.x; c1.y += v1.y; c1.z += v1.z; c1.w += v1.w;
            c2.x += v2.x; c2.y += v2.y; c2.z += v2.z; c2.w += v2.w;
            c3.x += v3.x; c3.y += v3.y; c3.z += v3.z; c3.w += v3.w;
        }
        for (; i < n4; i += stride) { float4 v = __ldcg(a + i); c0.x += v.x; c0.y += v.y; c0.z += v.z; c0.w += v.w; }
    }
    float s = c0.x + c1.y + c2.z + c3.w + c0.w + c1.x + c2.y + c3.z;
    if (s == -1.2345e30f) out[0] = s;
}

extern "C" __global__ void copy_bw(const float4* __restrict__ a, float4* __restrict__ b, unsigned long long n4, int reps) {
    unsigned long long tid = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (int r = 0; r < reps; ++r)
        for (unsigned long long i = tid; i < n4; i += stride)
            __stcg(b + i, __ldcg(a + i));
}

extern "C" __global__ void fma_peak(float* out, int iters, float b, float c) {
    float a0 = threadIdx.x * 1e-3f, a1 = a0 + 1.f, a2 = a0 + 2.f, a3 = a0 + 3.f;
    float a4 = a0 + 4.f, a5 = a0 + 5.f, a6 = a0 + 6.f, a7 = a0 + 7.f;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            a0 = fmaf(a0, b, c); a1 = fmaf(a1, b, c); a2 = fmaf(a2, b, c); a3 = fmaf(a3, b, c);
            a4 = fmaf(a4, b, c); a5 = fmaf(a5, b, c); a6 = fmaf(a6, b, c); a7 = fmaf(a7, b, c);
        }
    }
    float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    if (s == -1.2345e30f) out[0] = s;
}
"""
FMA_PER_ITER_PER_THREAD = 8 * 16


def _load_nvrtc():
    if sys.platform == "win32":
        libdir = Path(torch.__file__).parent / "lib"
        cands = sorted(glob.glob(str(libdir / "nvrtc64_*.dll")))
        cands = [c for c in cands if ".alt." not in c] + cands
        os.add_dll_directory(str(libdir))
        return ctypes.WinDLL(cands[0])
    for name in ("libnvrtc.so", "libnvrtc.so.12"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    hits = glob.glob(str(Path(torch.__file__).parent.parent / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so*"))
    return ctypes.CDLL(hits[0])


def _load_driver():
    return ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")


class Kernels:
    def __init__(self):
        torch.cuda.init()
        torch.zeros(1, device="cuda")  # make sure the primary context exists and is current
        self.nvrtc, self.cu = _load_nvrtc(), _load_driver()
        major, minor = torch.cuda.get_device_capability()
        prog = ctypes.c_void_p()
        self._chk_nvrtc(self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), SRC.encode(), b"mb.cu", 0, None, None))
        opts = [f"--gpu-architecture=compute_{major}{minor}".encode()]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = self.nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        if rc != 0:
            n = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
            log = ctypes.create_string_buffer(n.value)
            self.nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC compile failed:\n" + log.value.decode(errors="replace"))
        n = ctypes.c_size_t()
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(n))
        ptx = ctypes.create_string_buffer(n.value)
        self.nvrtc.nvrtcGetPTX(prog, ptx)
        self.ptx = ptx.value.decode()
        self.mod = ctypes.c_void_p()
        self._chk(self.cu.cuModuleLoadData(ctypes.byref(self.mod), ptx))
        self.fn = {}
        for name in ("read_bw", "read_bw_ilp4", "copy_bw", "fma_peak"):
            f = ctypes.c_void_p()
            self._chk(self.cu.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()))
            self.fn[name] = f

    @staticmethod
    def _chk_nvrtc(rc):
        if rc != 0:
            raise RuntimeError(f"NVRTC error {rc}")

    def _chk(self, rc):
        if rc != 0:
            s = ctypes.c_char_p()
            self.cu.cuGetErrorString(rc, ctypes.byref(s))
            raise RuntimeError(f"CUDA driver error {rc}: {s.value}")

    def launch(self, name, grid, block, args):
        """args: list of ctypes scalars (c_void_p for pointers)."""
        params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self._chk(self.cu.cuLaunchKernel(self.fn[name], grid, 1, 1, block, 1, 1, 0, stream, params, None))


def _time(fn, warmup=3, iters=10) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / 1e3)  # seconds
    return out


def default_grid() -> tuple[int, int]:
    p = torch.cuda.get_device_properties(0)
    threads_per_sm = getattr(p, "max_threads_per_multi_processor", 1536)
    block = 256
    return p.multi_processor_count * max(1, threads_per_sm // block), block


def read_bandwidth(k: Kernels, nbytes: int, target_bytes: float = 4e9, iters=10,
                   kernel: str = "read_bw_ilp4", grid_mult: float = 1.0) -> dict:
    """Streaming-read bandwidth for a working set of `nbytes` (repeated to move ~target_bytes)."""
    n4 = nbytes // 16
    a = torch.ones(n4 * 4, device="cuda", dtype=torch.float32)
    out = torch.zeros(1, device="cuda")
    reps = max(1, int(target_bytes // (n4 * 16)))
    grid, block = default_grid()
    grid = max(1, int(grid * grid_mult))
    args = [ctypes.c_void_p(a.data_ptr()), ctypes.c_ulonglong(n4), ctypes.c_int(reps), ctypes.c_void_p(out.data_ptr())]
    ts = _time(lambda: k.launch(kernel, grid, block, args), iters=iters)
    moved = n4 * 16 * reps
    return {"kind": "read", "kernel": kernel, "grid": grid, "working_set_bytes": n4 * 16, "reps": reps, "bytes_moved": moved,
            "GBps_best": moved / min(ts) / 1e9, "GBps_median": moved / sorted(ts)[len(ts) // 2] / 1e9}


def copy_bandwidth(k: Kernels, nbytes: int, target_bytes: float = 4e9, iters=10) -> dict:
    """Copy bandwidth counting read + write bytes. Working set = 2 * nbytes."""
    n4 = nbytes // 16
    a = torch.ones(n4 * 4, device="cuda")
    b = torch.empty_like(a)
    reps = max(1, int(target_bytes // (2 * n4 * 16)))
    grid, block = default_grid()
    args = [ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(b.data_ptr()), ctypes.c_ulonglong(n4), ctypes.c_int(reps)]
    ts = _time(lambda: k.launch("copy_bw", grid, block, args), iters=iters)
    moved = 2 * n4 * 16 * reps
    return {"kind": "copy", "working_set_bytes": 2 * n4 * 16, "reps": reps, "bytes_moved": moved,
            "GBps_best": moved / min(ts) / 1e9, "GBps_median": moved / sorted(ts)[len(ts) // 2] / 1e9}


def fma_peak(k: Kernels, iters_inner: int = 4096, iters=10) -> dict:
    grid, block = default_grid()
    out = torch.zeros(1, device="cuda")
    args = [ctypes.c_void_p(out.data_ptr()), ctypes.c_int(iters_inner), ctypes.c_float(0.9999), ctypes.c_float(1e-4)]
    ts = _time(lambda: k.launch("fma_peak", grid, block, args), iters=iters)
    flops = 2.0 * FMA_PER_ITER_PER_THREAD * iters_inner * grid * block
    return {"kind": "fp32_fma", "flops": flops, "TFLOPs_best": flops / min(ts) / 1e12,
            "TFLOPs_median": flops / sorted(ts)[len(ts) // 2] / 1e12, "grid": grid, "block": block}


def gemm_peak(dtype: torch.dtype, tf32: bool = False, n: int = 8192, iters=10) -> dict:
    """Practical tensor-core ceiling from a large cuBLAS GEMM (for TF32/mixed context only)."""
    old = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    c = torch.empty(n, n, device="cuda", dtype=dtype)
    ts = _time(lambda: torch.mm(a, b, out=c), iters=iters)
    torch.backends.cuda.matmul.allow_tf32 = old[0]
    torch.set_float32_matmul_precision(old[1])
    flops = 2.0 * n ** 3
    return {"kind": f"gemm_{'tf32' if tf32 else str(dtype).replace('torch.', '')}",
            "TFLOPs_best": flops / min(ts) / 1e12, "TFLOPs_median": flops / sorted(ts)[len(ts) // 2] / 1e12}
