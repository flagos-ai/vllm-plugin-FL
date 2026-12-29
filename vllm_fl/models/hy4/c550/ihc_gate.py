# SPDX-License-Identifier: Apache-2.0
"""Use the C550 FP32 gate projection for the HY4 Final decode profile."""

import ctypes as ct
import logging
import os
import threading
from functools import lru_cache

import torch

_state = threading.local()
_alpha = ct.c_float(1)
_beta = ct.c_float(0)


def _check(status, op):
    if status:
        raise RuntimeError(f"{op} failed with mcBLAS status {status}")


@lru_cache(maxsize=1)
def _lib():
    lib = ct.CDLL("/opt/maca/lib/libmcblas.so")
    ptr, i = ct.c_void_p, ct.c_int
    lib.mcblasCreate.argtypes = [ct.POINTER(ptr)]
    lib.mcblasSetMathMode.argtypes = [ptr, i]
    lib.mcblasSetStream.argtypes = [ptr, ptr]
    lib.mcblasDestroy.argtypes = [ptr]
    lib.mcblasSgemm.argtypes = [
        ptr,
        i,
        i,
        i,
        i,
        i,
        ptr,
        ptr,
        i,
        ptr,
        i,
        ptr,
        ptr,
        i,
    ]
    return lib


class _Handle:
    def __init__(self):
        self.lib = _lib()
        self.value = ct.c_void_p()
        self.stream = None
        _check(self.lib.mcblasCreate(ct.byref(self.value)), "mcblasCreate")
        _check(self.lib.mcblasSetMathMode(self.value, 0), "mcblasSetMathMode")

    def __del__(self):
        if getattr(self, "value", None):
            self.lib.mcblasDestroy(self.value)


def decode_gate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Apply exactly the Final FP32 small iHC SGEMM, with a per-thread handle."""
    if not (
        x.is_cuda
        and x.ndim == 2
        and 1 <= x.shape[0] <= 64
        and x.shape[1] == 24576
        and weight.shape == (8, 24576)
        and x.dtype == weight.dtype == torch.float32
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        return torch.nn.functional.linear(x, weight)
    rows, width = x.shape
    n = weight.shape[0]
    out = x.new_empty((rows, n))
    with torch.cuda.device(x.device):
        if not hasattr(_state, "handles"):
            _state.handles = {}
        handle = _state.handles.get(x.device)
        if handle is None:
            handle = _Handle()
            _state.handles[x.device] = handle
            if os.environ.get("VLLM_FL_HY4_LOG_GATE") == "1":
                logging.getLogger(__name__).warning(
                    "HY4 iHC mcBLAS decode path selected: rows=%s device=%s",
                    rows,
                    x.device,
                )
        stream = torch.cuda.current_stream().cuda_stream
        lib = handle.lib
        if handle.stream != stream:
            _check(lib.mcblasSetStream(handle.value, stream), "mcblasSetStream")
            handle.stream = stream
        # The [n, rows] column-major result aliases [rows, n] row-major.
        _check(
            lib.mcblasSgemm(
                handle.value,
                1,
                0,
                n,
                rows,
                width,
                ct.byref(_alpha),
                weight.data_ptr(),
                width,
                x.data_ptr(),
                width,
                ct.byref(_beta),
                out.data_ptr(),
                n,
            ),
            "mcblasSgemm",
        )
    return out
