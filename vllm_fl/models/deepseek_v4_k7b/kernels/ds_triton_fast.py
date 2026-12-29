# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Shared ultra-low-overhead CompiledKernel.run launcher for @triton.jit kernels."""

import torch
import triton

_GET_STREAM = triton.runtime.driver.active.get_current_stream
_RT_KNOBS = triton.knobs.runtime
_CUR_DEV = torch.cuda.current_device
_Tensor = torch.Tensor


class FastTritonKernel:
    """Caches Triton CompiledKernel handles and invokes ck.run(...) directly.

    All positional arguments (tensors, runtime scalars, and constexprs) must be
    passed positionally in exact kernel parameter order.
    """

    __slots__ = ("jit_fn", "num_warps", "num_stages", "cache", "last_compiled")

    def __init__(self, jit_fn, num_warps=4, num_stages=None):
        self.jit_fn = jit_fn
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.cache = {}
        self.last_compiled = None

    def launch(self, dev_idx, gx, gy, gz, key, *args):
        if _CUR_DEV() == dev_idx:
            entry = self.cache.get(key)
            if entry is not None:
                run_fn, fn_handle, pmeta, ck = entry
                self.last_compiled = ck
                run_fn(
                    gx,
                    gy,
                    gz,
                    _GET_STREAM(dev_idx),
                    fn_handle,
                    pmeta,
                    None,
                    _RT_KNOBS.launch_enter_hook,
                    _RT_KNOBS.launch_exit_hook,
                    *args,
                )
                return
            kw = {"num_warps": self.num_warps}
            if self.num_stages is not None:
                kw["num_stages"] = self.num_stages
            ck = self.jit_fn[(gx, gy, gz)](*args, **kw)
            self.last_compiled = ck
            if ck is not None and hasattr(ck, "run"):
                ck._init_handles()
                self.cache[key] = (ck.run, ck.function, ck.packed_metadata, ck)
            return
        with torch.cuda.device(dev_idx):
            kw = {"num_warps": self.num_warps}
            if self.num_stages is not None:
                kw["num_stages"] = self.num_stages
            self.last_compiled = self.jit_fn[(gx, gy, gz)](*args, **kw)
