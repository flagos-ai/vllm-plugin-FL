# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Eliminate serving-time Triton autotuning and Python dispatch bottlenecks on C550 (v4):
1. index_select: eliminates catastrophic `assert (... for i in index)` torch.unbind([1024]) bug
   + direct CompiledKernel.run fastpaths for 1D and 2D dim=0 (preserving exact FlagGems kernels).
2. where: caches 0-D CUDA scalar tensors (no per-call H2D copy) + rank-1 PointwiseDynamic fastpath.
3. moe_sum: offline C550 serving configs + direct CompiledKernel.run fastpath (no torch.tensor([])).
4. index: zero-autotune policy across all modules + direct CompiledKernel.run 1D fastpath.
"""

import importlib
import logging

import torch
import triton
from ds_triton_fast import FastTritonKernel
from triton.runtime.jit import JITFunction

LOG = logging.getLogger("dsv4.flagos.serving_tuners")
_INSTALLED = False


def _unwrap_jit(obj):
    while not isinstance(obj, JITFunction):
        obj = obj.fn
    return obj


def _pick_index_config(tuner, _bench, configs, args, kwargs):
    """Deterministic zero-benchmark C550 config selection for _index_jit_function."""
    preferences = (
        {"BLOCK_SIZE0": 4, "BLOCK_SIZE1": 1024, "num_warps": 4, "num_stages": 2},
        {"BLOCK_SIZE0": 2, "BLOCK_SIZE1": 1024, "num_warps": 4, "num_stages": 2},
        {"BLOCK_SIZE0": 4, "BLOCK_SIZE1": 512, "num_warps": 4, "num_stages": 2},
        {"BLOCK_SIZE0": 1, "BLOCK_SIZE1": 1024, "num_warps": 4, "num_stages": 2},
    )
    candidates = [(cfg, cfg.all_kwargs()) for cfg in configs]
    for pref in preferences:
        for cfg, opts in candidates:
            if all(opts.get(k) == v for k, v in pref.items()):
                return cfg, {}
    return candidates[0][0], {}


def _bind_index_tuner_in_overload(overload, LibTuner):
    bound = 0
    for obj in overload.__globals__.values():
        fn = getattr(obj, "fn", None)
        while fn is not None:
            if isinstance(fn, LibTuner):
                fn.policy = lambda _b, cfgs, args, kwargs, _t=fn: _pick_index_config(
                    _t, _b, cfgs, args, kwargs
                )
                bound += 1
                break
            fn = getattr(fn, "fn", None)
    return bound


def _replace_fg_op(fg, attr_names, replacements):
    for pkg_name in (
        "_metax.ops",
        "flag_gems.runtime.backend._metax.ops",
        "flag_gems.ops",
    ):
        try:
            pkg = importlib.import_module(pkg_name)
        except ImportError:
            continue
        for attr in attr_names:
            cur = getattr(pkg, attr, None)
            if cur in replacements:
                setattr(pkg, attr, replacements[cur])
    for attr in attr_names:
        cur = getattr(fg, attr, None)
        if cur in replacements:
            setattr(fg, attr, replacements[cur])
    fg._FULL_CONFIG = tuple(
        (entry[0], replacements.get(entry[1], entry[1]), *entry[2:])
        for entry in fg._FULL_CONFIG
    )


def _install_moe_sum_configs():
    ms = importlib.import_module("flaggems_vllm.ops.moe_sum")
    fgv = importlib.import_module("flaggems_vllm")
    pair_by_topk = {
        6: triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
        8: triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=2),
        12: triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=2),
    }
    mt_b0 = triton.Config({"TOKENS": 4, "BLOCK_H": 256}, num_warps=4, num_stages=3)
    mt_b1_k6 = triton.Config({"TOKENS": 8, "BLOCK_H": 256}, num_warps=8, num_stages=3)
    mt_b1_k8 = triton.Config({"TOKENS": 1, "BLOCK_H": 1024}, num_warps=8, num_stages=3)

    pair_tuner = ms._moe_sum_pair_kernel
    mt_tuner = ms._moe_sum_mt_kernel
    gen_tuner = ms._moe_sum_general_kernel

    for dtype_str, elem_size in (
        ("torch.bfloat16", 2),
        ("torch.float16", 2),
        ("torch.float32", 4),
    ):
        for topk, cfg in pair_by_topk.items():
            pair_tuner.cache[(7168, topk, elem_size, dtype_str, dtype_str)] = cfg
        for topk in (6, 8, 12):
            mt_tuner.cache[(7168, topk, 0, elem_size, dtype_str, dtype_str)] = mt_b0
            b1_cfg = mt_b1_k6 if topk == 6 else mt_b1_k8
            mt_tuner.cache[(7168, topk, 1, elem_size, dtype_str, dtype_str)] = b1_cfg
            mt_tuner.cache[(7168, topk, 2, elem_size, dtype_str, dtype_str)] = b1_cfg

    pair_tuner.configs = [triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=2)]
    mt_tuner.configs = [mt_b0]
    gen_tuner.configs = [triton.Config({"BLOCK_SIZE": 512}, num_warps=8)]

    # Direct CompiledKernel.run fastpath for hot contiguous moe_sum (hidden==7168, topk in (6,8,12))
    raw_pair = _unwrap_jit(pair_tuner)
    raw_mt = _unwrap_jit(mt_tuner)
    orig_moe_sum = ms.moe_sum

    pair_launchers = {
        topk: (
            cfg.kwargs["BLOCK_SIZE"],
            FastTritonKernel(
                raw_pair, num_warps=cfg.num_warps, num_stages=cfg.num_stages
            ),
        )
        for topk, cfg in pair_by_topk.items()
    }
    mt_launchers = {
        (0, 6): (
            mt_b0.kwargs["TOKENS"],
            mt_b0.kwargs["BLOCK_H"],
            FastTritonKernel(
                raw_mt, num_warps=mt_b0.num_warps, num_stages=mt_b0.num_stages
            ),
        ),
        (0, 8): (
            mt_b0.kwargs["TOKENS"],
            mt_b0.kwargs["BLOCK_H"],
            FastTritonKernel(
                raw_mt, num_warps=mt_b0.num_warps, num_stages=mt_b0.num_stages
            ),
        ),
        (0, 12): (
            mt_b0.kwargs["TOKENS"],
            mt_b0.kwargs["BLOCK_H"],
            FastTritonKernel(
                raw_mt, num_warps=mt_b0.num_warps, num_stages=mt_b0.num_stages
            ),
        ),
        (1, 6): (
            mt_b1_k6.kwargs["TOKENS"],
            mt_b1_k6.kwargs["BLOCK_H"],
            FastTritonKernel(
                raw_mt, num_warps=mt_b1_k6.num_warps, num_stages=mt_b1_k6.num_stages
            ),
        ),
        (1, 8): (
            mt_b1_k8.kwargs["TOKENS"],
            mt_b1_k8.kwargs["BLOCK_H"],
            FastTritonKernel(
                raw_mt, num_warps=mt_b1_k8.num_warps, num_stages=mt_b1_k8.num_stages
            ),
        ),
        (1, 12): (
            mt_b1_k8.kwargs["TOKENS"],
            mt_b1_k8.kwargs["BLOCK_H"],
            FastTritonKernel(
                raw_mt, num_warps=mt_b1_k8.num_warps, num_stages=mt_b1_k8.num_stages
            ),
        ),
    }
    _FAST_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

    # Verify exact parameter order of raw_mt & raw_pair before enabling fastpath
    mt_ok = list(raw_mt.arg_names) == [
        "input_ptr",
        "output_ptr",
        "num_tokens",
        "hidden_size",
        "input_stride_token",
        "input_stride_topk",
        "output_stride_token",
        "token_bucket",
        "topk",
        "TOKENS",
        "BLOCK_H",
        "ELEM_SIZE",
    ]
    pair_ok = list(raw_pair.arg_names) == [
        "input_ptr",
        "output_ptr",
        "num_tokens",
        "topk",
        "hidden_size",
        "input_stride_token",
        "input_stride_topk",
        "output_stride_token",
        "BLOCK_SIZE",
        "ELEM_SIZE",
    ]

    if mt_ok and pair_ok:

        def fast_moe_sum(input: torch.Tensor, output: torch.Tensor):
            if (
                input.ndim == 3
                and output.ndim == 2
                and input.is_contiguous()
                and output.is_contiguous()
                and input.dtype == output.dtype
                and input.dtype in _FAST_DTYPES
                and input.device == output.device
                and input.is_cuda
            ):
                num_tokens, topk, hidden_size = input.shape
                if (
                    hidden_size == 7168
                    and output.shape == (num_tokens, hidden_size)
                    and topk in (6, 8, 12)
                ):
                    if num_tokens == 0:
                        return
                    dev_idx = input.device.index
                    elem_size = input.element_size()
                    in_s0 = topk * hidden_size
                    in_s1 = hidden_size
                    out_s0 = hidden_size
                    in_al = (input.data_ptr() & 15) == 0
                    out_al = (output.data_ptr() & 15) == 0
                    if num_tokens >= 128:
                        bucket = (
                            0 if num_tokens < 1024 else (1 if num_tokens < 8192 else 2)
                        )
                        cfg_key = (0 if bucket == 0 else 1, topk)
                        tokens_blk, block_h, launcher = mt_launchers[cfg_key]
                        gx = (hidden_size + block_h - 1) // block_h
                        gy = (num_tokens + tokens_blk - 1) // tokens_blk
                        key = (
                            dev_idx,
                            input.dtype,
                            in_al,
                            out_al,
                            num_tokens == 1,
                            (num_tokens & 15) == 0,
                            bucket,
                            topk,
                            tokens_blk,
                            block_h,
                            elem_size,
                        )
                        launcher.launch(
                            dev_idx,
                            gx,
                            gy,
                            1,
                            key,
                            input,
                            output,
                            num_tokens,
                            hidden_size,
                            in_s0,
                            in_s1,
                            out_s0,
                            bucket,
                            topk,
                            tokens_blk,
                            block_h,
                            elem_size,
                        )
                        return
                    else:
                        block_sz, launcher = pair_launchers[topk]
                        gy = (hidden_size + block_sz - 1) // block_sz
                        key = (
                            dev_idx,
                            input.dtype,
                            in_al,
                            out_al,
                            num_tokens == 1,
                            (num_tokens & 15) == 0,
                            topk,
                            block_sz,
                            elem_size,
                        )
                        launcher.launch(
                            dev_idx,
                            num_tokens,
                            gy,
                            1,
                            key,
                            input,
                            output,
                            num_tokens,
                            topk,
                            hidden_size,
                            in_s0,
                            in_s1,
                            out_s0,
                            block_sz,
                            elem_size,
                        )
                        return
            return orig_moe_sum(input, output)

        fast_moe_sum.__name__ = orig_moe_sum.__name__
        ms.moe_sum = fast_moe_sum
        fgv.moe_sum = fast_moe_sum
        LOG.warning("DSV4 installed direct CompiledKernel.run fastpath for moe_sum")
    else:
        LOG.warning(
            "DSV4 moe_sum arg_names mismatch (mt=%s, pair=%s); using offline configs only",
            raw_mt.arg_names,
            raw_pair.arg_names,
        )


def _install_index_select_fast():
    fg = importlib.import_module("flag_gems")
    mx_mod = importlib.import_module(
        "flag_gems.runtime.backend._metax.ops.index_select"
    )
    importlib.import_module("flag_gems.ops.index_select")

    raw_2d = _unwrap_jit(mx_mod.index_select_2d_opt_kernel)
    raw_nd = _unwrap_jit(mx_mod.index_select_kernel)
    l_2d = FastTritonKernel(raw_2d, num_warps=4)
    l_nd = FastTritonKernel(raw_nd, num_warps=4)
    dim_compress = mx_mod.dim_compress
    _empty = torch.empty

    def fast_index_select(inp, dim, index):
        ndim = inp.ndim
        if dim < 0:
            dim += ndim
        if index.ndim == 0:
            index = index.unsqueeze(0)
        index_len = index.numel()
        if index_len == 0:
            out_shape = list(inp.shape)
            out_shape[dim] = 0
            return _empty(out_shape, dtype=inp.dtype, device=inp.device)

        if not index.is_contiguous():
            index = index.contiguous()

        # Fast 2D dim=0 (e.g. aten::embedding [16160, 7168] with [16] or [1024] indices)
        if ndim == 2 and dim == 0 and inp.is_cuda and index.is_cuda:
            if not inp.is_contiguous():
                inp = inp.contiguous()
            N, M = inp.shape
            out = _empty((index_len, M), dtype=inp.dtype, device=inp.device)
            block = min(triton.next_power_of_2(M), 4096)
            dev_idx = inp.device.index
            key = (
                dev_idx,
                inp.dtype,
                index.dtype,
                block,
                (inp.data_ptr() & 15) == 0,
                (out.data_ptr() & 15) == 0,
                (index.data_ptr() & 15) == 0,
                M == 1,
                (M & 15) == 0,
                N == 1,
                (N & 15) == 0,
            )
            l_2d.launch(dev_idx, index_len, 1, 1, key, inp, out, M, N, index, block)
            return out

        # Fast 1D dim=0 (e.g. repeat_interleave [20] with [1024] indices — no dim_compress, no double alloc!)
        if ndim == 1 and dim == 0 and inp.is_cuda and index.is_cuda:
            if not inp.is_contiguous():
                inp = inp.contiguous()
            N = inp.shape[0]
            out = _empty((index_len,), dtype=inp.dtype, device=inp.device)
            bn = min(max(32, triton.next_power_of_2(index_len)), 512)
            gy = (index_len + bn - 1) // bn
            dev_idx = inp.device.index
            key = (
                dev_idx,
                inp.dtype,
                index.dtype,
                1,
                bn,
                (inp.data_ptr() & 15) == 0,
                (out.data_ptr() & 15) == 0,
                (index.data_ptr() & 15) == 0,
                N == 1,
                (N & 15) == 0,
                index_len == 1,
                (index_len & 15) == 0,
            )
            l_nd.launch(dev_idx, 1, gy, 1, key, inp, out, 1, N, index, index_len, 1, bn)
            return out

        # General path (without the buggy `assert (... for i in index)` torch.unbind call!)
        inp_c = dim_compress(inp, dim)
        N = inp.shape[dim]
        M = inp_c.numel() // N
        out_shape = list(inp_c.shape)
        out_shape[inp_c.ndim - 1] = index_len
        out = _empty(out_shape, dtype=inp_c.dtype, device=inp_c.device)
        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]),
            triton.cdiv(index_len, meta["BLOCK_N"]),
        )
        mx_mod.index_select_kernel[grid](inp_c, out, M, N, index, index_len)
        if dim != out.ndim - 1:
            order = [i for i in range(out.ndim - 1)]
            order.insert(dim, out.ndim - 1)
            return out.permute(order).contiguous()
        return out

    global _FAST_INDEX_SELECT, _INDEX_SEL_2D_LAUNCHER, _INDEX_SEL_1D_LAUNCHER
    fast_index_select.__name__ = "index_select"
    _FAST_INDEX_SELECT = fast_index_select
    _INDEX_SEL_2D_LAUNCHER = l_2d
    _INDEX_SEL_1D_LAUNCHER = l_nd
    mod_names = {
        "flag_gems.ops.index_select",
        "flag_gems.runtime.backend._metax.ops.index_select",
        "_metax.ops.index_select",
    }
    if hasattr(fg, "index_select") and getattr(fg.index_select, "__module__", None):
        mod_names.add(fg.index_select.__module__)
    replacements = {}
    for mname in sorted(mod_names):
        try:
            mod = importlib.import_module(mname)
        except ImportError:
            continue
        orig = getattr(mod, "index_select", None)
        if orig is not None:
            replacements[orig] = fast_index_select
            mod.index_select = fast_index_select
    if hasattr(fg, "index_select"):
        replacements[fg.index_select] = fast_index_select
    _replace_fg_op(fg, ("index_select",), replacements)
    LOG.warning(
        "DSV4 installed zero-unbind direct-run fastpath for index_select across %s",
        sorted(mod_names),
    )


def _install_where_fast():
    fg = importlib.import_module("flag_gems")
    wm = importlib.import_module("flag_gems.ops.where")
    where_inner = wm.where_inner
    orig_where_self_out = wm.where_self_out
    _Tensor = torch.Tensor
    _scalar_cache = {}
    _is_capturing = torch.cuda.is_current_stream_capturing

    def _get_cuda_scalar(val, dtype, device):
        key = (device.index, dtype, type(val), val)
        t = _scalar_cache.get(key)
        if t is not None:
            return t
        if len(_scalar_cache) < 256 and not _is_capturing():
            t = torch.tensor(val, dtype=dtype, device=device)
            _scalar_cache[key] = t
            return t
        return torch.tensor(val, dtype=dtype, device=device)

    def fast_where_self_out(condition, self, other, out=None):
        c_is_t = type(condition) is _Tensor
        a_is_t = type(self) is _Tensor
        b_is_t = type(other) is _Tensor
        if (
            c_is_t
            and condition.is_cuda
            and condition.dtype == torch.bool
            and condition.is_contiguous()
        ):
            dev = condition.device
            shape = condition.shape
            if (
                a_is_t
                and self.is_cuda
                and self.device == dev
                and self.shape == shape
                and self.is_contiguous()
            ):
                if b_is_t:
                    if (
                        other.is_cuda
                        and other.device == dev
                        and other.dtype == self.dtype
                        and (
                            (other.shape == shape and other.is_contiguous())
                            or other.ndim == 0
                        )
                    ):
                        if out is None:
                            out = torch.empty(shape, dtype=self.dtype, device=dev)
                        where_inner(condition, self, other, out0=out)
                        return out
                else:
                    # Scalar `other` (e.g. 0.0, -inf in PP3 sampler)
                    res_dt = (
                        self.dtype
                        if (
                            isinstance(other, int | float | bool)
                            and self.is_floating_point()
                        )
                        else torch.result_type(self, other)
                    )
                    if res_dt == self.dtype:
                        b_t = _get_cuda_scalar(other, res_dt, dev)
                        if out is None:
                            out = torch.empty(shape, dtype=res_dt, device=dev)
                        where_inner(condition, self, b_t, out0=out)
                        return out
            elif (
                b_is_t
                and not a_is_t
                and other.is_cuda
                and other.device == dev
                and other.shape == shape
                and other.is_contiguous()
            ):
                res_dt = (
                    other.dtype
                    if (
                        isinstance(self, int | float | bool)
                        and other.is_floating_point()
                    )
                    else torch.result_type(self, other)
                )
                if res_dt == other.dtype:
                    a_t = _get_cuda_scalar(self, res_dt, dev)
                    if out is None:
                        out = torch.empty(shape, dtype=res_dt, device=dev)
                    where_inner(condition, a_t, other, out0=out)
                    return out
        return orig_where_self_out(condition, self, other, out=out)

    def fast_where_self(condition, self, other):
        return fast_where_self_out(condition, self, other)

    def fast_where_scalar_self(condition, self, other):
        return fast_where_self_out(condition, self, other)

    def fast_where_scalar_other(condition, self, other):
        return fast_where_self_out(condition, self, other)

    global _FAST_WHERE_FUNCS
    _FAST_WHERE_FUNCS = (
        fast_where_self,
        fast_where_self_out,
        fast_where_scalar_self,
        fast_where_scalar_other,
    )
    replacements = {
        wm.where_self_out: fast_where_self_out,
        wm.where_self: fast_where_self,
        wm.where_scalar_self: fast_where_scalar_self,
        wm.where_scalar_other: fast_where_scalar_other,
    }
    fast_where_self_out.__name__ = "where_self_out"
    fast_where_self.__name__ = "where_self"
    fast_where_scalar_self.__name__ = "where_scalar_self"
    fast_where_scalar_other.__name__ = "where_scalar_other"
    wm.where_self_out = fast_where_self_out
    wm.where_self = fast_where_self
    wm.where_scalar_self = fast_where_scalar_self
    wm.where_scalar_other = fast_where_scalar_other
    _replace_fg_op(
        fg,
        ("where_self_out", "where_self", "where_scalar_self", "where_scalar_other"),
        replacements,
    )
    LOG.warning("DSV4 installed cached-scalar rank-1 fastpath for where")


def _patch_index_module(idx_mod, LibTuner, LibEntry, patched_cls_ids, replacements):
    def _make_index_call(mod, is_linearized):
        def _call(self, *args, **kwargs):
            if is_linearized:
                inp, start_dim, tensor_indices, out = args
                full_args = (inp, start_dim, tensor_indices)
            else:
                inp, tensor_indices, out = args
                full_args = (inp, tensor_indices)
            key = self.arg_key(*full_args)
            overload = self.overloads.get(key)
            if overload is None:
                code = mod.IndentedBuffer()
                if is_linearized:
                    code = mod.generate_linearized_code(
                        full_args,
                        "_index_linearized_wrapper",
                        "_index_linearized_jit_function",
                        code,
                    )
                    file_name = f"index_linearized_{key}.py"
                    mod_name = f"_gen_module_index_linearized_{key}"
                    wrapper_name = "_index_linearized_wrapper"
                else:
                    code = mod.generate_code(
                        full_args, "_index_wrapper", "_index_jit_function", code
                    )
                    file_name = f"index_{key}.py"
                    mod_name = f"_gen_module_rank_{key}"
                    wrapper_name = "_index_wrapper"
                file_path = mod.code_cache_dir() / file_name
                mod.write_atomic(file_path, code.getvalue())
                spec = importlib.util.spec_from_file_location(mod_name, file_path)
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
                overload = getattr(m, wrapper_name)
                _bind_index_tuner_in_overload(overload, LibTuner)
                self.overloads[key] = overload
            return overload(*args)

        return _call

    if hasattr(idx_mod, "_index_func"):
        for ov in idx_mod._index_func.overloads.values():
            _bind_index_tuner_in_overload(ov, LibTuner)
    if hasattr(idx_mod, "_linearized_adjacent_index_func"):
        for ov in idx_mod._linearized_adjacent_index_func.overloads.values():
            _bind_index_tuner_in_overload(ov, LibTuner)

    if (
        hasattr(idx_mod, "IndexFunction")
        and id(idx_mod.IndexFunction) not in patched_cls_ids
    ):
        patched_cls_ids.add(id(idx_mod.IndexFunction))
        idx_mod.IndexFunction.__call__ = _make_index_call(idx_mod, False)
    if (
        hasattr(idx_mod, "LinearizedAdjacentIndexFunction")
        and id(idx_mod.LinearizedAdjacentIndexFunction) not in patched_cls_ids
    ):
        patched_cls_ids.add(id(idx_mod.LinearizedAdjacentIndexFunction))
        idx_mod.LinearizedAdjacentIndexFunction.__call__ = _make_index_call(
            idx_mod, True
        )

    orig_index = getattr(idx_mod, "index", None)
    index_func = getattr(idx_mod, "_index_func", None)
    if (
        orig_index is not None
        and index_func is not None
        and not getattr(orig_index, "_dsv4_fast", False)
    ):
        _1d_state = {"k_lib": None, "cache": {}, "disabled": False}
        _Tensor = torch.Tensor
        _INT_IDX_DTYPES = (torch.int64, torch.int32)
        _empty = torch.empty
        _cur_dev = importlib.import_module(
            "flag_gems.runtime"
        ).torch_device_fn.current_device
        _get_stream = triton.runtime.driver.active.get_current_stream
        _rt_knobs = triton.knobs.runtime

        def fast_index(inp, indices):
            if (
                not _1d_state["disabled"]
                and inp.ndim == 1
                and inp.is_cuda
                and len(indices) == 1
            ):
                idx = indices[0]
                if (
                    type(idx) is _Tensor
                    and idx.ndim == 1
                    and idx.device == inp.device
                    and idx.dtype in _INT_IDX_DTYPES
                ):
                    m = idx.shape[0]
                    out = _empty((m,), dtype=inp.dtype, device=inp.device)
                    if inp.numel() == 0 or m == 0:
                        return out
                    in_s0 = inp.shape[0]
                    in_st0 = inp.stride(0)
                    idx_st0 = idx.stride(0)
                    out_st0 = 1
                    dev_idx = inp.device.index
                    k_lib = _1d_state["k_lib"]
                    if k_lib is not None and _cur_dev() == dev_idx:
                        dmask = k_lib.divisibility - 1
                        fkey = (
                            dev_idx,
                            inp.dtype,
                            idx.dtype,
                            (inp.data_ptr() & dmask) == 0,
                            (idx.data_ptr() & dmask) == 0,
                            (out.data_ptr() & dmask) == 0,
                            in_s0 == 1,
                            (in_s0 & dmask) == 0,
                            m == 1,
                            (m & dmask) == 0,
                            in_st0 == 1,
                            (in_st0 & dmask) == 0,
                            idx_st0 == 1,
                            (idx_st0 & dmask) == 0,
                        )
                        entry = _1d_state["cache"].get(fkey)
                        if entry is not None:
                            run_fn, fn_handle, pmeta, b0, b1 = entry
                            grid0 = (m + b0 - 1) // b0
                            run_fn(
                                grid0,
                                1,
                                1,
                                _get_stream(dev_idx),
                                fn_handle,
                                pmeta,
                                None,
                                _rt_knobs.launch_enter_hook,
                                _rt_knobs.launch_exit_hook,
                                inp,
                                idx,
                                out,
                                in_s0,
                                m,
                                in_st0,
                                idx_st0,
                                out_st0,
                                m,
                                1,
                                b0,
                                b1,
                            )
                            return out
                    before_keys = (
                        set(k_lib.kernel_cache[dev_idx].keys())
                        if k_lib is not None
                        else set()
                    )
                    index_func(inp, [idx], out)
                    if k_lib is None:
                        ov = index_func.overloads.get(
                            "inp_rank_1_indices_len_1_index_rank_1"
                        )
                        if ov is not None:
                            kl = ov.__globals__.get("_index_jit_function")
                            if (
                                isinstance(kl, LibEntry)
                                and (kl.divisibility & (kl.divisibility - 1)) == 0
                            ):
                                _1d_state["k_lib"] = kl
                                k_lib = kl
                            else:
                                _1d_state["disabled"] = True
                    if k_lib is not None:
                        dev_cache = k_lib.kernel_cache[dev_idx]
                        new_keys = [k for k in dev_cache if k not in before_keys]
                        cached = dev_cache[new_keys[-1]] if len(new_keys) == 1 else None
                        if cached is None:
                            launch_args = [
                                inp,
                                idx,
                                out,
                                in_s0,
                                m,
                                in_st0,
                                idx_st0,
                                out_st0,
                                m,
                                1,
                            ]
                            spec_args, dns_args, const_args = [], [], []
                            for i, v in enumerate(launch_args):
                                if i in k_lib.specialize_indices:
                                    spec_args.append(v)
                                elif i in k_lib.do_not_specialize_indices:
                                    dns_args.append(v)
                                else:
                                    const_args.append(v)
                            if getattr(k_lib, "_has_flagtune_tuner", False):
                                const_args.append(
                                    (
                                        "flagtune_dtypes",
                                        str(inp.dtype),
                                        str(idx.dtype),
                                        str(out.dtype),
                                    )
                                )
                            cached = dev_cache.get(
                                k_lib.key(spec_args, dns_args, const_args)
                            )
                        if cached is not None and not cached[4]:
                            compiled, constexprs = cached[0], cached[1]
                            b0 = constexprs.get("BLOCK_SIZE0")
                            b1 = constexprs.get("BLOCK_SIZE1")
                            if (
                                b0 is not None
                                and b1 is not None
                                and hasattr(compiled, "run")
                            ):
                                compiled._init_handles()
                                dmask = k_lib.divisibility - 1
                                fkey = (
                                    dev_idx,
                                    inp.dtype,
                                    idx.dtype,
                                    (inp.data_ptr() & dmask) == 0,
                                    (idx.data_ptr() & dmask) == 0,
                                    (out.data_ptr() & dmask) == 0,
                                    in_s0 == 1,
                                    (in_s0 & dmask) == 0,
                                    m == 1,
                                    (m & dmask) == 0,
                                    in_st0 == 1,
                                    (in_st0 & dmask) == 0,
                                    idx_st0 == 1,
                                    (idx_st0 & dmask) == 0,
                                )
                                _1d_state["cache"][fkey] = (
                                    compiled.run,
                                    compiled.function,
                                    compiled.packed_metadata,
                                    b0,
                                    b1,
                                )
                    return out
            return orig_index(inp, indices)

        fast_index.__name__ = orig_index.__name__
        fast_index._dsv4_fast = True
        idx_mod.index = fast_index
        replacements[orig_index] = fast_index
        global _FAST_INDEX, _INDEX_1D_STATE, _INDEX_1D_FUNC, _INDEX_LIBENTRY
        if (
            _FAST_INDEX is None
            or idx_mod.__name__.endswith("_metax.ops.index")
            or idx_mod.__name__ == "flag_gems.ops.index"
        ):
            _FAST_INDEX = fast_index
            _INDEX_1D_STATE = _1d_state
            _INDEX_1D_FUNC = index_func
            _INDEX_LIBENTRY = LibEntry


def _install_index_tuner():
    fg = importlib.import_module("flag_gems")
    le_mod = importlib.import_module("flag_gems.utils.libentry")
    LibTuner = le_mod.LibTuner
    LibEntry = le_mod.LibEntry

    mod_names = {"flag_gems.ops.index", "flag_gems.runtime.backend._metax.ops.index"}
    if hasattr(fg, "index") and getattr(fg.index, "__module__", None):
        mod_names.add(fg.index.__module__)

    patched_cls_ids = set()
    replacements = {}
    patched_mods = []
    for name in sorted(mod_names):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        _patch_index_module(mod, LibTuner, LibEntry, patched_cls_ids, replacements)
        patched_mods.append(name)

    if replacements:
        _replace_fg_op(fg, ("index",), replacements)

    LOG.warning(
        "DSV4 bound C550 zero-autotune serving policy + direct-run 1D fastpath for index modules: %s",
        patched_mods,
    )


_FAST_INDEX_SELECT = None
_FAST_WHERE_FUNCS = None
_FAST_INDEX = None
_INDEX_1D_STATE = None
_INDEX_1D_FUNC = None
_INDEX_LIBENTRY = None
_INDEX_SEL_2D_LAUNCHER = None
_INDEX_SEL_1D_LAUNCHER = None


def run_index_1d_and_capture(inp, idx, out):
    """Run exact FlagGems 1D index kernel into out and return (CompiledKernel, b0, b1) or None."""
    state = _INDEX_1D_STATE
    index_func = _INDEX_1D_FUNC
    LibEntry = _INDEX_LIBENTRY
    if state is None or index_func is None:
        res = _FAST_INDEX(inp, [idx])
        out.copy_(res)
        return None
    dev_idx = inp.device.index
    k_lib = state["k_lib"]
    before_keys = (
        set(k_lib.kernel_cache[dev_idx].keys()) if k_lib is not None else set()
    )
    index_func(inp, [idx], out)
    if k_lib is None:
        ov = index_func.overloads.get("inp_rank_1_indices_len_1_index_rank_1")
        if ov is not None:
            kl = ov.__globals__.get("_index_jit_function")
            if (
                isinstance(kl, LibEntry)
                and (kl.divisibility & (kl.divisibility - 1)) == 0
            ):
                state["k_lib"] = kl
                k_lib = kl
    if k_lib is None:
        return None
    dev_cache = k_lib.kernel_cache[dev_idx]
    new_keys = [k for k in dev_cache if k not in before_keys]
    cached = dev_cache[new_keys[-1]] if len(new_keys) == 1 else None
    if cached is None:
        in_s0 = inp.shape[0]
        m = idx.shape[0]
        in_st0 = inp.stride(0)
        idx_st0 = idx.stride(0)
        launch_args = [inp, idx, out, in_s0, m, in_st0, idx_st0, 1, m, 1]
        spec_args, dns_args, const_args = [], [], []
        for i, v in enumerate(launch_args):
            if i in k_lib.specialize_indices:
                spec_args.append(v)
            elif i in k_lib.do_not_specialize_indices:
                dns_args.append(v)
            else:
                const_args.append(v)
        if getattr(k_lib, "_has_flagtune_tuner", False):
            const_args.append(
                ("flagtune_dtypes", str(inp.dtype), str(idx.dtype), str(out.dtype))
            )
        cached = dev_cache.get(k_lib.key(spec_args, dns_args, const_args))
    if cached is not None and not cached[4]:
        compiled, constexprs = cached[0], cached[1]
        b0 = constexprs.get("BLOCK_SIZE0")
        b1 = constexprs.get("BLOCK_SIZE1")
        if b0 is not None and b1 is not None:
            return compiled, b0, b1
    return None


def run_index_sel_2d_and_capture(inp, idx, out, block):
    N, M = inp.shape
    index_len = idx.numel()
    dev_idx = inp.device.index
    key = (
        dev_idx,
        inp.dtype,
        idx.dtype,
        block,
        (inp.data_ptr() & 15) == 0,
        (out.data_ptr() & 15) == 0,
        (idx.data_ptr() & 15) == 0,
        M == 1,
        (M & 15) == 0,
        N == 1,
        (N & 15) == 0,
    )
    _INDEX_SEL_2D_LAUNCHER.launch(
        dev_idx, index_len, 1, 1, key, inp, out, M, N, idx, block
    )
    return _INDEX_SEL_2D_LAUNCHER.last_compiled


def run_index_sel_1d_and_capture(inp, idx, out, bn):
    N = inp.shape[0]
    index_len = idx.numel()
    gy = (index_len + bn - 1) // bn
    dev_idx = inp.device.index
    key = (
        dev_idx,
        inp.dtype,
        idx.dtype,
        1,
        bn,
        (inp.data_ptr() & 15) == 0,
        (out.data_ptr() & 15) == 0,
        (idx.data_ptr() & 15) == 0,
        N == 1,
        (N & 15) == 0,
        index_len == 1,
        (index_len & 15) == 0,
    )
    _INDEX_SEL_1D_LAUNCHER.launch(
        dev_idx, 1, gy, 1, key, inp, out, 1, N, idx, index_len, 1, bn
    )
    return _INDEX_SEL_1D_LAUNCHER.last_compiled


def install_aten_libraries():
    """Register fast index_select, where, and index directly on aten CUDA dispatch key."""
    libs = []
    lib = torch.library.Library("aten", "IMPL")
    if _FAST_INDEX_SELECT is not None:
        lib.impl("index_select", _FAST_INDEX_SELECT, "CUDA")
    if _FAST_WHERE_FUNCS is not None:
        w_self, w_self_out, w_s_self, w_s_other = _FAST_WHERE_FUNCS
        lib.impl("where.self", w_self, "CUDA")
        lib.impl("where.self_out", w_self_out, "CUDA")
        lib.impl("where.ScalarSelf", w_s_self, "CUDA")
        lib.impl("where.ScalarOther", w_s_other, "CUDA")
    if _FAST_INDEX is not None:
        lib.impl("index.Tensor", _FAST_INDEX, "CUDA")
    libs.append(lib)
    LOG.warning(
        "DSV4 registered direct aten CUDA impls for index_select, where, and index"
    )
    return libs


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    _install_moe_sum_configs()
    _install_index_tuner()
    _install_index_select_fast()
    _install_where_fast()
    _INSTALLED = True
