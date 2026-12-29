# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Python companion for ds_cpp_dispatch.so (E11 C++ TORCH_LIBRARY_IMPL Triton dispatcher).

On cold cache misses, executes the exact FlagGems Python op (so FlagTree compiles,
LibEntry caches, and coverage/provenance observers record normally), inspects the
resulting CompiledKernel ABI, and registers a zero-GIL LaunchPlan into C++.
"""

import atexit
import importlib
import logging

LOG = logging.getLogger("dsv4.flagos.cpp_dispatch")

# Must match enum OpId in ds_cpp_dispatch.cpp
OP_COPY_FLAT = 0
OP_COPY_GEN = 1
OP_COPY_BOOL = 2
OP_COPY_NARROW = 3
OP_FILL_SCALAR = 4
OP_FILL_TENSOR = 5
OP_ADD_TT = 6
OP_ADD_TS = 7
OP_SUB_TT = 8
OP_SUB_TS = 9
OP_CLAMP_MINMAX = 10
OP_CLAMP_MIN = 11
OP_CLAMP_MAX = 12
OP_FLOORDIV_TT = 13
OP_FLOORDIV_TS = 14
OP_GE_TT = 15
OP_GE_TS = 16
OP_LT_TT = 17
OP_LT_TS = 18
OP_TRUEDIV_TT = 19
OP_TRUEDIV_TS = 20
OP_REMAINDER_TT = 21
OP_REMAINDER_TS = 22
OP_WHERE_TTT = 23
OP_BITWISE_AND_TT = 24
OP_BITWISE_AND_TS = 25
OP_BITWISE_NOT = 26
OP_MASKED_FILL = 27
OP_INDEX_1D = 28
OP_INDEX_SEL_2D = 29
OP_INDEX_SEL_1D = 30

# Must match enum ArgSrc in ds_cpp_dispatch.cpp
ARG_TENSOR_0 = 0
ARG_TENSOR_1 = 1
ARG_TENSOR_2 = 2
ARG_OUT_0 = 3
ARG_SCALAR_0 = 4
ARG_SCALAR_1 = 5
ARG_NUMEL = 6
ARG_TILES_PER_CTA = 7
ARG_TILE_SIZE = 8
ARG_CONST_I64 = 9
ARG_DIM0 = 10
ARG_DIM1 = 11
ARG_STRIDE0 = 12
ARG_STRIDE1 = 13

# Must match enum TritonTy in ds_cpp_dispatch.cpp
_TY_MAP = {
    "i1": 1,
    "i8": 1,
    "i16": 2,
    "i32": 3,
    "i64": 4,
    "u1": 5,
    "u8": 5,
    "u16": 6,
    "u32": 7,
    "u64": 8,
    "fp16": 9,
    "bf16": 10,
    "fp32": 11,
    "f32": 11,
    "fp64": 12,
}

# Families handled directly in C++ TORCH_LIBRARY_IMPL(aten, CUDA, m)
CPP_ATEN_FAMILIES = frozenset(
    (
        "fill_",
        "add",
        "sub",
        "clamp",
        "clamp_",
        "floor_divide",
        "ge",
        "lt",
        "div_",
        "remainder",
        "bitwise_and",
        "bitwise_not",
        "masked_fill_",
        "where",
        "index",
        "index_select",
    )
)

_KEPT_KERNELS = []
_INSTALLED = False


def _triton_ty_id(ty):
    if not isinstance(ty, str):
        return None
    if ty == "constexpr":
        return -1
    if ty.startswith("*"):
        return 0  # TY_PTR
    return _TY_MAP.get(ty)


def _extract_kernel_meta(ck):
    if ck is None or not hasattr(ck, "metadata") or not hasattr(ck, "src"):
        return None
    meta = ck.metadata
    if getattr(meta, "global_scratch_size", 0) != 0:
        return None
    if getattr(meta, "profile_scratch_size", 0) != 0:
        return None
    if getattr(meta, "num_ctas", 1) != 1:
        return None
    ck._init_handles()
    func_ptr = int(ck.function)
    if func_ptr == 0:
        return None
    num_warps = int(meta.num_warps)
    shared_mem = int(meta.shared)
    src = ck.src
    sig = getattr(src, "signature", None)
    fn = getattr(src, "fn", None)
    if sig is None or fn is None or not hasattr(fn, "arg_names"):
        return None
    return func_ptr, num_warps, shared_mem, list(fn.arg_names), sig


def _build_positional_descs(arg_names, sig, pos_map):
    descs = []
    for idx, pname in enumerate(arg_names):
        ty = sig.get(pname, sig.get(idx))
        ty_id = _triton_ty_id(ty)
        if ty_id == -1:
            continue
        if ty_id is None:
            return None
        spec = pos_map.get(idx)
        if spec is None:
            return None
        src_kind, const_val = spec
        descs.append((src_kind, ty_id, const_val))
    return descs


def _build_rank1_descs(arg_names, sig, stride_pat_bits):
    st0 = 1 if (stride_pat_bits & 1) else 0
    st1 = 1 if (stride_pat_bits & 2) else 0
    st2 = 1 if (stride_pat_bits & 4) else 0
    name_map = {
        "in0_ptr": (ARG_TENSOR_0, 0),
        "in1_ptr": (ARG_TENSOR_1, 0),
        "in2_ptr": (ARG_TENSOR_2, 0),
        "out0_ptr": (ARG_OUT_0, 0),
        "val0": (ARG_SCALAR_0, 0),
        "val1": (ARG_SCALAR_1, 0),
        "in0_stride0": (ARG_CONST_I64, st0),
        "in1_stride0": (ARG_CONST_I64, st1),
        "in2_stride0": (ARG_CONST_I64, st2),
        "out0_stride0": (ARG_CONST_I64, 1),
        "s0": (ARG_NUMEL, 0),
        "num_tasks": (ARG_NUMEL, 0),
        "tiles_per_cta": (ARG_TILES_PER_CTA, 0),
        "tile_size0": (ARG_TILE_SIZE, 0),
    }
    descs = []
    for idx, pname in enumerate(arg_names):
        ty = sig.get(pname, sig.get(idx))
        ty_id = _triton_ty_id(ty)
        if ty_id == -1:
            continue
        if ty_id is None:
            return None
        spec = name_map.get(pname)
        if spec is None:
            if pname.endswith("_stride_order0"):
                spec = (ARG_CONST_I64, 0)
            else:
                return None
        src_kind, const_val = spec
        descs.append((src_kind, ty_id, const_val))
    return descs


class _CppDispatchHandler:
    def __init__(self, cpp_mod):
        self.cpp = cpp_mod
        self.copy_mod = importlib.import_module("ds_copy_disjoint")
        self.fg_copy = importlib.import_module("flag_gems.ops.copy")
        self.fg_fill = importlib.import_module("flag_gems.ops.fill")
        self.fg_add = importlib.import_module("flag_gems.ops.add")
        self.fg_sub = importlib.import_module("flag_gems.ops.sub")
        self.fg_clamp = importlib.import_module("flag_gems.ops.clamp")
        self.fg_div = importlib.import_module("flag_gems.ops.div")
        self.fg_rem = importlib.import_module("flag_gems.ops.remainder")
        self.fg_ge = importlib.import_module("flag_gems.ops.ge")
        self.fg_lt = importlib.import_module("flag_gems.ops.lt")
        self.fg_bw_and = importlib.import_module("flag_gems.ops.bitwise_and")
        self.fg_bw_not = importlib.import_module("flag_gems.ops.bitwise_not")
        self.fg_mfill = importlib.import_module("flag_gems.ops.masked_fill")
        self.fg_where = importlib.import_module("flag_gems.ops.where")
        self.tuners = importlib.import_module("ds_serving_tuners")

        self.pdf_by_op = {
            OP_COPY_GEN: self.fg_copy._copy_kernel,
            OP_COPY_BOOL: self.fg_copy._copy_to_bool_kernel,
            OP_COPY_NARROW: self.fg_copy._copy_to_narrow_int_kernel,
            OP_FILL_SCALAR: self.fg_fill.fill_scalar_func,
            OP_FILL_TENSOR: self.fg_fill.fill_tensor_func,
            OP_ADD_TT: self.fg_add.add_func,
            OP_ADD_TS: self.fg_add.add_func_tensor_scalar,
            OP_SUB_TT: self.fg_sub.sub_func,
            OP_SUB_TS: self.fg_sub.sub_func_tensor_scalar,
            OP_CLAMP_MINMAX: self.fg_clamp.clamp_func,
            OP_CLAMP_MIN: self.fg_clamp.clamp_func_min,
            OP_CLAMP_MAX: self.fg_clamp.clamp_func_max,
            OP_FLOORDIV_TT: self.fg_div.floor_div_func,
            OP_FLOORDIV_TS: self.fg_div.floor_div_func_tensor_scalar,
            OP_GE_TT: self.fg_ge.ge_func,
            OP_GE_TS: self.fg_ge.ge_func_scalar,
            OP_LT_TT: self.fg_lt.lt_func,
            OP_LT_TS: self.fg_lt.lt_func_scalar,
            OP_TRUEDIV_TT: self.fg_div.true_div_func,
            OP_TRUEDIV_TS: self.fg_div.true_div_func_tensor_scalar,
            OP_REMAINDER_TT: self.fg_rem.rem_tt,
            OP_REMAINDER_TS: self.fg_rem.rem_ts,
            OP_WHERE_TTT: self.fg_where.where_inner,
            OP_BITWISE_AND_TT: self.fg_bw_and.bitwise_and_func,
            OP_BITWISE_AND_TS: self.fg_bw_and.bitwise_and_func_scalar,
            OP_BITWISE_NOT: self.fg_bw_not.bitwise_not_func,
            OP_MASKED_FILL: self.fg_mfill.masked_fill_kernel,
        }
        self._bptr_snapshot = {}
        for oid, pdf in self.pdf_by_op.items():
            b = int(pdf.config.prefer_block_pointer)
            self._bptr_snapshot[oid] = b
            self.cpp.set_bptr(oid, b)

    def _sync_bptr_all(self):
        for oid, pdf in self.pdf_by_op.items():
            b = int(pdf.config.prefer_block_pointer)
            if self._bptr_snapshot.get(oid) != b:
                self._bptr_snapshot[oid] = b
                self.cpp.set_bptr(oid, b)

    def _maybe_register_rank1(
        self, op_id, key, stride_pat_bits, out_tensor, bptr_before
    ):
        pdf = self.pdf_by_op.get(op_id)
        if pdf is None:
            return
        bptr_after = int(pdf.config.prefer_block_pointer)
        if bptr_after != bptr_before:
            self._sync_bptr_all()
            return  # bptr changed mid-call; next call with updated bptr will register
        if key is None:
            return
        ck = getattr(pdf, "_dsv4_last_compiled", None)
        meta = _extract_kernel_meta(ck)
        if meta is None:
            return
        func_ptr, num_warps, shared_mem, arg_names, sig = meta
        descs = _build_rank1_descs(arg_names, sig, stride_pat_bits)
        if descs is None:
            return
        _KEPT_KERNELS.append(ck)
        out_dt = self.cpp.tensor_dtype_id(out_tensor)
        self.cpp.register_plan(
            key[0], key[1], func_ptr, num_warps, shared_mem, out_dt, 0, 0, descs
        )

    # --- Copy ---
    def on_copy_flat_miss(self, dst, src, non_blocking, key, numel):
        self.copy_mod._LAST_FLAT_COMPILED = None
        res = self.copy_mod.copy_(dst, src, non_blocking=non_blocking)
        ck = getattr(self.copy_mod, "_LAST_FLAT_COMPILED", None)
        meta = _extract_kernel_meta(ck)
        if meta is not None and key is not None:
            func_ptr, num_warps, shared_mem, arg_names, sig = meta
            descs = _build_positional_descs(
                arg_names,
                sig,
                {
                    0: (ARG_TENSOR_0, 0),
                    1: (ARG_OUT_0, 0),
                    2: (ARG_NUMEL, 0),
                },
            )
            if descs is not None:
                _KEPT_KERNELS.append(ck)
                self.cpp.register_plan(
                    key[0],
                    key[1],
                    func_ptr,
                    num_warps,
                    shared_mem,
                    self.cpp.tensor_dtype_id(dst),
                    0,
                    0,
                    descs,
                )
        return res

    def on_copy_cast_miss(self, dst, src, non_blocking, op_id, key):
        pdf = self.pdf_by_op[op_id]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        res = self.copy_mod.copy_(dst, src, non_blocking=non_blocking)
        self._maybe_register_rank1(op_id, key, 1, dst, bptr_before)
        return res

    def on_copy_fallback(self, dst, src, non_blocking):
        return self.copy_mod.copy_(dst, src, non_blocking=non_blocking)

    # --- Fill ---
    def on_fill_scalar_miss(self, self_t, value, key):
        pdf = self.pdf_by_op[OP_FILL_SCALAR]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        res = self.fg_fill.fill_scalar_(self_t, value)
        self._maybe_register_rank1(OP_FILL_SCALAR, key, 1, self_t, bptr_before)
        return res

    def on_fill_tensor_miss(self, self_t, value_t, key):
        pdf = self.pdf_by_op[OP_FILL_TENSOR]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        res = self.fg_fill.fill_tensor_(self_t, value_t)
        self._maybe_register_rank1(OP_FILL_TENSOR, key, 1, self_t, bptr_before)
        return res

    # --- Add / Sub / Sub.out ---
    def on_add_tt_miss(self, a, b, alpha, key, stride_pat):
        pdf = self.pdf_by_op[OP_ADD_TT]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        res = self.fg_add.add(a, b, alpha=alpha)
        self._maybe_register_rank1(OP_ADD_TT, key, stride_pat, res, bptr_before)
        return res

    def on_add_ts_miss(self, a, b_scalar, alpha, key):
        pdf = self.pdf_by_op[OP_ADD_TS]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        res = pdf(a, b_scalar, alpha)
        self._maybe_register_rank1(OP_ADD_TS, key, 1, res, bptr_before)
        return res

    def on_sub_tt_miss(self, a, b, alpha, key, stride_pat):
        pdf = self.pdf_by_op[OP_SUB_TT]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        res = self.fg_sub.sub(a, b, alpha=alpha)
        self._maybe_register_rank1(OP_SUB_TT, key, stride_pat, res, bptr_before)
        return res

    def on_sub_ts_miss(self, a, b_scalar, alpha, key):
        pdf = self.pdf_by_op[OP_SUB_TS]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        res = pdf(a, b_scalar, alpha)
        self._maybe_register_rank1(OP_SUB_TS, key, 1, res, bptr_before)
        return res

    def on_sub_out_miss(self, a, b, alpha, out, key, stride_pat):
        pdf = self.pdf_by_op[OP_SUB_TT]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        pdf(a, b, alpha, out0=out)
        self._maybe_register_rank1(OP_SUB_TT, key, stride_pat, out, bptr_before)
        return out

    # --- Clamp ---
    def on_clamp_miss(self, self_t, min_s, max_s, inplace, op_id, key):
        pdf = self.pdf_by_op.get(op_id)
        bptr_before = int(pdf.config.prefer_block_pointer) if pdf is not None else 1
        if pdf is not None:
            pdf._dsv4_last_compiled = None
        res = (
            self.fg_clamp.clamp_(self_t, min_s, max_s)
            if inplace
            else self.fg_clamp.clamp(self_t, min_s, max_s)
        )
        if pdf is not None:
            self._maybe_register_rank1(op_id, key, 1, res, bptr_before)
        return res

    def on_clamp_tensor_fallback(self, self_t, min_t, max_t, inplace):
        return (
            self.fg_clamp.clamp_tensor_(self_t, min_t, max_t)
            if inplace
            else self.fg_clamp.clamp_tensor(self_t, min_t, max_t)
        )

    # --- Generic binary TS / TT (floor_divide, ge, lt, div_, remainder, bitwise_and) ---
    def on_binary_ts_miss(self, op_id, a, b_scalar, inplace, key):
        pdf = self.pdf_by_op[op_id]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        if inplace:
            res = pdf(a, b_scalar, out0=a)
        else:
            if op_id == OP_FLOORDIV_TS:
                res = self.fg_div.floor_divide(a, b_scalar)
            elif op_id == OP_GE_TS:
                res = self.fg_ge.ge_scalar(a, b_scalar)
            elif op_id == OP_LT_TS:
                res = self.fg_lt.lt_scalar(a, b_scalar)
            elif op_id == OP_REMAINDER_TS:
                res = self.fg_rem.remainder(a, b_scalar)
            elif op_id == OP_BITWISE_AND_TS:
                res = self.fg_bw_and.bitwise_and_scalar(a, b_scalar)
            else:
                res = pdf(a, b_scalar)
        self._maybe_register_rank1(op_id, key, 1, res, bptr_before)
        return res

    def on_binary_tt_miss(self, op_id, a, b, inplace, key, stride_pat):
        pdf = self.pdf_by_op[op_id]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        if inplace:
            if op_id == OP_TRUEDIV_TT:
                res = self.fg_div.true_divide_(a, b)
            else:
                res = pdf(a, b, out0=a)
        else:
            if op_id == OP_FLOORDIV_TT:
                res = self.fg_div.floor_divide(a, b)
            elif op_id == OP_GE_TT:
                res = self.fg_ge.ge(a, b)
            elif op_id == OP_LT_TT:
                res = self.fg_lt.lt(a, b)
            elif op_id == OP_REMAINDER_TT:
                res = self.fg_rem.remainder(a, b)
            elif op_id == OP_BITWISE_AND_TT:
                res = self.fg_bw_and.bitwise_and_tensor(a, b)
            else:
                res = pdf(a, b)
        self._maybe_register_rank1(op_id, key, stride_pat, res, bptr_before)
        return res

    def on_div_mode_fallback(self, self_t, other, mode, is_scalar):
        return self.fg_div.div_mode_(self_t, other, rounding_mode=mode)

    def on_remainder_st_fallback(self, a_scalar, b_tensor):
        return self.fg_rem.remainder(a_scalar, b_tensor)

    def on_bitwise_and_st_fallback(self, a_scalar, b_tensor):
        return self.fg_bw_and.bitwise_and_scalar_tensor(a_scalar, b_tensor)

    def on_bitwise_not_miss(self, a, key):
        pdf = self.pdf_by_op[OP_BITWISE_NOT]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        res = self.fg_bw_not.bitwise_not(a)
        self._maybe_register_rank1(OP_BITWISE_NOT, key, 1, res, bptr_before)
        return res

    # --- Masked fill ---
    def on_masked_fill_miss(self, self_t, mask, value, key, stride_pat):
        pdf = self.pdf_by_op[OP_MASKED_FILL]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        res = self.fg_mfill.masked_fill_(self_t, mask, value)
        self._maybe_register_rank1(OP_MASKED_FILL, key, stride_pat, self_t, bptr_before)
        return res

    def on_masked_fill_tensor_fallback(self, self_t, mask, value_t):
        return self.fg_mfill.masked_fill_(self_t, mask, value_t)

    # --- Where ---
    def on_where_miss(self, cond, a, b, out, key, stride_pat):
        pdf = self.pdf_by_op[OP_WHERE_TTT]
        bptr_before = int(pdf.config.prefer_block_pointer)
        pdf._dsv4_last_compiled = None
        w_self_out = self.tuners._FAST_WHERE_FUNCS[1]
        res = w_self_out(cond, a, b, out=out)
        self._maybe_register_rank1(OP_WHERE_TTT, key, stride_pat, res, bptr_before)
        return res

    def on_where_scalar_other_fallback(self, cond, a, other):
        return self.tuners._FAST_WHERE_FUNCS[3](cond, a, other)

    def on_where_scalar_self_fallback(self, cond, a_scalar, b):
        return self.tuners._FAST_WHERE_FUNCS[2](cond, a_scalar, b)

    # --- Index (1D fastpath) ---
    def on_index_1d_miss(self, inp, idx, out, key):
        info = self.tuners.run_index_1d_and_capture(inp, idx, out)
        if info is not None and key is not None:
            ck, b0, b1 = info
            meta = _extract_kernel_meta(ck)
            if meta is not None:
                func_ptr, num_warps, shared_mem, arg_names, sig = meta
                descs = _build_positional_descs(
                    arg_names,
                    sig,
                    {
                        0: (ARG_TENSOR_0, 0),
                        1: (ARG_TENSOR_1, 0),
                        2: (ARG_OUT_0, 0),
                        3: (ARG_DIM0, 0),
                        4: (ARG_DIM1, 0),
                        5: (ARG_STRIDE0, 0),
                        6: (ARG_STRIDE1, 0),
                        7: (ARG_CONST_I64, 1),
                        8: (ARG_DIM1, 0),
                        9: (ARG_CONST_I64, 1),
                    },
                )
                if descs is not None:
                    _KEPT_KERNELS.append(ck)
                    self.cpp.register_plan(
                        key[0],
                        key[1],
                        func_ptr,
                        num_warps,
                        shared_mem,
                        self.cpp.tensor_dtype_id(out),
                        int(b0),
                        int(b1),
                        descs,
                    )
        return out

    def on_index_fallback(self, inp, indices):
        return self.tuners._FAST_INDEX(inp, indices)

    # --- Index select (1D & 2D dim=0) ---
    def on_index_sel_2d_miss(self, inp, idx, out, block, key):
        ck = self.tuners.run_index_sel_2d_and_capture(inp, idx, out, block)
        meta = _extract_kernel_meta(ck)
        if meta is not None and key is not None:
            func_ptr, num_warps, shared_mem, arg_names, sig = meta
            descs = _build_positional_descs(
                arg_names,
                sig,
                {
                    0: (ARG_TENSOR_0, 0),
                    1: (ARG_OUT_0, 0),
                    2: (ARG_DIM0, 0),
                    3: (ARG_DIM1, 0),
                    4: (ARG_TENSOR_1, 0),
                },
            )
            if descs is not None:
                _KEPT_KERNELS.append(ck)
                self.cpp.register_plan(
                    key[0],
                    key[1],
                    func_ptr,
                    num_warps,
                    shared_mem,
                    self.cpp.tensor_dtype_id(out),
                    int(block),
                    0,
                    descs,
                )
        return out

    def on_index_sel_1d_miss(self, inp, idx, out, bn, key):
        ck = self.tuners.run_index_sel_1d_and_capture(inp, idx, out, bn)
        meta = _extract_kernel_meta(ck)
        if meta is not None and key is not None:
            func_ptr, num_warps, shared_mem, arg_names, sig = meta
            descs = _build_positional_descs(
                arg_names,
                sig,
                {
                    0: (ARG_TENSOR_0, 0),
                    1: (ARG_OUT_0, 0),
                    2: (ARG_DIM0, 0),
                    3: (ARG_DIM1, 0),
                    4: (ARG_TENSOR_1, 0),
                    5: (ARG_NUMEL, 0),
                },
            )
            if descs is not None:
                _KEPT_KERNELS.append(ck)
                self.cpp.register_plan(
                    key[0],
                    key[1],
                    func_ptr,
                    num_warps,
                    shared_mem,
                    self.cpp.tensor_dtype_id(out),
                    int(bn),
                    0,
                    descs,
                )
        return out

    def on_index_sel_fallback(self, inp, dim, idx):
        return self.tuners._FAST_INDEX_SELECT(inp, dim, idx)


def install():
    global _INSTALLED
    if _INSTALLED:
        return None
    cpp_mod = importlib.import_module("ds_cpp_dispatch")
    handler = _CppDispatchHandler(cpp_mod)
    cpp_mod.set_handler(handler)
    atexit.register(cpp_mod.clear_caches)
    _INSTALLED = True
    LOG.warning(
        "DSV4 installed E11 C++ TORCH_LIBRARY_IMPL Triton dispatcher (34 ATen overloads)"
    )
    return cpp_mod
