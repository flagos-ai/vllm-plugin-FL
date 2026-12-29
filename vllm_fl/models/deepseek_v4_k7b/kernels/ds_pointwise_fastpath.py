# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Low-overhead direct CompiledKernel.run fast path for FlagGems PointwiseDynamic ops (v4).

Preserves the exact FlagGems/FlagTree compiled rank-1 GPU kernels and semantics
while eliminating per-call Python/C++ wrapper overhead:
- Tracks dynamic CodeGenConfig mutations (e.g. prefer_block_pointer flipping to False
  after a >2^31-element tensor like KV cache init) per-variant so fast_cache hits 100%.
- Supports both same-shape contiguous tensors AND 0-dim CUDA tensor broadcasts
  (in1_stride0 = 0 in the exact same rank-1 FlagGems kernel).
- Calls CompiledKernel.run(...) directly on cache hits (bypassing __getitem__ closure,
  _init_handles, get_current_device, and launch_metadata dict allocation).
"""

import importlib
import logging

import torch
import triton

LOG = logging.getLogger("dsv4.flagos.pointwise_fast")

_INT32_MAX = (1 << 31) - 1
_MAX_TILE = 2048
_MAX_CTAS = 65536
_INSTALLED = False

_REAL_DTYPES = frozenset(
    (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    )
)


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _scalar_spec(val):
    t = type(val)
    if t is int:
        if -(1 << 31) <= val <= _INT32_MAX:
            return "i32"
        if (1 << 63) <= val <= (1 << 64) - 1:
            return "u64"
        return "i64"
    return t


def _find_rank1_libentry(overload, LibEntry):
    matches = [
        obj
        for name, obj in overload.__globals__.items()
        if isinstance(obj, LibEntry) and name.endswith("_kernel_rank_1")
    ]
    return matches[0] if len(matches) == 1 else None


def _build_param_plan(k_lib, n_args, tensor_pos, scalar_pos, stride_pat):
    """Build deterministic launch argument plan + direct CompiledKernel.run launcher."""
    params = list(k_lib.signature.parameters.keys())
    in_tensor_map = {}
    in_stride_map = {}
    in_scalar_map = {}
    t_idx = 0
    s_idx = 0
    for pos in range(n_args):
        if pos in tensor_pos:
            in_tensor_map[f"in{t_idx}_ptr"] = pos
            in_stride_map[f"in{t_idx}_stride0"] = stride_pat[t_idx]
            t_idx += 1
        elif pos in scalar_pos:
            in_scalar_map[f"val{s_idx}"] = pos
            s_idx += 1
        else:
            return None

    plan = []
    exprs = []
    for name in params:
        if name in in_tensor_map:
            ref = in_tensor_map[name]
            plan.append(("in_tensor", ref))
            exprs.append(f"args[{ref}]")
        elif name in in_scalar_map:
            ref = in_scalar_map[name]
            plan.append(("in_scalar", ref))
            exprs.append(f"args[{ref}]")
        elif name == "out0_ptr":
            plan.append(("out0", 0))
            exprs.append("out0")
        elif name in in_stride_map:
            st = in_stride_map[name]
            plan.append(("const", st))
            exprs.append(str(st))
        elif name == "out0_stride0":
            plan.append(("const", 1))
            exprs.append("1")
        elif name.endswith("_stride_order0"):
            plan.append(("const", 0))
            exprs.append("0")
        elif name == "s0" or name == "num_tasks":
            plan.append(("numel", 0))
            exprs.append("numel")
        elif name == "tiles_per_cta":
            plan.append(("tiles_per_cta", 0))
            exprs.append("tiles_per_cta")
        elif name == "tile_size0":
            plan.append(("tile_size", 0))
            exprs.append("tile_size")
        elif name == "one_tile_per_cta":
            plan.append(("one_tile_per_cta", 0))
            exprs.append("one_tile_per_cta")
        else:
            return None

    spec_scalar_positions = frozenset(
        ref
        for idx, (kind, ref) in enumerate(plan)
        if kind == "in_scalar" and idx in k_lib.specialize_indices
    )
    src = (
        "def _launch(run_fn, fn_handle, pmeta, gx, stream, lhook, ehook, "
        "args, out0, numel, tiles_per_cta, tile_size, one_tile_per_cta):\n"
        "    run_fn(gx, 1, 1, stream, fn_handle, pmeta, None, lhook, ehook, "
        f"{', '.join(exprs)})\n"
    )
    ns = {}
    exec(src, ns)
    return tuple(plan), spec_scalar_positions, ns["_launch"]


def _materialize_launch_args(
    plan, args, out0, numel, tiles_per_cta, tile_size, one_tile_per_cta
):
    out = []
    for kind, ref in plan:
        if kind == "in_tensor" or kind == "in_scalar":
            out.append(args[ref])
        elif kind == "out0":
            out.append(out0)
        elif kind == "const":
            out.append(ref)
        elif kind == "numel":
            out.append(numel)
        elif kind == "tiles_per_cta":
            out.append(tiles_per_cta)
        elif kind == "tile_size":
            out.append(tile_size)
        elif kind == "one_tile_per_cta":
            out.append(one_tile_per_cta)
    return out


def install():
    global _INSTALLED
    if _INSTALLED:
        return None

    pd_mod = importlib.import_module("flag_gems.utils.pointwise_dynamic")
    le_mod = importlib.import_module("flag_gems.utils.libentry")
    su_mod = importlib.import_module("flag_gems.utils.shape_utils")
    tp_mod = importlib.import_module("flag_gems.utils.type_utils")
    rt_mod = importlib.import_module("flag_gems.runtime")
    fill_mod = importlib.import_module("flag_gems.ops.fill")

    PDF = pd_mod.PointwiseDynamicFunction
    LibEntry = le_mod.LibEntry
    type_promotion = tp_mod.type_promotion
    torch_device_fn = rt_mod.torch_device_fn
    cur_dev_fn = torch_device_fn.current_device
    get_stream = triton.runtime.driver.active.get_current_stream
    rt_knobs = triton.knobs.runtime
    orig_call = PDF.__call__
    Tensor = torch.Tensor
    empty = torch.empty

    warp_table = {}
    ts = 1
    while ts <= _MAX_TILE:
        warp_table[ts] = su_mod.heuristics_for_num_warps(ts)
        ts <<= 1

    def _get_meta(fn_obj):
        meta = getattr(fn_obj, "_dsv4_fast_meta", None)
        if meta is not None:
            return meta
        schema = fn_obj.fx
        if schema.num_output_tensors() != 1 or schema._is_tensor is None:
            meta = False
        else:
            n_args = len(schema._is_tensor)
            tensor_pos = tuple(i for i, flag in enumerate(schema._is_tensor) if flag)
            scalar_pos = tuple(
                i for i, flag in enumerate(schema._is_tensor) if not flag
            )
            if not tensor_pos:
                meta = False
            else:
                *promo_indices, promo_method = schema._promotion_methods[0]
                meta = {
                    "n_args": n_args,
                    "tensor_pos": tensor_pos,
                    "n_tensors": len(tensor_pos),
                    "scalar_pos": scalar_pos,
                    "n_scalars": len(scalar_pos),
                    "promo_indices": tuple(promo_indices),
                    "promo_method": promo_method,
                    "promo_cache": {},
                    "variants": {},
                }
        fn_obj._dsv4_fast_meta = meta
        return meta

    def _fast_call(self, *args, **kwargs):
        meta = getattr(self, "_dsv4_fast_meta", None)
        if meta is None:
            meta = _get_meta(self)
        if not meta:
            return orig_call(self, *args, **kwargs)

        cfg = self.config
        if cfg.balance_grid or cfg.prefer_1d_tile or cfg.max_tile_size != _MAX_TILE:
            return orig_call(self, *args, **kwargs)

        if len(args) != meta["n_args"]:
            return orig_call(self, *args, **kwargs)

        if kwargs:
            if len(kwargs) != 1 or "out0" not in kwargs:
                return orig_call(self, *args, **kwargs)
            out0 = kwargs["out0"]
        else:
            out0 = None

        tensor_pos = meta["tensor_pos"]
        t0 = args[tensor_pos[0]]
        if type(t0) is not Tensor:
            return orig_call(self, *args, **kwargs)
        dev0 = t0.device
        dt0 = t0.dtype
        if (
            dev0.type != "cuda"
            or dt0 not in _REAL_DTYPES
            or t0.ndim == 0
            or not t0.is_contiguous()
            or t0.is_neg()
            or t0._is_zerotensor()
        ):
            return orig_call(self, *args, **kwargs)

        shape0 = t0.shape
        numel = t0.numel()
        if numel > _INT32_MAX:
            return orig_call(self, *args, **kwargs)

        n_tensors = meta["n_tensors"]
        if n_tensors == 1:
            in_dtypes = (dt0,)
            t1 = None
            stride_pat = (1,)
        elif n_tensors == 2:
            t1 = args[tensor_pos[1]]
            if (
                type(t1) is not Tensor
                or t1.device != dev0
                or t1.dtype not in _REAL_DTYPES
                or t1.is_neg()
                or t1._is_zerotensor()
            ):
                return orig_call(self, *args, **kwargs)
            if t1.shape == shape0:
                if not t1.is_contiguous():
                    return orig_call(self, *args, **kwargs)
                stride_pat = (1, 1)
            elif t1.ndim == 0:
                stride_pat = (1, 0)
            else:
                return orig_call(self, *args, **kwargs)
            in_dtypes = (dt0, t1.dtype)
        else:
            dt_list = [dt0]
            st_list = [1]
            for idx in tensor_pos[1:]:
                ti = args[idx]
                if (
                    type(ti) is not Tensor
                    or ti.device != dev0
                    or ti.dtype not in _REAL_DTYPES
                    or ti.is_neg()
                    or ti._is_zerotensor()
                ):
                    return orig_call(self, *args, **kwargs)
                if ti.shape == shape0:
                    if not ti.is_contiguous():
                        return orig_call(self, *args, **kwargs)
                    st_list.append(1)
                elif ti.ndim == 0:
                    st_list.append(0)
                else:
                    return orig_call(self, *args, **kwargs)
                dt_list.append(ti.dtype)
            in_dtypes = tuple(dt_list)
            t1 = None
            stride_pat = tuple(st_list)

        scalar_pos = meta["scalar_pos"]
        for idx in scalar_pos:
            st = type(args[idx])
            if st is not int and st is not float and st is not bool:
                return orig_call(self, *args, **kwargs)

        if out0 is not None:
            if out0 is t0:
                if numel == 0:
                    return out0
                out_dtype = dt0
            else:
                if (
                    type(out0) is not Tensor
                    or out0.device != dev0
                    or out0.shape != shape0
                    or out0.dtype not in _REAL_DTYPES
                    or not out0.is_contiguous()
                    or out0.is_neg()
                    or out0._is_zerotensor()
                ):
                    return orig_call(self, *args, **kwargs)
                if numel == 0:
                    return out0
                out_dtype = out0.dtype
        else:
            promo_key = tuple(
                args[j].dtype if type(args[j]) is Tensor else type(args[j])
                for j in meta["promo_indices"]
            )
            promo_cache = meta["promo_cache"]
            out_dtype = promo_cache.get(promo_key)
            if out_dtype is None:
                _, out_dtype = type_promotion(
                    *(args[j] for j in meta["promo_indices"]),
                    type_promotion=meta["promo_method"],
                )
                promo_cache[promo_key] = out_dtype
            if numel == 0:
                return empty(shape0, dtype=out_dtype, device=dev0)

        tile_size = _MAX_TILE if numel >= _MAX_TILE else _next_pow2(numel)
        num_tiles = (numel + tile_size - 1) // tile_size
        num_ctas = _MAX_CTAS if num_tiles > _MAX_CTAS else num_tiles
        tiles_per_cta = (num_tiles + num_ctas - 1) // num_ctas
        one_tile_per_cta = tiles_per_cta == 1
        num_warps = warp_table[tile_size]

        dev_idx = dev0.index
        bptr = cfg.prefer_block_pointer
        vkey = (bptr, stride_pat)
        variant = meta["variants"].get(vkey)
        if variant is False:
            return orig_call(self, *args, **kwargs)

        if variant is not None:
            dmask = variant["div_mask"]
            if n_tensors == 1:
                a0 = (t0.data_ptr() & dmask) == 0
                in_align = a0
                out_align = (
                    True
                    if out0 is None
                    else (a0 if out0 is t0 else ((out0.data_ptr() & dmask) == 0))
                )
            elif n_tensors == 2:
                a0 = (t0.data_ptr() & dmask) == 0
                in_align = (a0, (t1.data_ptr() & dmask) == 0)
                out_align = (
                    True
                    if out0 is None
                    else (a0 if out0 is t0 else ((out0.data_ptr() & dmask) == 0))
                )
            else:
                in_align = tuple((args[i].data_ptr() & dmask) == 0 for i in tensor_pos)
                out_align = True if out0 is None else ((out0.data_ptr() & dmask) == 0)

            spec_s = variant["spec_scalar_pos"]
            if not scalar_pos:
                s_key = ()
            elif len(scalar_pos) == 1:
                i0 = scalar_pos[0]
                v0 = args[i0]
                s_key = (type(v0), v0) if i0 in spec_s else _scalar_spec(v0)
            else:
                s_key = tuple(
                    (type(args[i]), args[i]) if i in spec_s else _scalar_spec(args[i])
                    for i in scalar_pos
                )

            fast_key = (
                dev_idx,
                in_dtypes,
                out_dtype,
                s_key,
                in_align,
                out_align,
                numel == 1,
                (numel & dmask) == 0,
                tiles_per_cta == 1,
                (tiles_per_cta & dmask) == 0,
                tile_size,
                one_tile_per_cta,
                num_warps,
            )
            entry = variant["fast_cache"].get(fast_key)
            if entry is not None:
                if out0 is None:
                    out0 = empty(shape0, dtype=out_dtype, device=dev0)
                run_fn, fn_handle, pmeta, ck = entry
                self._dsv4_last_compiled = ck
                if cur_dev_fn() == dev_idx:
                    variant["launcher"](
                        run_fn,
                        fn_handle,
                        pmeta,
                        num_ctas,
                        get_stream(dev_idx),
                        rt_knobs.launch_enter_hook,
                        rt_knobs.launch_exit_hook,
                        args,
                        out0,
                        numel,
                        tiles_per_cta,
                        tile_size,
                        one_tile_per_cta,
                    )
                else:
                    with torch_device_fn.device(dev_idx):
                        variant["launcher"](
                            run_fn,
                            fn_handle,
                            pmeta,
                            num_ctas,
                            get_stream(dev_idx),
                            rt_knobs.launch_enter_hook,
                            rt_knobs.launch_exit_hook,
                            args,
                            out0,
                            numel,
                            tiles_per_cta,
                            tile_size,
                            one_tile_per_cta,
                        )
                return out0

        # Cache miss: execute original FlagGems path so codegen, FlagTree compilation,
        # LibEntry caching, and coverage/provenance observers run untouched.
        if 0 in stride_pat and t0.ndim > 1:
            flat_args = list(args)
            for idx, st in zip(tensor_pos, stride_pat):
                if st == 1:
                    flat_args[idx] = args[idx].view(-1)
            if out0 is not None:
                orig_call(self, *flat_args, out0=out0.view(-1))
                result = out0
            else:
                result = orig_call(self, *flat_args).view(shape0)
        else:
            result = orig_call(self, *args, **kwargs)
        actual_out = out0 if out0 is not None else result

        bptr_after = cfg.prefer_block_pointer
        vkey = (bptr_after, stride_pat)
        variant = meta["variants"].get(vkey)
        if variant is False:
            return result
        if variant is None:
            ov = self.instantiate(1)
            if ov is None:
                return result
            k_lib = _find_rank1_libentry(ov, LibEntry)
            if (
                k_lib is None
                or getattr(k_lib, "_has_flagtune_tuner", False)
                or getattr(k_lib, "_tensor_spec_fn", None) is not None
                or not isinstance(k_lib.fn, triton.runtime.JITFunction)
                or (k_lib.divisibility & (k_lib.divisibility - 1)) != 0
            ):
                meta["variants"][vkey] = False
                return result
            built = _build_param_plan(
                k_lib, meta["n_args"], tensor_pos, scalar_pos, stride_pat
            )
            if built is None:
                meta["variants"][vkey] = False
                return result
            plan, spec_s, launcher = built
            variant = {
                "k_lib": k_lib,
                "plan": plan,
                "spec_scalar_pos": spec_s,
                "launcher": launcher,
                "div_mask": k_lib.divisibility - 1,
                "fast_cache": {},
            }
            meta["variants"][vkey] = variant

        k_lib = variant["k_lib"]
        plan = variant["plan"]
        dmask = variant["div_mask"]
        launch_args = _materialize_launch_args(
            plan, args, actual_out, numel, tiles_per_cta, tile_size, one_tile_per_cta
        )
        spec_args = []
        dns_args = []
        const_args = []
        for idx, val in enumerate(launch_args):
            if idx in k_lib.specialize_indices:
                spec_args.append(val)
            elif idx in k_lib.do_not_specialize_indices:
                dns_args.append(val)
            else:
                const_args.append(val)
        entry_key = k_lib.key(spec_args, dns_args, const_args)
        cached_tuple = k_lib.kernel_cache[dev_idx].get(entry_key)
        if cached_tuple is not None and not cached_tuple[4]:
            compiled = cached_tuple[0]
            compiled._init_handles()
            if n_tensors == 1:
                a0 = (t0.data_ptr() & dmask) == 0
                in_align = a0
                out_align = (
                    a0 if actual_out is t0 else ((actual_out.data_ptr() & dmask) == 0)
                )
            elif n_tensors == 2:
                a0 = (t0.data_ptr() & dmask) == 0
                in_align = (a0, (t1.data_ptr() & dmask) == 0)
                out_align = (
                    a0 if actual_out is t0 else ((actual_out.data_ptr() & dmask) == 0)
                )
            else:
                in_align = tuple((args[i].data_ptr() & dmask) == 0 for i in tensor_pos)
                out_align = (actual_out.data_ptr() & dmask) == 0
            spec_s = variant["spec_scalar_pos"]
            if not scalar_pos:
                s_key = ()
            elif len(scalar_pos) == 1:
                i0 = scalar_pos[0]
                v0 = args[i0]
                s_key = (type(v0), v0) if i0 in spec_s else _scalar_spec(v0)
            else:
                s_key = tuple(
                    (type(args[i]), args[i]) if i in spec_s else _scalar_spec(args[i])
                    for i in scalar_pos
                )
            fast_key = (
                dev_idx,
                in_dtypes,
                actual_out.dtype,
                s_key,
                in_align,
                out_align,
                numel == 1,
                (numel & dmask) == 0,
                tiles_per_cta == 1,
                (tiles_per_cta & dmask) == 0,
                tile_size,
                one_tile_per_cta,
                num_warps,
            )
            self._dsv4_last_compiled = compiled
            variant["fast_cache"][fast_key] = (
                compiled.run,
                compiled.function,
                compiled.packed_metadata,
                compiled,
            )
        return result

    PDF.__call__ = _fast_call

    fill_scalar_func = fill_mod.fill_scalar_func
    fill_tensor_func = fill_mod.fill_tensor_func

    def fast_fill_scalar_(self, value):
        if self.numel() == 0:
            return self
        fill_scalar_func(self, value, out0=self)
        return self

    def fast_fill_tensor_(self, value):
        if not value.is_cuda:
            if self.numel() == 0:
                return self
            fill_scalar_func(self, value.item(), out0=self)
            return self
        if value.ndim != 0:
            raise RuntimeError(
                f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
            )
        if self.numel() == 0:
            return self
        fill_tensor_func(self, value, out0=self)
        return self

    orig_fill_scalar_ = fill_mod.fill_scalar_
    orig_fill_tensor_ = fill_mod.fill_tensor_
    fast_fill_scalar_.__name__ = orig_fill_scalar_.__name__
    fast_fill_tensor_.__name__ = orig_fill_tensor_.__name__
    fill_mod.fill_scalar_ = fast_fill_scalar_
    fill_mod.fill_tensor_ = fast_fill_tensor_

    fg = importlib.import_module("flag_gems")
    replacements = {
        orig_fill_scalar_: fast_fill_scalar_,
        orig_fill_tensor_: fast_fill_tensor_,
    }
    fg._FULL_CONFIG = tuple(
        (entry[0], replacements.get(entry[1], entry[1]), *entry[2:])
        for entry in fg._FULL_CONFIG
    )
    _INSTALLED = True
    LOG.warning(
        "DSV4 installed PointwiseDynamic v4 direct CompiledKernel.run fastpath (bptr-aware + 0d broadcast)"
    )
    return None
