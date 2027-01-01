# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Selective DSv4-Pro C550 worker dispatch (v3 hoisted hot-path imports). Registration alone is not coverage."""

import functools
import importlib
import inspect
import logging
import os

LOG = logging.getLogger("dsv4.flagos")
ATEN = set(
    [
        "_softmax",
        "add",
        "arange",
        "argmax",
        "bitwise_and",
        "bitwise_not",
        "cat",
        "clamp",
        "clamp_",
        "cumsum",
        "div_",
        "exponential_",
        "fill_",
        "floor_divide",
        "gather",
        "ge",
        "index",
        "lt",
        "masked_fill_",
        "remainder",
        "sub",
        "sum",
        "where",
        "index_select",
    ]
)
BASE_GROUPS = (
    "aten",
    "gather",
    "route",
    "align",
    "quant",
    "norm",
    "topk",
    "vocab",
    "swiglu",
)
LIBRARIES = []
_INSTALLED = None


def selected_groups():
    raw = os.environ.get("DSV4_FLAGOS_GROUPS")
    groups = (
        list(BASE_GROUPS) + ["dense", "metadata", "mhc_post", "indexer", "mhc_mix"]
        if raw is None
        else raw.split(",")
    )
    groups = [name.strip() for name in groups if name.strip()]
    unknown = set(groups) - (
        set(BASE_GROUPS)
        | {
            "metadata",
            "dense",
            "mhc_post",
            "indexer",
            "mhc_mix",
            "mhc_projection",
            "device_copy",
            "mixed_mm",
            "repeat_indices",
            "moe_sum",
            "strided_bmm",
            "serving_mm",
            "sub_out",
            "pointwise_fast",
            "serving_tuners",
            "cpp_dispatch",
        }
    )
    if unknown or len(groups) != len(set(groups)):
        raise ValueError(f"Invalid candidate group selection: {groups}")
    return groups


def install_route_guarded(packet, fn):
    names = tuple(arg.name for arg in packet.default._schema.arguments)
    for target in (packet, packet.default):
        native = target._op

        @functools.wraps(native)
        def dispatch(*args, _native=native, **kwargs):
            if not kwargs:
                if (len(args) > 10 and args[10] is not None) or (
                    len(args) > 11 and args[11]
                ):
                    return _native(*args)
                return fn(*args[:10])
            values = dict(zip(names, args))
            values.update(kwargs)
            if values.get("bias_vl") is not None or values.get("image_sentinel_lo", 0):
                return _native(*args, **kwargs)
            return fn(*(values.get(name) for name in names[:10]))

        target._op = dispatch


def _routing_table(fg, fgv):
    import torch
    from ds_align import align as align_routes
    from ds_quant import quantize_symmetric
    from ds_routing import route as metax_route

    _BF16 = torch.bfloat16
    _UINT8 = torch.uint8

    def dynamic_quant(result, input, scale, azp=None):
        numel = input.numel()
        if not numel:
            return
        if azp is None and input.dtype == _BF16:
            if not (
                input.is_contiguous()
                and result.is_contiguous()
                and scale.is_contiguous()
            ):
                raise ValueError(
                    "dynamic_scaled_int8_quant requires contiguous native buffers"
                )
            columns = input.shape[-1]
            rows = numel // columns
            if result.numel() != numel or scale.numel() != rows:
                raise ValueError("dynamic_scaled_int8_quant output shape mismatch")
            quantize_symmetric(result, input, scale)
            return
        if not (
            input.is_contiguous() and result.is_contiguous() and scale.is_contiguous()
        ) or (azp is not None and not azp.is_contiguous()):
            raise ValueError(
                "dynamic_scaled_int8_quant requires contiguous native buffers"
            )
        columns = input.shape[-1]
        rows = numel // columns
        if (
            result.numel() != numel
            or scale.numel() != rows
            or (azp is not None and azp.numel() != rows)
        ):
            raise ValueError("dynamic_scaled_int8_quant output shape mismatch")
        mod = importlib.import_module(
            "flaggems_vllm.runtime.backend._metax.ops.scaled_int8_quant"
        )
        block, warps = mod._pick_dyn_config(columns)
        mod._scaled_int8_quant_kernel[(rows,)](
            input,
            result,
            scale,
            result if azp is None else azp,
            columns,
            numel,
            DYN=True,
            SYM=azp is None,
            BLOCK=block,
            MASKED=(columns % block != 0),
            num_warps=warps,
        )

    def align(
        ids, num_experts, block_size, sorted_ids, expert_ids, padded, expert_map=None
    ):
        align_routes(
            ids, num_experts, block_size, sorted_ids, expert_ids, padded, expert_map
        )

    def norm(result, input, weight, epsilon):
        if weight is None:
            weight = torch.ones(input.shape[-1], dtype=input.dtype, device=input.device)
        result.copy_(fg.rms_norm(input, [input.shape[-1]], weight, epsilon))

    def route(
        weights,
        ids,
        slots,
        gating,
        renormalize,
        factor,
        bias=None,
        input_ids=None,
        tid2eid=None,
        is_padding=None,
    ):
        metax_route(
            fgv,
            weights,
            ids,
            slots,
            gating,
            renormalize,
            factor,
            bias,
            input_ids,
            tid2eid,
            is_padding,
        )

    def cp_gather(cache, values, scales, blocks, cu_seqlens):
        if not values.size(0):
            return
        scale_bytes = scales.view(_UINT8).reshape(values.size(0), -1)
        if not (
            values.is_contiguous()
            and scales.is_contiguous()
            and scale_bytes.shape[1] == (values.shape[-1] // 128) * 4
            and cache.element_size() == values.element_size() == 1
        ):
            raise ValueError(
                "cp_gather requires packed K bytes and FP32 scales per 128 elements"
            )
        fgv.cp_gather_indexer_k_quant_cache(
            cache, values, scale_bytes, blocks, cu_seqlens
        )

    return {
        "norm": [("_C", "rms_norm", norm, (4,))],
        "quant": [("_C", "dynamic_scaled_int8_quant", dynamic_quant, (4,))],
        "align": [("_moe_C", "moe_align_block_size", align, (6, 7))],
        "gather": [
            ("_C_cache_ops", "cp_gather_indexer_k_quant_cache", cp_gather, (5,))
        ],
        "route": [("_moe_C", "topk_softplus_sqrt", route, (7, 8, 9, 10, 11, 12))],
        "topk": [
            ("_C", "top_k_per_row_prefill", "top_k_per_row_prefill", (8,)),
            ("_C", "top_k_per_row_decode", "top_k_per_row_decode", (8,)),
        ],
    }


def enable_aten(fg, families):
    names = {
        fn.__name__ for key, fn, *_ in fg._FULL_CONFIG if key.split(".")[0] in families
    }
    if not names:
        raise RuntimeError(
            "FlagGems registry contains none of the requested ATen operators"
        )
    fg.only_enable(include=sorted(names))
    keys = (
        fg.all_registered_keys()
        if hasattr(fg, "all_registered_keys")
        else fg.all_registered_ops()
    )
    LOG.warning("DSV4 FlagGems ATen registration %s", sorted(keys))


def install_repeat_indices(torch):
    from ds_repeat_indices import repeat_indices_with_size

    packet = torch.ops.aten.repeat_interleave.Tensor
    select = torch._C.DispatchKey.BackendSelect

    def dispatch(keys, repeats, *, output_size=None):
        if (
            output_size is not None
            and repeats.is_cuda
            and repeats.layout == torch.strided
            and repeats.ndim == 1
            and repeats.dtype in (torch.int32, torch.int64)
            and not repeats.is_neg()
            and not repeats._is_zerotensor()
        ):
            return repeat_indices_with_size(repeats, output_size=output_size)
        return packet.redispatch(keys.remove(select), repeats, output_size=output_size)

    library = torch.library.Library("aten", "IMPL", "BackendSelect")
    library.impl("repeat_interleave.Tensor", dispatch, with_keyset=True)
    return library


def install_moe_sum(torch, fgv):
    packet = torch.ops._moe_C.moe_sum.default
    select = torch._C.DispatchKey.BackendSelect
    if tuple(arg.name for arg in packet._schema.arguments) != (
        "input",
        "output",
        "topk_ids",
        "expert_map",
    ):
        raise RuntimeError(f"Unexpected MoE sum schema {packet._schema}")
    inspect.signature(fgv.moe_sum).bind(None, None)
    _VALID_DT = (torch.float16, torch.bfloat16, torch.float32)

    def dispatch(keys, input, output, topk_ids=None, expert_map=None):
        if (
            topk_ids is None
            and expert_map is None
            and input.is_cuda
            and input.device == output.device
            and input.dtype == output.dtype
            and input.dtype in _VALID_DT
            and input.ndim == 3
            and input.size(1) > 0
            and output.shape == (input.size(0), input.size(2))
            and input.is_contiguous()
            and output.is_contiguous()
            and not torch._C._is_alias_of(input, output)
            and not input.is_neg()
            and not output.is_neg()
            and not input._is_zerotensor()
            and not output._is_zerotensor()
        ):
            if output.numel():
                fgv.moe_sum(input, output)
            return
        return packet.redispatch(
            keys.remove(select), input, output, topk_ids, expert_map
        )

    library = torch.library.Library("_moe_C", "IMPL", "BackendSelect")
    library.impl("moe_sum", dispatch, with_keyset=True)
    return library


def dense_configs():
    """Exact supported row intervals for each local W8A8 projection."""
    tiles = {}
    for start, end in ((97, 128), (193, 256), (385, 512), (897, 1024)):
        for m in range(start, end + 1):
            tiles[m, 384, 7168] = (64, 128, 128, 4, 2, 1, 0)
    for start, end in ((97, 128), (193, 256), (385, 512), (769, 896)):
        for m in range(start, end + 1):
            tiles[m, 1536, 8192] = (64, 128, 128, 4, 2, 1, 0)
    for start, end in ((97, 128), (193, 256), (385, 512), (897, 1024)):
        for m in range(start, end + 1):
            tiles[m, 2048, 7168] = (64, 128, 128, 4, 2, 1, 0)
    for start, end in ((769, 1024),):
        for m in range(start, end + 1):
            tiles[m, 7168, 2048] = (128, 128, 128, 4, 1, 0, 0)
    return tiles


def install(groups=None):
    global _INSTALLED
    import flag_gems as fg
    import flaggems_vllm as fgv
    import torch

    from vllm import _custom_ops  # noqa: F401

    groups = tuple(selected_groups() if groups is None else groups)
    if _INSTALLED is not None:
        if groups != _INSTALLED:
            raise RuntimeError("Start a fresh process to change the dispatch selection")
        return
    if fg.vendor_name != "metax" or fgv.vendor_name != "metax":
        raise RuntimeError(
            f"Expected C550 backends, got {fg.vendor_name}, {fgv.vendor_name}"
        )
    use_cpp = "cpp_dispatch" in groups
    if "serving_mm" in groups:
        importlib.import_module("ds_mm_serving_tuner").install()
    if "serving_tuners" in groups:
        importlib.import_module("ds_serving_tuners").install()
    if "sub_out" in groups and not use_cpp:
        LIBRARIES.append(importlib.import_module("ds_sub_out").install())
    if "pointwise_fast" in groups:
        importlib.import_module("ds_pointwise_fastpath").install()
    aten_families = ATEN.copy() if "aten" in groups else set()
    if use_cpp:
        cpp_py = importlib.import_module("ds_cpp_dispatch_py")
        aten_families -= cpp_py.CPP_ATEN_FAMILIES
    elif "serving_tuners" in groups:
        aten_families.discard("index_select")
        aten_families.discard("where")
        aten_families.discard("index")
    if "dense" in groups:
        aten_families.add("mm")
    if aten_families:
        enable_aten(fg, aten_families)
    if use_cpp:
        importlib.import_module("ds_cpp_dispatch_py").install()
    elif "serving_tuners" in groups:
        LIBRARIES.extend(
            importlib.import_module("ds_serving_tuners").install_aten_libraries()
        )
    routes = _routing_table(fg, fgv)
    libraries = {}
    for group in groups:
        for namespace, opname, function, arities in routes.get(group, ()):
            packet = getattr(getattr(torch.ops, namespace), opname)
            schema = packet.default._schema
            if len(schema.arguments) not in arities or schema.returns:
                raise RuntimeError(f"Unexpected vLLM native schema {schema}")
            if isinstance(function, str):
                function = getattr(fgv, function)
                inspect.signature(function).bind(*[None] * len(schema.arguments))
            if group == "route":
                install_route_guarded(packet, function)
                LOG.warning(
                    "DSV4 candidate routing; vision-specific arguments outside the DSv4-Pro text ABI use the native implementation"
                )
                continue
            if namespace not in libraries:
                libraries[namespace] = torch.library.Library(namespace, "IMPL")
                LIBRARIES.append(libraries[namespace])
            libraries[namespace].impl(opname, function, "CUDA")
            LOG.warning(
                "DSV4 candidate %s -> %s.%s",
                schema,
                function.__module__,
                function.__name__,
            )
    for group in ("vocab", "swiglu"):
        if group in groups:
            importlib.import_module("ds_fusions").install(group)
    if "mixed_mm" in groups:
        importlib.import_module("ds_mm_dtype").install()
    if "repeat_indices" in groups:
        LIBRARIES.append(install_repeat_indices(torch))
    if "moe_sum" in groups:
        LIBRARIES.append(install_moe_sum(torch, fgv))
    if "strided_bmm" in groups:
        importlib.import_module("ds_bmm_paired").install()
    if "metadata" in groups:
        importlib.import_module("ds_metadata").install()
    if "mhc_post" in groups:
        importlib.import_module("ds_mhc").install()
    if "indexer" in groups:
        importlib.import_module("ds_indexer").install()
    if "mhc_mix" in groups:
        importlib.import_module("ds_mhc_mix").install()
    if "mhc_projection" in groups:
        importlib.import_module("ds_mhc_post_projection").install()
    if "device_copy" in groups and not use_cpp:
        LIBRARIES.append(importlib.import_module("ds_copy_disjoint").install())
    if "dense" in groups:
        LIBRARIES.append(
            importlib.import_module("ds_dense_w8a8").install(dense_configs())
        )
    importlib.import_module("ds_mhc_prenorm").install()
    LIBRARIES.append(importlib.import_module("ds_bmm_one").install((4, 1)))
    importlib.import_module("ds_full_cache_bf16").install()
    _INSTALLED = groups
