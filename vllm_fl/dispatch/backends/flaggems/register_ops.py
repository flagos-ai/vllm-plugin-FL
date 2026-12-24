# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems backend operator registrations.

This module registers all DEFAULT (FlagGems) implementations.
Only impls for which use_flaggems_op(op_name) is True are passed to the registry.
"""

from __future__ import annotations

import functools
import importlib
import inspect

from vllm.logger import init_logger

from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl
from vllm_fl.utils import get_flag_gems_whitelist_blacklist, use_flaggems_op

logger = init_logger(__name__)


def _bind_is_available(fn, is_available_fn):
    """Wrap a function and bind _is_available attribute for OpImpl.is_available() check."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


def _supports_moe_alignment(is_available) -> bool:
    from vllm.platforms import current_platform

    # The generic kernel does not safely handle MetaX's padded expert IDs.
    return getattr(current_platform, "vendor_name", None) != "metax" and is_available()


def register_builtins(registry) -> None:
    """
    Register all FlagGems (DEFAULT) operator implementations.

    Args:
        registry: Registry to register into
    """
    import flag_gems
    import flaggems_vllm

    from .flaggems import FlagGemsBackend

    logger.info_once(
        "FlagGems-vllm integration activated: package=%s",
        getattr(flaggems_vllm, "__file__", "<unknown>"),
    )

    backend = FlagGemsBackend()
    is_avail = backend.is_available
    from .impl.w8a8_moe import w8a8_moe_experts

    impls = [
        # Quantization
        OpImpl(
            op_name="dynamic_per_token_quant_int8",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(
                backend.dynamic_per_token_quant_int8,
                is_avail,
            ),
            vendor=None,
            priority=BackendPriority.DEFAULT + 10,
        ),
        OpImpl(
            op_name="dynamic_per_token_quant_int8",
            impl_id="default.flagos_triton",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(
                backend.dynamic_per_token_quant_int8_triton,
                is_avail,
            ),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # Activation
        OpImpl(
            op_name="silu_and_mul",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.silu_and_mul, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="gelu_and_mul",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.gelu_and_mul, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # Normalization
        OpImpl(
            op_name="rms_norm",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.rms_norm, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # Rotary Embedding
        OpImpl(
            op_name="rotary_embedding",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.rotary_embedding, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # Attention Backend
        OpImpl(
            op_name="attention_backend",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.attention_backend, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # MoE align
        OpImpl(
            op_name="moe_align_block_size",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(
                backend.moe_align_block_size,
                functools.partial(_supports_moe_alignment, is_avail),
            ),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # MoE sum
        OpImpl(
            op_name="moe_sum",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.moe_sum, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # topk softmax
        OpImpl(
            op_name="topk_softmax",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.topk_softmax, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # invoke fused moe triton kernel
        OpImpl(
            op_name="invoke_fused_moe_triton_kernel",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.invoke_fused_moe_triton_kernel, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        # grouped topk
        OpImpl(
            op_name="grouped_topk",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(backend.grouped_topk, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
        OpImpl(
            op_name="w8a8_moe_experts",
            impl_id="default.flagos",
            kind=BackendImplKind.DEFAULT,
            fn=_bind_is_available(w8a8_moe_experts, is_avail),
            vendor=None,
            priority=BackendPriority.DEFAULT,
        ),
    ]

    def add_default(name, fn):
        if callable(fn):
            impls.append(
                OpImpl(
                    op_name=name,
                    impl_id="default.flagos",
                    kind=BackendImplKind.DEFAULT,
                    fn=_bind_is_available(fn, is_avail),
                    vendor=None,
                    priority=BackendPriority.DEFAULT,
                )
            )

    gather = "cp_gather_indexer_k_quant_cache"
    add_default(gather, getattr(flaggems_vllm, gather, None))
    for op_name, module_name, function_name in (
        ("fp8_fp4_mqa_logits", "fp8_fp4_mqa_logits", "fp8_fp4_mqa_logits"),
        ("paged_mqa_logits", "paged_mqa", "paged_mqa_logits"),
        ("indexer_topk_prefill", "top_k_per_row_prefill", "top_k_per_row_prefill"),
        ("indexer_topk_decode", "top_k_per_row_decode", "top_k_per_row_decode"),
    ):
        qualified = f"flaggems_vllm.ops.{module_name}"
        try:
            module = importlib.import_module(qualified)
        except ModuleNotFoundError as error:
            if error.name != qualified:
                raise
            continue
        add_default(op_name, getattr(module, function_name, None))
    for name, api, options in (
        ("mhc_post", "mhc_post", set()),
        ("mhc_pre", "mhc_pre", {"fp32_projection"}),
        ("mhc_pre_from_projection", "mhc_pre_from_projection", set()),
        ("mhc_rms_norm", "mhc_rms_norm", {"cast_before_weight"}),
        ("rms_norm_sigmoid_gate", "gate_sigmoid_mul", {"rms_weight", "rms_eps"}),
        ("silu_and_mul_with_clamp", "silu_and_mul_with_clamp", {"round_intermediates"}),
    ):
        fn = getattr(flaggems_vllm, api, None)
        if not callable(fn) or (
            options and not options.issubset(inspect.signature(fn).parameters)
        ):
            continue
        if name == "silu_and_mul_with_clamp":
            fn = functools.partial(fn, round_intermediates=True)
        add_default(name, fn)
    add_default("w8a8_scaled_mm", getattr(flag_gems, "scaled_mm", None))
    # Existing allowlists may select the complete layer instead of its inner op.
    whitelist, _ = get_flag_gems_whitelist_blacklist()
    parents = {
        "w8a8_scaled_mm": "w8a8_dynamic_per_token_linear",
        "w8a8_moe_experts": "fused_moe",
    }

    def enabled(name):
        parent = parents.get(name)
        return use_flaggems_op(parent if whitelist and parent in whitelist else name)

    registry.register_many([impl for impl in impls if enabled(impl.op_name)])
