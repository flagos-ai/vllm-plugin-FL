# Copyright (c) 2026 BAAI. All rights reserved.
"""Route the vLLM fused-MoE block activation-quant branch to the LPU kernel.

The fused-MoE ``_fp8_quantize`` block branch is rebound to the Evas Triton
``per_token_group_quant_fp8`` op and returns that op's native result unchanged.
Non-block ``scaled_fp8_quant`` calls are no longer emulated with a torch
encoder: they fail loudly because the production FP8 path is block quantization
on the Evas Triton kernel.
"""

from __future__ import annotations

from collections.abc import Callable

from ._patch_utils import bind_attribute, is_patched, mark_patched


def _scaled_fp8_quant_retired(*args, **kwargs):
    """Fail loudly for retired non-block FP8 activation quantization."""
    raise NotImplementedError(
        "EVAS FP8 activation quantization supports only block quantization "
        "through the Evas Triton per_token_group_quant_fp8 kernel; "
        "scaled_fp8_quant is retired"
    )


def _lpu_fp8_quantize(orig: Callable) -> Callable:
    """Wrap ``fused_moe.utils._fp8_quantize`` for the LPU contracts.

    The evas experts kernel self-detects W8A16 from float A plus ``A_scale is
    None``; that shape is only sound at this call site.  Block quantization
    delegates to the redirected Evas Triton ``per_token_group_quant_fp8``;
    non-block FP8 activation quantization is retired and raises explicitly.
    """

    def _quantize(A, A_scale, per_act_token, block_shape=None):
        if A_scale is None and not per_act_token and block_shape is None:
            return A, None
        if block_shape is None:
            raise NotImplementedError(
                "EVAS FP8 activation quantization supports only block "
                "quantization through the Evas Triton per_token_group_quant_fp8 "
                "kernel; non-block scaled_fp8_quant is retired"
            )
        return orig(A, A_scale, per_act_token, block_shape)

    return _quantize


def patch_fp8_quant() -> None:
    """Install the retired scaled_fp8_quant guard and MoE block-quant redirect."""
    from vllm import _custom_ops as ops

    if not is_patched(ops, "_lpu_scaled_fp8_quant_retired"):
        bind_attribute(ops, "scaled_fp8_quant", _scaled_fp8_quant_retired)
        mark_patched(ops, "_lpu_scaled_fp8_quant_retired")
    _redirect_group_quant()


def _redirect_group_quant() -> None:
    """Point the MoE block-quant at the LPU encoder.

    ``_fp8_quantize`` takes the ``per_token_group_quant_fp8`` branch whenever a
    ``block_shape`` and an fp8 quant dtype are both declared, and the LPU fp8 MoE
    config declares both (``[128, 128]``, both target checkpoints'
    ``weight_block_size``).  On LPU the two activations that branch quantizes are
    both the fork's own work, not the prepare stage's: the MoE declares
    ``expects_unquantized_inputs``, so the fork quantizes the
    first activation in its fall-through body and the second one (the activation
    output) right after the fused activation.  Without this redirect those calls
    would run vLLM's CUDA/Triton body, on a platform that has no fp8 cast.
    Idempotent.

    Scoped to this ONE module attribute on purpose: it is the binding that
    ``vllm.model_executor.layers.fused_moe.utils`` imported with ``from``, which
    is exactly the call the MoE flow makes -- ``_fp8_quantize`` and
    ``moe_kernel_quantize_input`` both live in that module and resolve the name
    as a module global, so the forks that ``from``-import those functions inherit
    the redirect without touching it.  ``deepseek_v2``, the GLM DSA indexer,
    ``input_quant_fp8`` and ``deep_gemm_moe`` each bind their own copy and need
    the native fp8 contract, so rebinding the definition in ``fp8_utils`` (or any
    broader site) would break them.
    """
    from vllm.model_executor.layers.fused_moe import utils as fused_moe_utils

    if is_patched(fused_moe_utils, "_lpu_group_quant_patched"):
        return

    from ..local.gems_ops import get_gems_op

    # Same resolution as the dense FP8 linear fast path (``impl/fp8_block_linear.py``):
    # one public name through one helper, so the two call sites cannot drift
    # onto different kernels.  Required: a tree with no evas copy must fail
    # loudly here rather than deep inside the quantizer.
    bind_attribute(
        fused_moe_utils,
        "per_token_group_quant_fp8",
        get_gems_op("per_token_group_quant_fp8"),
    )
    # W8A16 is this MoE call site's contract, not the global quant entry's.
    bind_attribute(
        fused_moe_utils,
        "_fp8_quantize",
        _lpu_fp8_quantize(fused_moe_utils._fp8_quantize),
    )
    mark_patched(fused_moe_utils, "_lpu_group_quant_patched")
