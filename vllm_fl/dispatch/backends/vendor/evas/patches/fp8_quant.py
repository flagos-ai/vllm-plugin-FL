# Copyright (c) 2026 BAAI. All rights reserved.
"""Route the vLLM fp8 activation-quant entry points to the LPU container contract.

Two rebinds — ``vllm._custom_ops.scaled_fp8_quant`` and the block branch of
``per_token_group_quant_fp8`` — return uint8 E4M3 bytes plus an fp32 scale.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch

from ._patch_utils import record_binding


def _scaled_fp8_quant_lpu(
    input: torch.Tensor,
    scale: torch.Tensor | None = None,
    num_token_padding: int | None = None,
    scale_ub: torch.Tensor | None = None,
    use_per_token_if_dynamic: bool = False,
    output: torch.Tensor | None = None,
    group_shape: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LPU replacement for ``vllm._custom_ops.scaled_fp8_quant``.

    Keeps the upstream return contract for every arm: a quantized E4M3
    container (uint8 bytes on LPU, which has no float8 cast) plus a float32
    scale tensor.  The W8A16 "return the bf16 input and no scale" arm used by
    the MoE experts lives in ``_lpu_fp8_quantize`` at that call site; a
    global entry that returned ``(input, None)`` would break every other
    caller that unpacks ``scale``.
    """
    assert input.ndim == 2
    if scale is not None:
        raise NotImplementedError(
            "scaled_fp8_quant static scaling is unreachable on LPU "
            "(DSV4/GLM use dynamic activation quant)"
        )
    if scale_ub is not None:
        raise NotImplementedError(
            "scaled_fp8_quant scale_ub is only defined for per-token dynamic "
            "quant, which does not use it on LPU"
        )
    if num_token_padding is not None or output is not None:
        raise NotImplementedError(
            "LPU scaled_fp8_quant does not support padding/output buffers"
        )

    if use_per_token_if_dynamic:
        # Per-token dynamic: quant_act_per_token == upstream semantics
        # (amax/448 per token, clamped to the E4M3 grid, uint8 bytes).
        from ..local.e4m3 import quant_act_per_token

        return quant_act_per_token(input)

    # Per-tensor dynamic: upstream returns (fp8 tensor, [1] scale).  Use the
    # same local encoder so the bytes follow the per-token convention.
    from ..local.e4m3 import _encode_e4m3

    amax = input.abs().amax().clamp_min(1e-4)
    scale = (amax / 448.0).to(torch.float32).reshape(1)
    q = (input.float() / scale).clamp(-448, 448)
    return _encode_e4m3(q), scale


def _lpu_fp8_quantize(orig: Callable) -> Callable:
    """Wrap ``fused_moe.utils._fp8_quantize`` with the LPU W8A16 arm.

    The evas experts kernel self-detects W8A16 from float A plus ``A_scale is
    None``; that shape is only sound at this call site, not for every
    ``scaled_fp8_quant`` caller.  Everything else delegates to upstream (the
    block arm goes through the redirected ``per_token_group_quant_fp8``; the
    static arm still fails loudly).
    """

    def _quantize(A, A_scale, per_act_token, block_shape=None):
        if A_scale is None and not per_act_token and block_shape is None:
            return A, None
        return orig(A, A_scale, per_act_token, block_shape)

    return _quantize


def patch_fp8_quant() -> None:
    """Replace ``vllm._custom_ops.scaled_fp8_quant`` with the LPU pure-PyTorch
    implementation.  Idempotent — safe to call multiple times.
    """
    from vllm import _custom_ops as ops

    if getattr(ops, "_lpu_scaled_fp8_quant_patched", False):
        return

    record_binding(ops, "scaled_fp8_quant")
    ops.scaled_fp8_quant = _scaled_fp8_quant_lpu
    # Latch ONLY after both rebinds have succeeded.  The latch is the sole
    # reason a retry skips, so setting it before the group-quant redirect would
    # make a half-applied patch unrepairable: with a block_shape declared the
    # MoE flow then always takes the fp8 branch, which would still be native
    # and would die on a platform with no fp8 cast -- and it dies deep inside
    # the quantizer instead of reporting the import error that caused it.
    _redirect_group_quant()
    record_binding(ops, "_lpu_scaled_fp8_quant_patched")
    ops._lpu_scaled_fp8_quant_patched = True  # type: ignore[attr-defined]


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

    What is installed is the adopted op wrapped by :func:`_as_uint8_container`:
    the op itself is shared with ``flag_gems.<op>`` callers, which take the
    generic native-fp8 contract, so the container the consumer here asserts on
    is settled at this call site rather than inside the op.
    """
    from vllm.model_executor.layers.fused_moe import utils as fused_moe_utils

    if getattr(fused_moe_utils, "_lpu_group_quant_patched", False):
        return

    from ..local.gems_ops import get_gems_op

    # Same resolution as the dense FP8 linear fast path (``local/e4m3.py``):
    # one public name through one helper, so the two call sites cannot drift
    # onto different kernels.  Required: a tree with no evas copy must fail
    # loudly here rather than deep inside the quantizer.
    record_binding(fused_moe_utils, "per_token_group_quant_fp8")
    fused_moe_utils.per_token_group_quant_fp8 = _as_uint8_container(
        get_gems_op("per_token_group_quant_fp8")
    )
    # W8A16 is this MoE call site's contract, not the global quant entry's:
    # keep the generic scaled_fp8_quant faithful and specialise here.
    record_binding(fused_moe_utils, "_fp8_quantize")
    fused_moe_utils._fp8_quantize = _lpu_fp8_quantize(
        fused_moe_utils._fp8_quantize
    )
    record_binding(fused_moe_utils, "_lpu_group_quant_patched")
    fused_moe_utils._lpu_group_quant_patched = True  # type: ignore[attr-defined]


def _as_uint8_container(group_quant: Callable) -> Callable:
    """Wrap an adopted group-quant so the MoE always sees the uint8 container.

    The op has two arms and they do not agree on the container: the pure
    PyTorch twin returns the LPU uint8 E4M3 bytes (LPU aten has no float8 cast,
    so it cannot build the native tensor), while the adopted evas kernel returns
    native ``float8_e4m3fn`` -- the generic contract, and the reason the op
    cannot simply return uint8 itself.  The element bytes are identical either
    way, only the dtype tag differs, so the kernel's container is one
    byte-preserving view away from the LPU activation container: uint8 E4M3
    bytes, which is what the fork carries for LPU E4M3 activations, and what
    the evas fused experts kernel keys its W8A8 self-detect on.

    Same reinterpretation as ``_o_proj`` runs in the other direction, and a
    no-op on the twin.
    """

    @functools.wraps(group_quant)
    def _quant(x: torch.Tensor, group_size: int, *args, **kwargs):
        q, scales = group_quant(x, group_size, *args, **kwargs)
        if q.dtype != torch.uint8:
            q = q.view(torch.uint8)
        return q, scales

    return _quant
