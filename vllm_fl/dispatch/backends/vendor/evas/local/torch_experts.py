# Copyright (c) 2026 BAAI. All rights reserved.
"""Correctness-first experts loop for shapes the evas MoE fast path declines.

The evas fast path requires both the hidden and the intermediate width to be a
multiple of its alignment (32 for unquantized calls, 256 for fp8, which this
predicate never sees because every quantized scheme is refused below).  A
declined call has no other route: the generic upstream body that runs instead
calls the evas ``invoke_fused_moe_triton_kernel`` without a ``gemm_stage``,
which the double-die gate rejects ("standalone double-die MoE requires
explicit gemm_stage"); the dispatch fallback that follows is a Triton kernel
that does not compile on EVAS.  The kernel's own tile floor -- a
power-of-two divisor of at least 16 of the output width,
``get_default_config`` in FlagGems ``_evas/fused/fused_moe.py`` -- is weaker
than that gate, so the gate, not the floor, is the boundary the loop covers.

This helper covers that gap: an unquantized MoE whose hidden or intermediate
width is not a multiple of 32 is computed as a per-expert loop with
``torch.einsum`` (the one GEMM form that is correct on LPU at these shapes --
``matmul``/``mm`` return garbage there, bf16 and fp32 alike).  It is a
fixture-scale path only: the predicate refuses anything the evas fast path can
serve, so production MoE never takes it.

"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.model_executor.layers.fused_moe.activation import MoEActivation

__all__ = [
    "FAST_PATH_ALIGNMENT",
    "KERNEL_MIN_FEATURE",
    "torch_experts",
    "torch_experts_serves",
]

# ``get_default_config`` requires a power-of-two divisor of the output width
# that is at least this large; a width below it has none.  The evas fast path
# applies a stricter rule (``_kernel_cannot_serve`` in
# ``patches/ops_fallback/triton_experts_fl.py``) and only reaches the kernel
# for widths aligned to FAST_PATH_ALIGNMENT, so that gate -- not this floor --
# is the boundary the loop has to cover.
KERNEL_MIN_FEATURE = 16

# The fast path's alignment for every call this predicate can see (it refuses
# all quantized schemes, whose alignment there is 256).  ``_kernel_cannot_serve``
# imports this constant, so the gate and the loop cannot drift apart: the loop
# takes exactly the shapes the gate declines for width reasons, and never one it
# accepts.
FAST_PATH_ALIGNMENT = 32


# The activation subset this helper implements in plain torch, with the same
# formulas as ``vllm_fl.ops.fused_moe.activation.apply_moe_activation`` for
# the same enum values.  The variants backed by CUDA-only custom ops
# (SWIGLUOAI, SWIGLUSTEP, SWIGLUOAI_UNINTERLEAVE) stay out; they never appear
# on the small fixtures this path serves, and the predicate refuses them.
def _activate(activation: MoEActivation, gate_up: torch.Tensor) -> torch.Tensor:
    if activation == MoEActivation.SILU:
        return (
            F.silu(gate_up[..., : gate_up.shape[-1] // 2])
            * gate_up[..., gate_up.shape[-1] // 2 :]
        )
    if activation == MoEActivation.GELU:
        return (
            F.gelu(gate_up[..., : gate_up.shape[-1] // 2])
            * gate_up[..., gate_up.shape[-1] // 2 :]
        )
    if activation == MoEActivation.SILU_NO_MUL:
        return F.silu(gate_up)
    if activation == MoEActivation.GELU_NO_MUL:
        return F.gelu(gate_up)
    if activation == MoEActivation.RELU2_NO_MUL:
        return torch.square(F.relu(gate_up))
    raise ValueError(f"Unsupported activation for the torch experts loop: {activation}")


_SUPPORTED_ACTIVATIONS = frozenset(
    a
    for a in (
        MoEActivation.SILU,
        MoEActivation.GELU,
        MoEActivation.SILU_NO_MUL,
        MoEActivation.GELU_NO_MUL,
        MoEActivation.RELU2_NO_MUL,
    )
)


def torch_experts_serves(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    quant_config,
    per_act_token_quant: bool,
    block_shape,
    activation: MoEActivation,
    expert_map: torch.Tensor | None,
    global_num_experts: int,
    lora_context,
    clamp_limit,
) -> bool:
    """Whether the loop can serve this call instead of the evas kernel.

    True only for an unquantized, unclamped, non-LoRA MoE whose hidden or
    intermediate width is not a multiple of ``FAST_PATH_ALIGNMENT``, i.e. a
    shape the fast path declines and no other route can serve.  Everything
    else keeps its existing path.
    """
    if lora_context is not None or clamp_limit is not None:
        return False
    if expert_map is not None:
        return False
    if quant_config.use_fp8_w8a8 or quant_config.use_int8_w8a8:
        return False
    if quant_config.use_int8_w8a16 or quant_config.use_int4_w4a16:
        return False
    if per_act_token_quant or block_shape is not None:
        return False
    if activation not in _SUPPORTED_ACTIVATIONS:
        return False
    if hidden_states.dim() != 2 or hidden_states.size(0) == 0:
        return False
    if w1.dim() != 3 or w1.size(1) % 2:
        return False
    if global_num_experts not in (-1, w1.size(0)):
        return False
    hidden = hidden_states.size(1)
    intermediate = w1.size(1) // 2
    return hidden % FAST_PATH_ALIGNMENT != 0 or intermediate % FAST_PATH_ALIGNMENT != 0


def torch_experts(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
    apply_router_weight_on_input: bool,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    output: torch.Tensor,
) -> None:
    """Per-expert Gate/Up -> activation -> Down, accumulated into ``output``.

    Routing is applied by masking: each (token, slot) pair contributes its
    expert's output scaled by that slot's weight, exactly as the fused kernels
    sum over ``top_k``.  Accumulation is fp32 and the result is cast back on
    the copy, so bf16 fixtures keep their usual tolerance.
    """
    rows, hidden = hidden_states.shape
    num_experts = w1.shape[0]
    top_k = int(topk_ids.size(1))
    device = hidden_states.device

    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    acc = torch.zeros((rows, hidden), dtype=torch.float32, device=device)

    for slot in range(top_k):
        ids = topk_ids[:, slot]
        weights = topk_weights[:, slot]
        # Router weights on the input scale each token's activation before the
        # expert sees it; on the output they scale the expert result instead.
        xin = x * weights.to(x.dtype)[:, None] if apply_router_weight_on_input else x
        for expert in range(num_experts):
            mask = ids == expert
            if not bool(mask.any()):
                continue
            gate_up = torch.einsum("mk,nk->mn", xin, w1[expert].to(xin.dtype))
            if w1_bias is not None:
                gate_up = gate_up + w1_bias[expert].to(gate_up.dtype)
            activated = _activate(activation, gate_up)
            down = torch.einsum("mk,nk->mn", activated, w2[expert].to(activated.dtype))
            if w2_bias is not None:
                down = down + w2_bias[expert].to(down.dtype)
            scale = mask.to(torch.float32)
            if not apply_router_weight_on_input:
                scale = scale * weights.to(torch.float32)
            acc = acc + down.to(torch.float32) * scale[:, None]

    output.copy_(acc.to(output.dtype))
