# Copyright (c) 2026 BAAI. All rights reserved.

"""PyTorch reference operations for packed groupwise INT4 and INT8 weights."""

import torch

from vllm_fl.dispatch.backends.reference.impl.fused_moe import _route_experts

# Bound the dense expert matrices materialized for each reference bmm.
_REFERENCE_BATCH_ROWS = 8


def awq_w8a16_linear_reference(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    group_size: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode output-packed AWQ bytes and apply one zero point per group."""
    codes = qweight.view(torch.uint8).reshape(qweight.shape[0], -1).to(x.dtype)
    zeros = qzeros.view(torch.uint8).reshape(qzeros.shape[0], -1)
    groups = torch.arange(codes.shape[0], device=x.device) // group_size
    weight = codes - zeros.index_select(0, groups).to(x.dtype)
    weight = weight * scales.index_select(0, groups).to(x.dtype)
    output = x.reshape(-1, x.shape[-1]) @ weight
    output = output.reshape(*x.shape[:-1], output.shape[-1])
    return output if bias is None else output + bias


def _unpack_int4(packed: torch.Tensor, dim: int) -> torch.Tensor:
    # MoE weights pack pairs along K, while AWQ zero points pack along N.
    return torch.stack((packed & 15, packed >> 4), dim=dim + 1).flatten(dim, dim + 1)


def fused_moe_wna16_torch_impl(
    A,
    B,
    C,
    B_scale,
    B_zp,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    top_k,
    config,
    compute_type,
    use_int8_w8a16,
    use_int4_w4a16,
    block_shape,
):
    """Evaluate routed GEMMs with symmetric GPTQ or explicit AWQ zero points."""
    if use_int4_w4a16 == use_int8_w8a16:
        raise ValueError("Expected exactly one WNA16 weight format")
    experts, width, packed_k = B.shape
    pack_factor = 2 if use_int4_w4a16 else 1
    group_size = block_shape[1]
    k = A.shape[1]
    rows = A.shape[0] * top_k
    if (
        top_k < 1
        or group_size <= 0
        or k % group_size
        or packed_k * pack_factor != k
        or B_scale.shape != (experts, width, k // group_size)
        or C.shape[-1] != width
        or C.numel() != rows * width
    ):
        raise ValueError("Incompatible WNA16 expert weight, scale or output shape")
    if B_zp is not None and (
        width % pack_factor
        or B_zp.shape != (experts, width // pack_factor, k // group_size)
    ):
        raise ValueError("Expected output-packed WNA16 zero points")
    if not rows or not experts:
        C.zero_()
        return

    routes = _route_experts(
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded.reshape(()),
        rows,
        config["BLOCK_SIZE_M"],
    )
    output = C.view(rows, width)
    # Preserve W4A16's small batches and activation-dtype rounding before bmm.
    for start in range(0, rows, _REFERENCE_BATCH_ROWS):
        stop = min(start + _REFERENCE_BATCH_ROWS, rows)
        route = routes[start:stop]
        local = (route >= 0) & (route < experts)
        ids = torch.where(local, route, 0)
        codes = B[ids]
        if use_int4_w4a16:
            codes = _unpack_int4(codes, dim=2)
        if B_zp is None:
            zero = 8 if use_int4_w4a16 else 128
        else:
            zero = B_zp[ids]
            if use_int4_w4a16:
                zero = _unpack_int4(zero, dim=1)
            zero = zero.repeat_interleave(group_size, dim=-1)
        scales = B_scale[ids].repeat_interleave(group_size, dim=-1)
        weight = ((codes.to(A.dtype) - zero) * scales).to(A.dtype)
        inputs = A[torch.arange(start, stop, device=A.device) // top_k]
        result = torch.bmm(weight, inputs.unsqueeze(-1)).squeeze(-1)
        if mul_routed_weight:
            result = (result.float() * topk_weights.reshape(-1)[start:stop, None]).to(
                A.dtype
            )
        output[start:stop].copy_(torch.where(local[:, None], result, 0))
