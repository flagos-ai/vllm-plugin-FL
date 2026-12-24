# Copyright (c) 2026 BAAI. All rights reserved.

"""Routed expert products for symmetric INT4 MoE using PyTorch."""

import torch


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
    """Evaluate packed routed GEMMs with bounded PyTorch temporaries."""
    if B_zp is not None or not use_int4_w4a16 or use_int8_w8a16:
        raise NotImplementedError("Reference WNA16 currently supports symmetric INT4")
    block_m = config["BLOCK_SIZE_M"]
    rows = C.numel() // C.shape[-1]
    output = C.view(rows, C.shape[-1])
    # Sorting is only metadata; reconstruct a route for each output row.
    lane = torch.arange(sorted_token_ids.numel(), device=A.device)
    valid = (
        (lane < num_tokens_post_padded[0])
        & (sorted_token_ids < rows)
        & (sorted_token_ids >= 0)
    )
    routed = expert_ids[(lane // block_m).long()]
    destinations = sorted_token_ids.clamp(0, rows).long()
    routes = torch.full((rows + 1,), -1, dtype=torch.int32, device=A.device)
    routes.scatter_(
        0, torch.where(valid, destinations, rows), torch.where(valid, routed, -1)
    )
    group = block_shape[1]
    for start in range(0, rows, 8):
        stop = min(start + 8, rows)
        ids = routes[start:stop].long()
        packed = B[ids.clamp_min(0)]
        unpacked = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
        scales = B_scale[ids.clamp_min(0)].repeat_interleave(group, dim=-1)
        weight = ((unpacked.to(A.dtype) - 8) * scales).to(A.dtype)
        inputs = A[(torch.arange(start, stop, device=A.device) // top_k).long()]
        result = torch.bmm(weight, inputs.unsqueeze(-1)).squeeze(-1)
        if mul_routed_weight:
            result = (result.float() * topk_weights.reshape(-1)[start:stop, None]).to(
                A.dtype
            )
        output[start:stop].copy_(torch.where((ids >= 0)[:, None], result, 0))
