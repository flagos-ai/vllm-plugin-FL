# Copyright (c) 2026 BAAI. All rights reserved.
"""MoE reference operations using the active platform's PyTorch backend."""

import torch


def moe_align_block_size_torch(
    topk_ids,
    block_size,
    num_experts,
    expert_map=None,
    pad_sorted_ids=False,
    ignore_invalid_experts=False,
):
    flat = topk_ids.reshape(-1)
    count = flat.numel()
    capacity = count + num_experts * (block_size - 1)
    if pad_sorted_ids:
        capacity = (capacity + block_size - 1) // block_size * block_size
    if count < num_experts:
        capacity = min(capacity, count * block_size)
    valid = (flat >= 0) & (flat < num_experts)
    safe_ids = flat.clamp(0, num_experts - 1).long()
    if ignore_invalid_experts and expert_map is not None:
        valid = valid & (expert_map[safe_ids] >= 0)
    labels = torch.where(valid, safe_ids, num_experts)
    order = torch.argsort(labels, stable=True)
    sorted_labels = labels[order]
    boundaries = torch.searchsorted(
        sorted_labels, torch.arange(num_experts + 1, device=flat.device)
    )
    counts = boundaries[1:] - boundaries[:-1]
    padded = (counts + block_size - 1) // block_size * block_size
    starts = padded.cumsum(0) - padded
    sorted_labels = sorted_labels.clamp_max(num_experts - 1)
    ranks = torch.arange(count, device=flat.device) - boundaries[sorted_labels]
    destinations = starts[sorted_labels] + ranks
    destinations = torch.where(valid[order], destinations, capacity)
    sorted_ids = torch.full(
        (capacity + 1,), count, dtype=torch.int32, device=flat.device
    )
    sorted_ids.scatter_(0, destinations, order.to(torch.int32))
    sorted_ids = sorted_ids[:capacity]
    blocks = (capacity + block_size - 1) // block_size
    block_positions = torch.arange(blocks, device=flat.device) * block_size
    experts = torch.searchsorted(padded.cumsum(0), block_positions, right=True)
    experts = experts.clamp_max(num_experts - 1).to(torch.int32)
    if expert_map is not None:
        experts = expert_map[experts.long()]
    return sorted_ids, experts, padded.sum().to(torch.int32).reshape(1)


def moe_sum_torch(inp, out):
    torch.sum(inp, dim=1, out=out)


def topk_softmax_torch(
    weights, indices, token_expert_indices, logits, renormalize=False
):
    probabilities = torch.softmax(logits.float(), dim=-1)
    values, selected = probabilities.topk(weights.shape[-1], dim=-1)
    if renormalize:
        values = values / values.sum(-1, keepdim=True)
    weights.copy_(values)
    indices.copy_(selected)
    token_expert_indices.copy_(
        torch.arange(indices.numel(), device=indices.device).reshape_as(indices)
    )
    return weights, indices


def grouped_topk_torch(
    scores,
    n_group,
    topk_group,
    topk,
    renormalize,
    routed_scaling_factor,
    bias,
    scoring_func=0,
):
    values = scores.float() if scoring_func == 0 else scores.float().sigmoid()
    selection = values if bias is None else values + bias
    grouped = selection.reshape(selection.shape[0], n_group, -1)
    group_scores = (
        grouped.topk(min(2, grouped.shape[-1]), dim=-1).values.sum(-1)
        if bias is not None
        else grouped.amax(-1)
    )
    selected_groups = group_scores.topk(topk_group, dim=-1).indices
    group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(
        1, selected_groups, True
    )
    mask = group_mask.unsqueeze(-1).expand_as(grouped).reshape_as(selection)
    ids = selection.masked_fill(~mask, float("-inf")).topk(topk, dim=-1).indices
    weights = values.gather(1, ids)
    if renormalize:
        weights = weights / weights.sum(-1, keepdim=True)
    return weights * routed_scaling_factor, ids.to(torch.int32)


def _route_experts(sorted_ids, experts, padded, rows, block_m):
    """Invert the padded expert blocks without reading device counts on the host."""
    experts = experts.flatten().long()
    if sorted_ids is None:
        # In the naive layout each route occupies its own padded block.
        active = torch.arange(rows, device=experts.device) * block_m < padded
        return torch.where(active, experts[:rows], -1)

    lanes = torch.arange(sorted_ids.numel(), device=experts.device)
    valid = (lanes < padded) & (sorted_ids >= 0) & (sorted_ids < rows)
    # Discard padding in a sentinel row. Unassigned routes stay nonlocal.
    targets = torch.where(valid, sorted_ids, rows).long()
    routes = experts.new_full((rows + 1,), -1)
    routes.scatter_(0, targets, torch.where(valid, experts[lanes // block_m], -1))
    return routes[:rows]


def fused_moe_torch(
    A,
    B,
    C,
    A_scale,
    B_scale,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    top_k,
    config,
    compute_type,
    use_fp8_w8a8,
    use_int8_w8a8,
    use_int8_w8a16,
    use_int4_w4a16,
    per_channel_quant,
    block_shape=None,
    B_bias=None,
):
    """Write one projection per route. Accumulate and apply bias/weights in FP32."""
    rows = A.shape[0] * top_k
    experts, n, packed_k = B.shape
    k = A.shape[1]
    if top_k < 1 or C.numel() != rows * n or C.shape[-1] != n:
        raise ValueError("Expected one output vector per MoE route")
    if not rows:
        return
    if not experts:
        C.zero_()
        return
    if mul_routed_weight and (topk_weights is None or topk_weights.numel() != rows):
        raise ValueError("Expected one weight per MoE route")
    if sum((use_fp8_w8a8, use_int8_w8a8, use_int8_w8a16, use_int4_w4a16)) > 1:
        raise ValueError("MoE quantization modes are mutually exclusive")
    w8a8 = use_fp8_w8a8 or use_int8_w8a8
    weight_only = use_int8_w8a16 or use_int4_w4a16
    if (w8a8 or weight_only) and B_scale is None:
        raise ValueError("Quantized expert weights require B_scale")
    if w8a8 and A_scale is None:
        raise ValueError("W8A8 activations require A_scale")
    if packed_k * (2 if use_int4_w4a16 else 1) != k:
        raise ValueError("Invalid packed expert weight width")
    if not w8a8 and not weight_only and (A_scale is not None or B_scale is not None):
        raise ValueError("Unexpected scales for unquantized expert weights")

    group_n, group_k = block_shape or (0, 0)
    if group_k < 0 or (w8a8 and group_k and group_n <= 0) or (weight_only and group_n):
        raise ValueError("Invalid MoE quantization block shape")
    groups = (k + group_k - 1) // group_k if group_k else 1
    if w8a8:
        scale_rows = A.shape[0] if group_k or per_channel_quant else 1
        token_scales = A_scale.float().reshape(scale_rows, groups)
        channels = (
            (n + group_n - 1) // group_n if group_k else (n if per_channel_quant else 1)
        )
        weight_scales = B_scale.reshape(experts, channels, groups)
    elif weight_only:
        weight_scales = B_scale.reshape(experts, n, groups)
    routes = _route_experts(
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded.reshape(()),
        rows,
        config["BLOCK_SIZE_M"],
    )
    # Callers pass either a torch dtype or a kernel dtype such as fp16.
    dtype = (
        compute_type
        if isinstance(compute_type, torch.dtype)
        else {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }.get(getattr(compute_type, "name", None), C.dtype)
    )
    output = C.view(rows, n)
    # Bound temporary weight gathers independently of the number of routes.
    chunk = max(1, (8 * 1024 * 1024) // (n * k))
    for start in range(0, rows, chunk):
        stop = min(rows, start + chunk)
        route = routes[start:stop]
        local = (route >= 0) & (route < experts)
        ids = torch.where(local, route, 0)
        tokens = torch.arange(start, stop, device=A.device) // top_k
        x = A.index_select(0, tokens).float()
        weight = B.index_select(0, ids)
        if use_int4_w4a16:
            packed = weight.to(torch.uint8)
            weight = (
                torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).float() - 8
            )
        elif use_int8_w8a16 and B.dtype == torch.uint8:
            weight = weight.float() - 128
        else:
            weight = weight.float()
        if w8a8 or weight_only:
            scales = weight_scales.index_select(0, ids).float()
            if group_k:
                if w8a8:
                    scales = scales.repeat_interleave(group_n, dim=1)[:, :n]
                    x = (
                        x
                        * token_scales[tokens].repeat_interleave(group_k, dim=1)[:, :k]
                    )
                weight = weight * scales.repeat_interleave(group_k, dim=2)[:, :, :k]
        result = torch.bmm(weight, x.unsqueeze(-1)).squeeze(-1)
        if (w8a8 or weight_only) and not group_k:
            if w8a8:
                result *= token_scales[tokens] if per_channel_quant else token_scales
            result *= scales.squeeze(-1)
        if B_bias is not None:
            result += B_bias[ids].float()
        if mul_routed_weight:
            result *= topk_weights.reshape(-1)[start:stop, None].float()
        output[start:stop].copy_(torch.where(local[:, None], result, 0).to(dtype))
