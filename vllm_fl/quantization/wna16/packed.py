"""Load symmetric group-128 GPTQ weights into rank-local expert banks."""

import torch


def supports_grouped_shard(intermediate_size, tp_size):
    return (
        tp_size > 0
        and intermediate_size > 0
        and intermediate_size % (tp_size * 128) == 0
    )


def sorted_channels(projection):
    groups = projection["g_idx"]
    q = projection["qweight"]
    scales = projection["scales"]
    zeros = projection["qzeros"]
    k, n = groups.numel(), q.size(1)
    if (
        groups.shape != (k,)
        or groups.dtype != torch.int32
        or k % 128
        or q.dtype != torch.int32
        or q.shape != (k // 8, n)
        or scales.shape != (k // 128, n)
        or zeros.dtype != torch.int32
        or zeros.shape != (k // 128, n // 8)
        or not (zeros == 0x77777777).all()
    ):
        raise ValueError("Expected symmetric AutoGPTQ group-128 projection")
    order = groups.argsort(stable=True)
    if not torch.equal(groups[order], torch.arange(k, device=q.device) // 128):
        raise ValueError("Incomplete activation-order groups")
    return order


def pack_projection(projection, inputs, outputs):
    """Convert input-packed GPTQ words to output-major bytes."""
    words = projection["qweight"].index_select(1, outputs)
    codes = (words[inputs // 8] >> ((inputs % 8) * 4)[:, None]) & 15
    return (codes[::2] | (codes[1::2] << 4)).T.to(torch.uint8).contiguous()


def prepare_expert(expert, rank, tp, dtype):
    """Keep gate/up outputs aligned with the sorted input groups of down."""
    gate, up, down = (expert[name] for name in ("w1", "w3", "w2"))
    order = sorted_channels(gate)
    if not torch.equal(order, sorted_channels(up)):
        raise ValueError("Fused gate/up requires matching expert input groups")
    intermediate_order = sorted_channels(down)
    intermediate = len(intermediate_order)
    if not 0 <= rank < tp or not supports_grouped_shard(intermediate, tp):
        raise ValueError("TP shard must contain complete sorted down groups")
    width = intermediate // tp
    start = rank * width
    selected = intermediate_order[start : start + width]
    outputs = torch.arange(len(order), device=order.device)
    w13 = torch.cat([pack_projection(branch, order, selected) for branch in (gate, up)])
    s13 = torch.cat([branch["scales"][:, selected].T for branch in (gate, up)])
    w2 = pack_projection(down, selected, outputs)
    s2 = down["scales"][start // 128 : (start + width) // 128].T
    return (
        order.to(torch.int32),
        w13,
        w2,
        s13.to(dtype).contiguous(),
        s2.to(dtype).contiguous(),
    )


def local_tensor(value, field, shard, rank, tp):
    """Slice contiguous GPTQ groups on the projection's TP partition axis."""
    down = shard == "w2"
    k, n = (512, 2048) if down else (2048, 512)
    shapes = {
        "g_idx": (k,),
        "qzeros": (k // 128, n // 8),
        "qweight": (k // 8, n),
        "scales": (k // 128, n),
    }
    if (
        not 0 <= rank < tp
        or not supports_grouped_shard(k if down else n, tp)
        or value.shape != shapes[field]
    ):
        raise ValueError(f"Unexpected {shard}.{field} shape {value.shape} or TP shard")
    if field != "scales" and value.dtype != torch.int32:
        raise ValueError(f"Expected packed GPTQ int32 for {field}")
    if field == "g_idx":
        expected = torch.arange(k, device=value.device, dtype=value.dtype) // 128
        if not torch.equal(value, expected):
            raise ValueError("Noncanonical group index in no-act-order weights")
        return None
    if field == "qzeros":
        if not torch.all(value == 0x77777777):
            raise ValueError("Expected symmetric GPTQ zero point")
        return None
    axis = 0 if down else 1
    width = value.shape[axis] // tp
    transposed = value.narrow(axis, rank * width, width).T.contiguous()
    return transposed.view(torch.uint8) if field == "qweight" else transposed
