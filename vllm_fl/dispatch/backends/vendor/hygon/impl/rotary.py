# Copyright (c) 2026 BAAI. All rights reserved.

"""RoPE using the installed LightOp positional encoding operator."""

import torch


@torch.library.custom_op(
    "vllm_fl::hygon_rotary_embedding", mutates_args=("query", "key")
)
def _apply_rotary(
    query: torch.Tensor,
    key: torch.Tensor | None,
    positions: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cache: torch.Tensor | None,
    is_neox: bool,
) -> None:
    from lightop.op import rotary_embedding_fuse

    # RotaryEmbeddingFL passes two views of its packed cache.
    if cache is not None:
        left, right = cache.chunk(2, dim=-1)
        if not (cos.is_set_to(left) and sin.is_set_to(right)):
            cache = None
    if cache is None:
        cache = torch.cat((cos, sin), dim=-1)
    rotary_embedding_fuse(
        positions.long().contiguous(),
        query,
        key,
        query.size(-1),
        cache.to(query).contiguous(),
        is_neox,
    )


def rotary_embedding_hygon(
    obj,
    query,
    key,
    cos,
    sin,
    position_ids,
    rotary_interleaved=False,
    inplace=True,
):
    if (
        query.ndim != 3
        or position_ids.ndim != 1
        or query.size(0) != position_ids.numel()
    ):
        raise NotImplementedError(
            "LightOp RoPE requires [tokens, heads, dim] input and 1D positions"
        )
    if query.stride(-1) != 1 or position_ids.device != query.device:
        raise NotImplementedError(
            "LightOp RoPE requires packed head elements and positions on the query device"
        )
    if key is not None and (
        key.ndim != 3
        or key.size(0) != query.size(0)
        or key.size(-1) != query.size(-1)
        or key.dtype != query.dtype
        or key.device != query.device
        or key.stride(-1) != 1
        or key.size(1) == 0
        or query.size(1) % key.size(1) != 0
    ):
        raise NotImplementedError(
            "LightOp RoPE requires compatible query and key tensors"
        )
    if cos.ndim != 2 or cos.shape != sin.shape or cos.size(-1) * 2 != query.size(-1):
        raise NotImplementedError(
            "LightOp RoPE requires half-width cosine and sine caches"
        )
    if not inplace:
        query = query.clone()
        key = key.clone() if key is not None else None
    if query.numel():
        _apply_rotary(
            query,
            key,
            position_ids,
            cos,
            sin,
            getattr(obj, "cos_sin_cache", None),
            not rotary_interleaved,
        )
    return query, key
