# Copyright (c) 2026 BAAI. All rights reserved.

"""
FlagGems rotary embedding operator implementations.
"""

from __future__ import annotations

import functools
import inspect

import torch

from vllm.platforms import current_platform

if current_platform.device_type == "musa":
    # Absolute import: the FlagGems rotary tests and the MUSA unit tests load
    # this module from its file path, where a relative import has no parent
    # package.
    from vllm_fl.dispatch.backends.flaggems.impl.musa_ops import (
        rotary_embedding as musa_rotary_embedding,
    )


@functools.cache
def _supports_inplace_argument(fn) -> bool:
    try:
        return "inplace" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def rotary_embedding_flaggems(
    obj,
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    rotary_interleaved: bool = False,
    inplace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embedding using FlagGems.

    Args:
        obj: The calling obj (for interface consistency)
        query: Query tensor
        key: Key tensor
        cos: Cosine cache
        sin: Sine cache
        position_ids: Position indices
        rotary_interleaved: Whether to use interleaved rotary
        inplace: Whether to modify tensors in-place

    Returns:
        Tuple of (embedded_query, embedded_key)
    """
    import flag_gems
    from flag_gems.config import use_c_extension

    if (
        current_platform.device_type == "musa"
        and query.device.type == "musa"
        and key.device.type == "musa"
        and torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and not use_c_extension
    ):
        return musa_rotary_embedding(
            query, key, cos, sin, position_ids, rotary_interleaved, inplace
        )

    # The official Ascend implementation in the qwen-vllm_for_ascend branch
    # exposes a six-argument apply_rotary_pos_emb without ``inplace``.  The
    # common Gems wrapper assumes the seven-argument API when the C extension
    # is disabled, even for inplace=False, so call the backend implementation
    # directly in that case. Keep the caller's mutation contract: this kernel
    # always allocates outputs, and inplace=True requires copying them back.
    if (
        getattr(flag_gems, "vendor_name", None) == "ascend"
        and not use_c_extension
        and not _supports_inplace_argument(flag_gems.apply_rotary_pos_emb)
    ):
        # The pinned Ascend kernel addresses its outputs with the input
        # strides, even though it allocates them with empty_like(). Packed
        # QKV/partial-RoPE views can have gaps that empty_like() removes.
        # Pass compact work tensors so the input and output strides agree.
        query_work = query.contiguous()
        key_work = key.contiguous()
        q_embed, k_embed = flag_gems.apply_rotary_pos_emb(
            query_work,
            key_work,
            cos,
            sin,
            position_ids,
            rotary_interleaved,
        )
        if inplace:
            if q_embed is not query:
                query.copy_(q_embed)
            if k_embed is not key:
                key.copy_(k_embed)
            return query, key
        return q_embed, k_embed

    from flaggems_vllm import apply_rotary_pos_emb as gems_rope_forward

    # The pinned FlagGems-vllm GCU in-place split-half kernel corrupts values
    # for both compact and packed Q/K views. Its out-of-place path preserves
    # the same dtype and arithmetic, so copy those outputs back to retain the
    # caller's storage/stride contract. Remove this adapter once the native
    # GCU in-place provider passes the split-half value/mutation regression.
    if query.device.type == "gcu" and inplace and not rotary_interleaved:
        q_embed, k_embed = gems_rope_forward(
            query,
            key,
            cos,
            sin,
            position_ids=position_ids,
            rotary_interleaved=rotary_interleaved,
            inplace=False,
        )
        query.copy_(q_embed)
        key.copy_(k_embed)
        return query, key

    # The NVIDIA inplace kernel can overwrite a rotation partner before
    # another warp loads it. Compute both outputs before copying either back,
    # preserving packed/partial-RoPE views and the caller's mutation contract.
    nvidia_inplace = inplace and getattr(flag_gems, "vendor_name", None) == "nvidia"
    # T-Head PPU's in-place split-half kernel has the same read/write race on
    # contiguous Q/K; packed views take the safe non-contiguous path. Compute
    # out of place and copy back so both layouts keep the caller's values,
    # tensors and strides.
    thead_inplace = inplace and getattr(flag_gems, "vendor_name", None) == "thead"
    # MetaX's split-half kernel has the same rotation-partner race for
    # multi-token packed QKV views. Keep the FGV provider and preserve the
    # caller's in-place contract through its out-of-place API and copyback.
    metax_inplace = (
        inplace
        and not rotary_interleaved
        and getattr(flag_gems, "vendor_name", None) == "metax"
    )
    copyback_inplace = nvidia_inplace or thead_inplace or metax_inplace
    result = gems_rope_forward(
        query,
        key,
        cos,
        sin,
        position_ids=position_ids,
        rotary_interleaved=rotary_interleaved,
        inplace=inplace and not copyback_inplace,
    )
    if copyback_inplace:
        q_embed, k_embed = result
        query.copy_(q_embed)
        key.copy_(k_embed)
        return query, key
    if inplace and getattr(flag_gems, "vendor_name", None) == "ascend":
        from vllm_fl.dispatch.backends.vendor.ascend.impl.rotary import (
            restore_flaggems_rotary_inplace,
        )

        return restore_flaggems_rotary_inplace(query, key, result)
    return result
