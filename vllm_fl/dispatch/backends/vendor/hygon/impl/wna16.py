# Copyright (c) 2026 BAAI. All rights reserved.

"""Routed WNA16 expert products using the installed AITER fused MoE operator."""

from functools import lru_cache

from vllm_fl.dispatch.capabilities import get_vendor_operator

_MOE_CONFIGS = "aiter.ops.triton.utils.moe_config_utils"


def _compatible(candidate, block_m, k, group_size):
    # Both projections reuse the token ordering produced by moe_align_block_size.
    if not isinstance(candidate, dict) or candidate.get("BLOCK_SIZE_M") != block_m:
        return False
    if candidate.get("COMBINE_SCALE_LOAD") or candidate.get("USE_MLS_LOAD"):
        return False
    for key, default in (("BLOCK_SIZE_N", 0), ("BLOCK_SIZE_K", 0), ("num_warps", 4)):
        size = candidate.get(key, default)
        if type(size) is not int or size <= 0 or size & (size - 1):
            return False
    for key in ("GROUP_SIZE_M", "num_stages"):
        value = candidate.get(key, 1)
        if type(value) is not int or value <= 0:
            return False
    # AITER loads packed weights without a K-tail mask.
    tile = candidate["BLOCK_SIZE_K"]
    return (
        candidate["BLOCK_SIZE_N"] >= 16
        and tile >= 16
        and k % tile == 0
        and (group_size % tile == 0 or tile % group_size == 0)
    )


@lru_cache(maxsize=256)
def _get_wna16_config(
    weight_shape: tuple[int, int, int],
    num_tokens: int,
    top_k: int,
    block_m: int,
    group_size: int,
    is_bottom: bool,
    dtype: str,
):
    experts, n, packed_k = weight_shape
    k = packed_k * (2 if dtype == "int4_w4a16" else 1)
    if group_size <= 0 or k % group_size or k % 16:
        raise NotImplementedError(
            f"Unsupported AITER WNA16 layout: K={k}, group_size={group_size}"
        )
    fallback = {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32 if k % 32 == 0 and group_size % 32 == 0 else 16,
        "GROUP_SIZE_M": 1,
        "COMBINE_SCALE_LOAD": False,
        "USE_MLS_LOAD": False,
        "num_warps": 4,
        "num_stages": 1,
    }
    # AITER returns (config, max_block_m) for the down projection. Its
    # nearest tuned entry can use a different M tile than the current routes.
    intermediate, width = (k, n) if is_bottom else (n // 2, packed_k)
    for name, args in (
        ("try_get_optimal_moe_config", (weight_shape, top_k, dtype, num_tokens)),
        (
            "get_default_config",
            (num_tokens, experts, intermediate, width, top_k, dtype),
        ),
    ):
        select = get_vendor_operator(_MOE_CONFIGS, name)
        if not callable(select):
            continue
        try:
            candidate = select(
                *args,
                is_marlin=False,
                block_shape=[0, group_size],
                is_bottom=is_bottom,
            )
        except (OSError, KeyError, TypeError, ValueError):
            # Older AITER releases and incomplete tuning tables may lack this entry.
            continue
        if isinstance(candidate, tuple) and candidate:
            candidate = candidate[0]
        if _compatible(candidate, block_m, k, group_size):
            # Only forward options supported by AITER's grouped GEMM.
            keys = fallback.keys() | {
                "kpack",
                "instruction_sched_variant",
                "sched_latency",
            }
            return {
                **fallback,
                **{key: candidate[key] for key in keys & candidate.keys()},
            }
    return fallback


def fused_moe_wna16(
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
    from aiter.ops.triton.moe_op import fused_moe

    # Down projection flattens A and passes top_k=1. C still has the
    # original [tokens, top_k, channels] layout for both projections.
    launch_config = _get_wna16_config(
        tuple(B.shape),
        C.shape[0],
        C.shape[1],
        config["BLOCK_SIZE_M"],
        block_shape[1],
        mul_routed_weight,
        "int4_w4a16" if use_int4_w4a16 else "int8_w8a16",
    )
    # With explicit sorting and config, AITER uses topk_ids only for its size.
    shape_only_ids = C[..., 0]
    return fused_moe(
        A,
        B,
        C,
        None,
        B_scale,
        B_zp,
        topk_weights,
        shape_only_ids,
        sorted_token_ids,
        None,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        top_k,
        compute_type,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=use_int4_w4a16,
        block_shape=block_shape,
        config=launch_config.copy(),
    )
