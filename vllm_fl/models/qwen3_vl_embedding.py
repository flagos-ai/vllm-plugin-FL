# SPDX-License-Identifier: Apache-2.0
"""Opt-in text pooling profile for a single MetaX C550."""

import os

# Read once in the worker process, outside any graph capture.
E1_ENABLED = os.environ.get("VLLM_FL_QWEN3_VL_EMBEDDING_E1") == "1"


def use_text_profile(config, platform) -> bool:
    """Reject accidental use on generation or distributed workers."""
    if not E1_ENABLED:
        return False
    from vllm_fl import envs

    model = config.model_config
    text = model.hf_text_config
    parallel = config.parallel_config
    if not (
        platform.vendor_name == "metax"
        and model.runner_type == "pooling"
        and model.hf_config.model_type == "qwen3_vl"
        and text.hidden_size == 4096
        and text.num_key_value_heads == 8
        and str(model.dtype) == "torch.bfloat16"
        and parallel.tensor_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size == 1
        and not config.use_v2_model_runner
        and envs.USE_FLAGGEMS
    ):
        raise ValueError(
            "Qwen3-VL-Embedding-8B E1 requires MetaX, single-device BF16 "
            "pooling, the V1 runner and FlagGems"
        )
    return True


def can_write_packed(key, value, kc, vc, slots, mode, ks, vs, torch) -> bool:
    """Check only metadata. The scheduler owns positive slot uniqueness."""
    tensors = (key, value, kc, vc, slots, ks, vs)
    if mode != "auto" or not all(
        isinstance(x, torch.Tensor) and x.layout == torch.strided for x in tensors
    ):
        return False
    if key.device.type != "cuda" or any(x.device != key.device for x in tensors):
        return False
    if any(x.is_neg() or x.is_conj() for x in tensors):
        return False
    if any(x.dtype != torch.bfloat16 for x in (key, value, kc, vc)):
        return False
    if any(x.dtype != torch.float32 or x.numel() != 1 for x in (ks, vs)):
        return False
    if key.ndim != 3 or key.shape[1:] != (8, 128) or value.shape != key.shape:
        return False
    for x in (key, value):
        if x.stride()[1:] != (128, 1) or x.stride(0) < 1024:
            return False
    if (
        slots.ndim != 1
        or slots.dtype != torch.int64
        or not slots.is_contiguous()
        or slots.numel() > key.shape[0]
    ):
        return False
    # Both views are slices of the same [..., 256] allocation. A block
    # can have trailing padding; tokens and heads must be interleaved.
    if (
        kc.ndim != 4
        or kc.shape[0] < 1
        or kc.shape[1:] != (16, 8, 128)
        or vc.shape != kc.shape
        or kc.stride() != vc.stride()
        or kc.stride()[1:] != (2048, 256, 1)
        or kc.stride(0) < 32768
        or vc.storage_offset() != kc.storage_offset() + 128
    ):
        return False
    base = kc.untyped_storage().data_ptr()
    return (
        base != 0
        and vc.untyped_storage().data_ptr() == base
        and all(
            x.untyped_storage().data_ptr() != base for x in (key, value, slots, ks, vs)
        )
    )
