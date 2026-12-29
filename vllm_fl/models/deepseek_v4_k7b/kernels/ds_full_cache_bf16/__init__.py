# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Opt-in DeepSeek-V4-Pro BF16 full-cache insert for the C550. Call install() in a worker."""

import hashlib
from pathlib import Path

_OPERATOR = "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert"
_SCHEMA = (
    "_C::" + _OPERATOR + "(Tensor($0! -> ) q, Tensor kv, Tensor($1! -> ) k_cache, "
    "Tensor slot_mapping, Tensor position_ids, Tensor cos_sin_cache, float eps, int cache_block_size, "
    "bool apply_q_norm=True) -> ()"
)
_LIBRARY = None


def fingerprint():
    base = Path(__file__).parent
    return {
        name: hashlib.sha256((base / name).read_bytes()).hexdigest()
        for name in ("__init__.py", "generic.py", "metax.py", "fast.py", "dispatch.py")
    }


def install():
    """Install just this CUDA dispatch for the verified C550 schema; keep its alias contract."""
    global _LIBRARY
    if _LIBRARY is not None:
        return
    import flaggems_vllm
    import torch

    from vllm import _custom_ops  # noqa: F401

    from .dispatch import fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert

    if flaggems_vllm.vendor_name != "metax":
        raise RuntimeError(
            f"The BF16 full-cache provider requires MetaX, found {flaggems_vllm.vendor_name}"
        )
    schema = getattr(torch.ops._C, _OPERATOR).default._schema
    if str(schema) != _SCHEMA:
        raise RuntimeError(f"Unexpected native BF16 full-cache ABI: {schema}")
    library = torch.library.Library("_C", "IMPL")
    library.impl(
        _OPERATOR, fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert, "CUDA"
    )
    _LIBRARY = library
