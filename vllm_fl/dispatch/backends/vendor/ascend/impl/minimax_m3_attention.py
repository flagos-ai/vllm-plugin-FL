# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

"""Public FlagAttention providers for the MiniMax M3 BF16 model."""

from functools import cache
from inspect import signature

# Positional and keyword arguments used by vLLM's split prefill/decode forward.
ATTENTION_CALLS = {
    "minimax_m3_index_decode": (11, ("out",)),
    "minimax_m3_index_score": (9, ()),
    "minimax_m3_index_topk": (7, ("out",)),
    "minimax_m3_sparse_attn_decode": (9, ("k_scale", "v_scale")),
    "minimax_m3_sparse_attn": (11, ("k_scale", "v_scale")),
}


@cache
def get_flag_attention_op(name):
    from flag_attn import minimax_sparse_attention
    from flag_attn.runtime.backend import get_backend_name, resolve_operator

    if get_backend_name() != "ascend":
        raise RuntimeError("MiniMax M3 requires the Ascend FlagAttention backend")
    operation = getattr(minimax_sparse_attention, name)
    concrete = operation
    if name == "minimax_m3_sparse_attn":
        # The public prefill facade has a variadic signature. Validate the
        # concrete provider selected by its public operator registry as well.
        concrete = resolve_operator(
            name, "flag_attn.minimax_sparse_attention.sparse_attn", name
        )
    positional, keywords = ATTENTION_CALLS[name]
    signature(concrete).bind(*([None] * positional), **dict.fromkeys(keywords))
    return operation


def has_qk_primitives():
    import torch_npu

    return all(
        callable(getattr(torch_npu, name, None))
        for name in ("npu_rms_norm", "npu_rotary_mul", "npu_scatter_nd_update_")
    )
