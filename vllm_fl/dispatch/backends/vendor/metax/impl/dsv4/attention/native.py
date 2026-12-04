# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""FGV bindings loaded by the model bridge before graph capture."""

import importlib

import triton

from .launch import local_autotune, local_launch

_decode = importlib.import_module("flaggems_vllm.ops.flash_mla_with_kvcache")
FlashMLASchedMeta = _decode.FlashMLASchedMeta
_can_use_tle_dense_decode = _decode._can_use_tle_dense_decode
_tle_dense_decode_launch = getattr(_decode, "_tle_dense_decode_launch", None)
_sparse_decode_kernel = local_autotune(
    _decode._sparse_decode_kernel,
    configs=[
        triton.Config({"BK": 32, "BH": 16}, num_warps=4, num_stages=1),
        triton.Config({"BK": 16, "BH": 16}, num_warps=4, num_stages=1),
    ],
    key=["HQ", "DQK", "TOPK", "HAVE_ATTN_SINK", "HAVE_TOPK_LENGTH", "IS_FP8"],
)
_sparse_decode_model1_kernel = local_launch(
    _decode._sparse_decode_model1_kernel,
    {"BK": 16, "BH": 16, "num_warps": 2, "num_stages": 1},
)
_dense_decode_kernel = local_autotune(
    _decode._dense_decode_kernel,
    configs=[
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_H": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1),
    ],
    key=["HQ", "DQK", "HAVE_CAUSAL"],
)

_prefill = importlib.import_module("flaggems_vllm.ops.flashmla_sparse")
triton_flash_mla_sparse_fwd = local_launch(
    _prefill.triton_flash_mla_sparse_fwd,
    {"BK": 16, "BH": 16, "num_warps": 2, "num_stages": 2},
)
