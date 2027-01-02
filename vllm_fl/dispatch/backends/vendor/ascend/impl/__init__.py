# Copyright (c) 2026 BAAI. All rights reserved.

"""
Ascend operator implementations.
https://www.hiascend.com/document/detail/zh/Pytorch/730/apiref/torchnpuCustomsapi/docs/context/torch_npu_list.md
"""

from .activation import silu_and_mul_ascend
from .attention_mask import AttentionMaskBuilder, get_attention_mask_builder
from .normalization import rms_norm_ascend
from .rotary import rotary_embedding_ascend

_ATTENTION_EXPORTS = (
    "AscendAttentionBackend",
    "AscendAttentionBackendImpl",
    "AscendAttentionMetadataBuilder",
    "AscendMetadata",
    "AscendAttentionState",
    "AscendMLABackend",
    "is_torch_npu_available",
)

__all__ = [
    "silu_and_mul_ascend",
    "rms_norm_ascend",
    "rotary_embedding_ascend",
    *_ATTENTION_EXPORTS,
    "AttentionMaskBuilder",
    "get_attention_mask_builder",
]


def __getattr__(name):
    # Importing operator contracts on other platforms must not load torch_npu
    # or install the attention backend's device bindings.
    if name in _ATTENTION_EXPORTS:
        from . import attention

        return getattr(attention, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
