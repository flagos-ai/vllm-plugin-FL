# SPDX-License-Identifier: Apache-2.0
"""HY4 Final's local decode-length update for the vLLM 0.24 indexer."""

from functools import update_wrapper
from types import FunctionType

import torch

from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerBackend,
    DeepseekV32IndexerMetadataBuilder,
)


class _BuilderOps:
    def __getattr__(self, name):
        return getattr(torch, name)

    def diff(self, value, *args, **kwargs):
        # In vLLM 0.24 only the GPU decode prefix uses diff(..., out=...).
        # The host prefill and decode lengths must keep torch.diff semantics.
        out = kwargs.get("out")
        if (
            not args
            and len(kwargs) == 1
            and out is not None
            and value.is_cuda
            and value.ndim == 1
            and value.dtype == torch.int32
            and value.numel() > 1
            and out.device == value.device
            and out.dtype == value.dtype
            and out.shape == (value.numel() - 1,)
        ):
            from flag_gems.ops.sub import sub_func

            return sub_func(value[1:], value[:-1], 1, out0=out)
        return torch.diff(value, *args, **kwargs)


def _local_build(build):
    # This version has no decode-length hook. Bind only this subclass's
    # build method to a private namespace, leaving torch and vLLM untouched.
    if (
        not isinstance(build, FunctionType)
        or build.__globals__.get("torch") is not torch
    ):
        return build
    local = FunctionType(
        build.__code__,
        dict(build.__globals__, torch=_BuilderOps()),
        build.__name__,
        build.__defaults__,
        build.__closure__,
    )
    local.__kwdefaults__ = build.__kwdefaults__
    return update_wrapper(local, build)


class _FinalBuilder(DeepseekV32IndexerMetadataBuilder):
    build = _local_build(DeepseekV32IndexerMetadataBuilder.build)


class _FinalBackend(DeepseekV32IndexerBackend):
    @staticmethod
    def get_builder_cls():
        return _FinalBuilder


class FinalIndexerCache(DeepseekV32IndexerCache):
    def get_attn_backend(self):
        return _FinalBackend
