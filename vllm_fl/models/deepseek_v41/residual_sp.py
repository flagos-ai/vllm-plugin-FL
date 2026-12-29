# SPDX-License-Identifier: Apache-2.0
"""Per-forward token ownership for the eager residual-SP model path."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context

_active = ContextVar("deepseek_v41_residual_sp", default=None)
_QUALIFIED_ROWS = 8192


def active_token_shard():
    return _active.get()


class TokenShard:
    """Keep canonical whole-batch row ownership, including mixed decode rows."""

    def __init__(self, rows, group):
        self.rows, self.group = rows, group
        self.size, self.rank = group.world_size, group.rank_in_group
        self.capacity = (rows + self.size - 1) // self.size
        self.start = min(rows, self.rank * self.capacity)
        self.stop = min(rows, self.start + self.capacity)
        self.valid_rows = self.stop - self.start

    def partition(self, value):
        if value.shape[0] != self.rows:
            raise ValueError("residual SP partition requires the full batch")
        result = value[self.start : self.stop].contiguous()
        if self.valid_rows == self.capacity:
            return result
        padded = value.new_empty((self.capacity, *value.shape[1:]))
        padded[: self.valid_rows].copy_(result)
        padded[self.valid_rows :].zero_()
        return padded

    def gather(self, local):
        if local.shape[0] != self.capacity:
            raise ValueError("residual SP gather requires a padded local shard")
        return self.group.all_gather(local.contiguous(), dim=0)[: self.rows]

    def sum_scatter(self, partial):
        """Retain the reference reduction order, then keep this owner's rows.

        Native BF16 RS changes rounding before the next quantized layer.
        Reuse the original TP all-reduce without restoring the 4H residual.
        """
        if partial.shape[0] != self.rows:
            raise ValueError("residual SP reduction requires full-batch partials")
        return self.partition(self.group.all_reduce(partial.contiguous()))

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)


def maybe_token_shard(enabled, rows):
    # Keep unqualified row counts on the reference path. Small local mHC
    # shapes may also switch between native TF32 and IEEE implementations.
    if (
        not enabled
        or rows != _QUALIFIED_ROWS
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    context = get_forward_context()
    if (
        context.cudagraph_runtime_mode != CUDAGraphMode.NONE
        or not isinstance(context.attn_metadata, dict)
        or context.dp_metadata is None
    ):
        return None
    # local_sizes belongs to MoERunner's temporary context and is unset at
    # model entry. This scheduler-owned tensor is already on CPU.
    sizes = context.dp_metadata.num_tokens_across_dp_cpu
    if sizes.device.type != "cpu":
        raise ValueError("residual SP requires existing CPU DP row metadata")
    if max(sizes.tolist()) < _QUALIFIED_ROWS:
        return None
    group = get_tp_group()
    if group.world_size != 8:
        raise ValueError("residual SP requires the configured TP8 group")
    return TokenShard(rows, group)


def row_parallel_partial(layer, value):
    """Use the existing quantized Linear method without its final all-reduce."""
    if not layer.input_is_parallel or layer.bias is not None:
        raise NotImplementedError("residual SP requires bias-free parallel input")
    return layer.quant_method.apply(layer, value, None)
