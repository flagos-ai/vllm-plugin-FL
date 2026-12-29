# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Byte-preserving transport for equal-size C550 target decode inputs."""

import os

import torch

_ENABLED = os.environ.get("VLLM_FL_METAX_V41_PACKED_DECODE_AG", "0") == "1"


def eligible(hidden, logits, input_ids):
    if not _ENABLED:
        return False
    from vllm.distributed import get_dp_group
    from vllm.forward_context import get_forward_context

    group = get_dp_group()
    metadata = get_forward_context().dp_metadata
    sizes = None if metadata is None else metadata.get_chunk_sizes_across_dp_rank()
    rows = hidden.shape[0]
    supported = (group.world_size == 8 and 0 < rows <= 48) or (
        group.world_size == 2
        and rows in (32, 64)
        and torch.cuda.is_current_stream_capturing()
    )
    return (
        supported
        and sizes is not None
        and len(sizes) == group.world_size
        and all(n == hidden.shape[0] for n in sizes)
        and hidden.ndim == logits.ndim == 2
        and hidden.shape[1] == 5120
        and logits.shape == (hidden.shape[0], 384)
        and input_ids is not None
        and input_ids.shape == (hidden.shape[0],)
        and hidden.dtype == torch.bfloat16
        and logits.dtype == torch.float32
        and input_ids.dtype == torch.int32
        and hidden.is_cuda
        and logits.device == input_ids.device == hidden.device
        and all(x.is_contiguous() for x in (hidden, logits, input_ids))
    )


def dispatch(hidden, logits, input_ids, group, *, scale=None):
    """Use one native AG and restore the original contiguous tensor layouts.

    Buffers are allocated in the caller's native Graph pool during capture;
    replay consumes the captured addresses and fresh input contents. There is
    no module-global workspace, GPU scalar readback or precision conversion.
    """
    if group.world_size == 2:
        from vllm_fl.dispatch import resolve_op

        pack_fields = resolve_op("pack_decode_router_fields")
        unpack_fields = resolve_op("unpack_decode_router_fields")
        packed = pack_fields(hidden, logits, input_ids, scale=scale)
        gathered = group.all_gather(packed, dim=0)
        return unpack_fields(
            gathered, hidden, logits, input_ids, group.world_size, scale=scale
        )

    inputs = (hidden, logits, input_ids)
    lengths = [x.numel() * x.element_size() for x in inputs]
    packed = torch.empty(sum(lengths), dtype=torch.uint8, device=hidden.device)
    offset = 0
    for x, length in zip(inputs, lengths):
        packed[offset : offset + length].copy_(x.view(torch.uint8).reshape(-1))
        offset += length
    gathered = group.all_gather(packed, dim=0).view(group.world_size, -1)
    outputs = []
    offset = 0
    for x, length in zip(inputs, lengths):
        output = torch.empty(
            (group.world_size * x.shape[0], *x.shape[1:]),
            dtype=x.dtype,
            device=x.device,
        )
        source = gathered[:, offset : offset + length].view(x.dtype)
        output.view(group.world_size, *x.shape).copy_(
            source.view(group.world_size, *x.shape)
        )
        outputs.append(output)
        offset += length
    return outputs[0], outputs[1], [outputs[2]]
