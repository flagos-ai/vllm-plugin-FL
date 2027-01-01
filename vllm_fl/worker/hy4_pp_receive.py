# SPDX-License-Identifier: Apache-2.0
"""Receive the vLLM 0.24 HY4 PP2 payload without two extra full activations."""

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import TensorMetadata

from vllm_fl.distributed.hy4_collectives import gather_hy4_streams

STREAM_WIDTH = 4 * 6144
TOPK = 2048


def _validate_payload(metadata, capacity):
    # The sender advertises the full tensor even when sending a TP shard.
    # Validate the complete header before posting either receive. Once read,
    # this header cannot be consumed again by the generic vLLM receiver.
    if (
        len(metadata) != 2
        or {key for key, _ in metadata} != {"streams", "hy4_topk"}
        or any(
            not isinstance(value, TensorMetadata) or value.device != "cuda"
            for _, value in metadata
        )
    ):
        raise ValueError("Unexpected HY4 PP tensor metadata")
    descriptors = dict(metadata)
    streams, topk = descriptors["streams"], descriptors["hy4_topk"]
    if (
        streams.dtype != torch.bfloat16
        or len(streams.size) != 2
        or streams.size[1] != STREAM_WIDTH
        or not 0 < streams.size[0] <= capacity
        or topk.dtype != torch.int32
        or tuple(topk.size) != (streams.size[0], TOPK)
    ):
        raise ValueError("Invalid HY4 PP streams or rank-local top-k layout")
    return streams.size[0]


def receive_final(runner, pp, tp, all_gather_tensors):
    """Keep PP0's send_tensor_dict protocol and gather directly into PP1."""
    staging = runner.intermediate_tensors
    if (
        staging is None
        or pp.use_cpu_custom_send_recv
        or pp.world_size != 2
        or pp.rank_in_group != 1
        or tp.world_size != 8
        or all_gather_tensors.get("hy4_topk") is not False
        or not all_gather_tensors.get("streams", True)
    ):
        return pp.recv_tensor_dict(
            all_gather_group=tp, all_gather_tensors=all_gather_tensors
        )

    streams = staging["streams"]
    if (
        not streams.is_cuda
        or streams.device != runner.device
        or streams.dtype != torch.bfloat16
        or streams.ndim != 2
        or streams.shape[1] != STREAM_WIDTH
        or not streams.is_contiguous()
        or pp.ranks[1] != tp.ranks[tp.rank_in_group]
    ):
        raise ValueError("Invalid HY4 PP1 graph buffer or local TP group")

    with torch.cuda.device(streams.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("HY4 PP receive must run outside graph capture")
        stream = torch.cuda.current_stream(streams.device)
        # Worker RPCs are serialized. A previous graph replay may still be
        # reading the input on the device when the next RPC switches streams.
        previous = getattr(runner, "_hy4_pp_stream", None)
        if previous is not None and previous != stream:
            stream.wait_stream(previous)
        runner._hy4_pp_stream = stream

        metadata = pp.recv_object(src=0)
        rows = _validate_payload(metadata, streams.shape[0])
        target = streams[:rows]
        # Do not receive into a slice of target: FlagCX peer reads must not
        # overlap writes by the all-gather. Top-k is never replicated across TP.
        shard = streams.new_empty((target.numel() // tp.world_size,))
        topk = streams.new_empty((rows, TOPK), dtype=torch.int32)
        incoming = {"streams": shard, "hy4_topk": topk}
        handles = [
            dist.irecv(incoming[key], src=pp.ranks[0], group=pp.device_group)
            for key, _ in metadata
        ]
        for handle in handles:
            handle.wait()
        gather_hy4_streams(tp, target, shard)
        return {"streams": target, "hy4_topk": topk}
