# SPDX-License-Identifier: Apache-2.0
"""Eager TP8 query/head redistribution over already replicated MLA caches."""

import torch
import triton

from vllm.distributed import get_tp_group
from vllm.distributed.device_communicators.pynccl_wrapper import (
    buffer_type,
    cudaStream_t,
    ncclDataTypeEnum,
)

from .v41_sparse_attention import _flat_indices
from vllm_fl.dispatch import resolve_op


def _exchange(communicator, source, destination):
    communicator.nccl.ncclAllToAll(
        buffer_type(source.data_ptr()),
        buffer_type(destination.data_ptr()),
        source.numel() // communicator.world_size,
        ncclDataTypeEnum.from_torch(source.dtype),
        communicator.comm,
        cudaStream_t(torch.cuda.current_stream(source.device).cuda_stream),
    )


def _quiesce(tp, wait_for_device=True):
    # MACA can synchronize during a fresh device-image load. Keep peers out
    # of a waiting collective until local preparation/computation is complete.
    if wait_for_device:
        torch.cuda.synchronize()
    tp.barrier()


def _stage_request(
    cache,
    indices,
    extra_cache,
    extra_indices,
    topk_length,
    extra_topk_length,
    swa,
    main,
    logical,
    request,
    start,
    stop,
    workspace,
    stage_pages,
):
    bound = swa.max_seq_len_bound
    if getattr(swa, "request_bounds", None):
        local_bound = swa.request_bounds[request]
        if 0 < local_bound <= bound:
            bound = local_bound
    pages = triton.cdiv(bound, 64)
    capacity = pages * 64
    extra_capacity = pages * extra_cache.shape[1] if extra_cache is not None else 0
    rows = stop - start
    extra_width = extra_indices.shape[-1] if extra_indices is not None else 0
    packed = workspace.tensor(
        "packed_kv",
        (capacity + extra_capacity, 1, 512),
        torch.bfloat16,
    )
    lengths = swa.request_lens[request : request + 1]
    for source, table, offset in [(cache, swa.block_table, 0)] + (
        [(extra_cache, main.block_table, capacity)] if extra_cache is not None else []
    ):
        stage_pages(
            source, table[request : request + 1], lengths, packed, pages, offset
        )
    ids = workspace.tensor("local_indices", (rows, 1, 128 + extra_width), torch.int32)
    bounds = workspace.tensor("local_bounds", (rows,), torch.int32)
    si = indices[start:stop]
    ei = extra_indices[start:stop] if extra_width else si
    li = logical[start:stop] if logical is not None else si
    scan = extra_topk_length[start:stop] if extra_width else topk_length[start:stop]
    _flat_indices[(rows,)](
        si,
        ei,
        li,
        swa.token_to_req[start:stop],
        swa.group_positions[start:stop],
        ids,
        1,
        128,
        extra_width,
        capacity,
        extra_capacity,
        si.stride(0),
        ei.stride(0),
        li.stride(0),
        triton.next_power_of_2(128 + extra_width),
        REQUEST_BASE=request,
        SCAN_LENGTHS=scan,
        BOUNDS=bounds,
        WITH_LENGTHS=True,
        num_warps=4,
    )
    return packed, ids, bounds


def query_parallel_attention(
    q,
    cache,
    indices,
    sink,
    *,
    extra_cache,
    extra_indices,
    topk_length,
    extra_topk_length,
    swa,
    main,
    logical,
    spans,
    workspace,
    fallback,
    checkpoint_sink=None,
):
    from flash_mla import flash_mla_sparse_fwd

    if (
        q.shape[2:] != (8, 512)
        or q.dtype != torch.bfloat16
        or torch.cuda.is_current_stream_capturing()
        or torch.compiler.is_compiling()
        or topk_length is None
        or not topk_length.is_contiguous()
        or (
            extra_indices is not None
            and (extra_topk_length is None or not extra_topk_length.is_contiguous())
        )
    ):
        return None
    selected = [
        (request, start, stop)
        for request, start, stop in spans
        if stop - start >= 256 and swa.max_seq_len_bound <= 64 * (stop - start)
    ]
    total = sum(stop - start for _, start, stop in selected)
    if total < 2048 or total > workspace.max_tokens:
        return None
    tp = get_tp_group()
    communicator = getattr(tp.device_communicator, "pynccl_comm", None)
    if (
        tp.world_size != 8
        or communicator is None
        or communicator.disabled
        or not communicator.nccl.has_symbol("ncclAllToAll")
    ):
        return None
    stage_pages = resolve_op("expand_v41_pages")
    rank_row_transpose = resolve_op("rank_row_transpose")
    zero_rank_row_tail = resolve_op("zero_rank_row_tail")
    workspace.bind(q.device)
    per = triton.cdiv(total, 8)
    padded = per * 8
    shape = (padded, 8, 512)
    first = selected[0][1]
    last = selected[-1][2]
    contiguous_span = last - first == total
    direct_input = (
        contiguous_span and total == padded and q[first:last, 0].is_contiguous()
    )
    send = (
        q[first:last, 0]
        if direct_input
        else workspace.tensor("query_send", shape, q.dtype)
    )
    received = workspace.tensor("query_receive", shape, q.dtype)
    whole = workspace.tensor("query_whole", (per, 64, 512), q.dtype)
    inverse = workspace.tensor("output_send", (8, per, 8, 512), q.dtype)
    direct_output = contiguous_span and last == q.shape[0]
    if direct_output:
        storage = q.new_empty((q.shape[0] + padded - total, *q.shape[1:]))
        output = storage[: q.shape[0]]
        restored = storage[first : first + padded, 0]
    else:
        output = torch.empty_like(q)
        restored = workspace.tensor("output_receive", shape, q.dtype)
    full_sink = checkpoint_sink
    if full_sink is None:
        full_sink = workspace.tensor("full_sink", (64,), torch.float32)
    flags = workspace.tensor("indices_checked", (per, 1), torch.bool)
    flags.zero_()
    if not workspace.layout_ready:
        received.zero_()
        rank_row_transpose(received.view(8, per, 8, 512), whole.view(per, 8, 8, 512))
        rank_row_transpose(whole.view(per, 8, 8, 512), inverse, reverse=True)
        workspace.layout_ready = True

    mapping = []
    previous = cursor = 0
    for request, start, stop in selected:
        if start > previous:
            output[previous:start].copy_(fallback(previous, start))
        rows = stop - start
        if not direct_input:
            send[cursor : cursor + rows].copy_(q[start:stop, 0])
        mapping.append((request, start, stop, cursor, cursor + rows))
        cursor += rows
        previous = stop
    if previous < q.shape[0]:
        output[previous:].copy_(fallback(previous, q.shape[0]))
    if total < padded:
        send[total:].zero_()

    # Only a single contiguous, large request can take the warm path.
    # Every TP member derives the same key from host metadata. The first
    # occurrence retains both fences for device-image loading. On repeats,
    # workspace.bind and _exchange use the same ordered current stream.
    slot = None
    if (
        q.shape[0] == 8192
        and len(mapping) == 1
        and total >= 7168
        and checkpoint_sink is not None
    ):
        slot = (
            total,
            first,
            last,
            swa.max_seq_len_bound,
            extra_cache.shape[1] if extra_cache is not None else 0,
            extra_indices.shape[-1] if extra_indices is not None else 0,
        )
    warm = slot is not None and slot in workspace.warmed_exchange
    if not warm:
        _quiesce(tp)
    if checkpoint_sink is None:
        communicator.all_gather(full_sink, sink)
    _exchange(communicator, send, received)
    rank_row_transpose(received.view(8, per, 8, 512), whole.view(per, 8, 8, 512))

    local_begin = tp.rank_in_group * per
    local_end = min(total, local_begin + per)
    for request, original, _, begin, end in mapping:
        lo, hi = max(begin, local_begin), min(end, local_end)
        if hi <= lo:
            continue
        start, stop = original + lo - begin, original + hi - begin
        packed, local_ids, bounds = _stage_request(
            cache,
            indices,
            extra_cache,
            extra_indices,
            topk_length,
            extra_topk_length,
            swa,
            main,
            logical,
            request,
            start,
            stop,
            workspace,
            stage_pages,
        )
        a, b = lo - local_begin, hi - local_begin
        result = flash_mla_sparse_fwd(
            whole[a:b],
            packed,
            local_ids,
            512**-0.5,
            512,
            attn_sink=full_sink,
            topk_length=bounds,
            indices_all_valid_per_q=flags[: b - a],
        )[0]
        rank_row_transpose(
            result.contiguous().view(b - a, 8, 8, 512),
            inverse[:, a:b],
            reverse=True,
        )
    if local_end < local_begin + per:
        zero_rank_row_tail(inverse, max(0, local_end - local_begin))

    # All core calls have been submitted before the CPU rendezvous. Their
    # output copies, inverse transpose and MCCL exchange share this stream;
    # stream order supplies the data dependency without a device-wide wait.
    # Keep the rendezvous so a peer cannot queue exchange during core loading.
    if not warm:
        _quiesce(tp, wait_for_device=False)
    _exchange(communicator, inverse, restored)
    if slot is not None and not warm and len(workspace.warmed_exchange) < 4096:
        workspace.warmed_exchange.add(slot)
    if not direct_output:
        for _, start, stop, begin, end in mapping:
            output[start:stop, 0].copy_(restored[begin:end])
    return output
