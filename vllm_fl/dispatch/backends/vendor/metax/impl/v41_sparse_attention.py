# SPDX-License-Identifier: Apache-2.0
"""Stage only active V4.1 pages for the native C550 BF16 sparse prefill API."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["SWA_CAPACITY", "EXTRA_CAPACITY", "REQUEST_BASE"])
def _flat_indices(
    swa_indices,
    extra_indices,
    logical_indices,
    requests,
    positions,
    output,
    num_requests,
    SWA_WIDTH: tl.constexpr,
    EXTRA_WIDTH: tl.constexpr,
    SWA_CAPACITY,
    EXTRA_CAPACITY,
    swa_stride: tl.constexpr,
    extra_stride: tl.constexpr,
    logical_stride: tl.constexpr,
    BLOCK: tl.constexpr,
    REQUEST_BASE=0,
    SCAN_LENGTHS=None,
    BOUNDS=None,
    WITH_LENGTHS: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK)
    req = tl.load(requests + row) - REQUEST_BASE
    pos = tl.load(positions + row)
    valid_request = (req >= 0) & (req < num_requests)
    phys = tl.load(swa_indices + row * swa_stride + j, j < SWA_WIDTH, -1)
    loc = tl.maximum(0, pos - SWA_WIDTH + 1) + j
    idx = tl.where(
        valid_request & (phys >= 0) & (loc >= 0) & (loc < SWA_CAPACITY),
        req * SWA_CAPACITY + loc,
        -1,
    )
    if EXTRA_WIDTH:
        extra_col = j - SWA_WIDTH
        extra_physical = tl.load(
            extra_indices + row * extra_stride + extra_col,
            (extra_col >= 0) & (extra_col < EXTRA_WIDTH),
            -1,
        )
        entry = tl.load(
            logical_indices + row * logical_stride + extra_col,
            (extra_col >= 0) & (extra_col < EXTRA_WIDTH),
            -1,
        )
        extra = tl.where(
            valid_request
            & (extra_physical >= 0)
            & (entry >= 0)
            & (entry < EXTRA_CAPACITY),
            num_requests * SWA_CAPACITY + req * EXTRA_CAPACITY + entry,
            -1,
        )
        idx = tl.where(j < SWA_WIDTH, idx, extra)
    tl.store(
        output + row * (SWA_WIDTH + EXTRA_WIDTH) + j, idx, j < (SWA_WIDTH + EXTRA_WIDTH)
    )
    if WITH_LENGTHS:
        length = tl.load(SCAN_LENGTHS + row)
        if EXTRA_WIDTH:
            length += SWA_WIDTH
        tl.store(BOUNDS + row, length)


def is_available(hardware_available):
    if not hardware_available():
        return False
    try:
        from flash_mla import flash_mla_sparse_fwd
    except (ImportError, OSError):
        return False
    return callable(flash_mla_sparse_fwd)


def _native_prefill(
    q,
    cache,
    indices,
    attn_sink,
    extra_cache,
    extra_indices,
    topk_length,
    extra_topk_length,
    swa,
    main,
    logical,
    start,
    stop,
    request,
):
    from flash_mla import flash_mla_sparse_fwd

    pages = triton.cdiv(swa.max_seq_len_bound, 64)
    swa_capacity = pages * 64
    extra_capacity = pages * extra_cache.shape[1] if extra_cache is not None else 0
    packed = torch.empty(
        (swa_capacity + extra_capacity, 1, 512),
        device=q.device,
        dtype=torch.bfloat16,
    )
    lengths = swa.request_lens[request : request + 1]

    from vllm_fl.dispatch import resolve_op

    stage_pages = resolve_op("expand_v41_pages")

    def expand(source, table, offset):
        stage_pages(
            source, table[request : request + 1], lengths, packed, pages, offset
        )

    expand(cache, swa.block_table, 0)
    if extra_cache is not None:
        expand(extra_cache, main.block_table, swa_capacity)
    extra_width = extra_indices.shape[-1] if extra_indices is not None else 0
    rows = stop - start
    ids = torch.empty((rows, 1, 128 + extra_width), dtype=torch.int32, device=q.device)
    si = indices[start:stop]
    ei = extra_indices[start:stop] if extra_width else si
    li = logical[start:stop] if logical is not None else si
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
        swa_capacity,
        extra_capacity,
        si.stride(0),
        ei.stride(0),
        li.stride(0),
        triton.next_power_of_2(128 + extra_width),
        REQUEST_BASE=request,
        num_warps=4,
    )
    q64 = q.new_zeros((rows, 64, 512))
    heads = q.shape[2]
    q64[:, :heads].copy_(q[start:stop, 0])
    sink64 = torch.full((64,), -float("inf"), device=q.device, dtype=torch.float32)
    sink64[:heads].copy_(attn_sink)
    bound = (
        128 + extra_topk_length[start:stop]
        if extra_topk_length is not None
        else (None if extra_width else topk_length[start:stop])
    )
    return flash_mla_sparse_fwd(
        q64,
        packed,
        ids,
        512**-0.5,
        512,
        attn_sink=sink64,
        topk_length=bound,
    )[0][:, None, :heads]


def sparse_attention(
    q,
    cache,
    indices,
    attn_sink,
    *,
    extra_cache=None,
    extra_indices=None,
    topk_length=None,
    extra_topk_length=None,
    prefill_pages=None,
):
    from vllm_fl.dispatch.backends.flaggems.impl.deepseek_v41 import _sparse_attention
    from vllm_fl.models.deepseek_v41.metax_tuning import native_mla_packing_rows

    def fallback(start, stop):
        # Short prefixes of a mixed batch are ordinary decode rows. Their
        # physical lists already carry -1 in invalid slots; retaining eager
        # scan hints would bypass the existing split-KV decode implementation.
        small = stop - start <= 48
        return _sparse_attention(
            q[start:stop],
            cache,
            indices[start:stop],
            attn_sink,
            extra_cache=extra_cache,
            extra_indices=None if extra_indices is None else extra_indices[start:stop],
            topk_length=None
            if small or topk_length is None
            else topk_length[start:stop],
            extra_topk_length=(
                None
                if small or extra_topk_length is None
                else extra_topk_length[start:stop]
            ),
            packing_block_rows=native_mla_packing_rows(
                stop - start, q.shape[2], extra_indices is not None
            ),
        )

    if prefill_pages is not None:
        swa, main, logical = prefill_pages[:3]
        workspace = prefill_pages[3] if len(prefill_pages) >= 4 else None
        spans = getattr(swa, "prefill_spans", None)
        if (
            spans
            and q.shape[1] == 1
            and q.shape[2] in (4, 8, 32)
            and q.shape[3] == 512
            and indices.shape[-1] == 128
            and swa.request_lens is not None
            and topk_length is not None
            and 1024 <= swa.max_seq_len_bound <= (66624 if q.shape[2] < 32 else 32768)
            and torch.cuda.get_device_name(q.device).replace(" ", "_") == "MetaX_C550"
        ):
            if workspace is not None:
                from .v41_prefill_query_parallel import query_parallel_attention

                parallel = query_parallel_attention(
                    q,
                    cache,
                    indices,
                    attn_sink,
                    extra_cache=extra_cache,
                    extra_indices=extra_indices,
                    topk_length=topk_length,
                    extra_topk_length=extra_topk_length,
                    swa=swa,
                    main=main,
                    logical=logical,
                    spans=spans,
                    workspace=workspace,
                    fallback=fallback,
                    checkpoint_sink=prefill_pages[4]
                    if len(prefill_pages) > 4
                    else None,
                )
                if parallel is not None:
                    return parallel
            # Stage each large prefill request independently. Other requests'
            # long histories must not inflate this call's BF16 conversion.
            output = torch.empty_like(q)
            previous = 0
            for request, start, stop in spans:
                if start > previous:
                    output[previous:start].copy_(fallback(previous, start))
                limit_per_query = 64 if q.shape[2] < 32 else 32
                if swa.max_seq_len_bound <= limit_per_query * (stop - start):
                    value = _native_prefill(
                        q,
                        cache,
                        indices,
                        attn_sink,
                        extra_cache,
                        extra_indices,
                        topk_length,
                        extra_topk_length,
                        swa,
                        main,
                        logical,
                        start,
                        stop,
                        request,
                    )
                else:
                    value = fallback(start, stop)
                output[start:stop].copy_(value)
                previous = stop
            if previous < q.shape[0]:
                output[previous:].copy_(fallback(previous, q.shape[0]))
            return output
    return fallback(0, q.shape[0])
