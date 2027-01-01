# SPDX-License-Identifier: Apache-2.0
"""BF16 HY4 indexer metadata, cache lifetime and bounded scoring workspace."""

from functools import lru_cache
from inspect import signature

import torch
from torch import nn

from vllm import envs
from vllm.forward_context import get_forward_context

from .compact915 import final_enabled
from vllm_fl.dispatch.capabilities import get_flaggems_vllm_operator
from vllm_fl.utils import use_flaggems_op

PAGE_SIZE = 64
HEAD_DIM = 128
TOPK = 2048
MAX_SCORE_BYTES = 128 * 1024**2
SELECTOR_BYTES_PER_ROW = (2 * TOPK + 4) * 4


def score_row_slices(rows, columns, window, configured_budget):
    """Split a score matrix without changing the selector's four-row grouping."""
    original = max(1, configured_budget // (4 * columns))
    live_columns = columns + (window if columns > window else 0)
    cap = min(configured_budget, MAX_SCORE_BYTES) // (4 * live_columns)
    for first in range(0, rows, original):
        stop = min(rows, first + original)
        if stop - first <= cap:
            yield slice(first, stop)
            continue
        step = cap - cap % 4
        if step < 4:
            raise ValueError("HY4 BF16 score budget cannot fit four selector rows")
        for offset in range(first, stop, step):
            yield slice(offset, min(stop, offset + step))


def resolve_bf16_indexer_ops():
    names = ("qsa_store_cache_rows", "bf16_paged_mqa_logits")
    providers = {
        name: get_flaggems_vllm_operator(name) if use_flaggems_op(name) else None
        for name in names
    }
    missing = [name for name, fn in providers.items() if not callable(fn)]
    if missing:
        raise ValueError(
            f"HY4 compact915 requires enabled FlagGems-vllm operators: {', '.join(missing)}"
        )
    if final_enabled():
        from .c550.scores import paged_scores

        providers["bf16_paged_mqa_logits"] = paged_scores
    return providers


@lru_cache(maxsize=1)
def check_bf16_paged_scores(scorer, device):
    """Reject a lowered provider that would silently select the wrong keys."""
    cpu = torch.device("cpu")
    generator = torch.Generator(device=cpu).manual_seed(42)
    q = torch.randn((3, 1, 32, HEAD_DIM), generator=generator, device=cpu).bfloat16()
    keys = torch.randn(
        (4, PAGE_SIZE, 1, HEAD_DIM), generator=generator, device=cpu
    ).bfloat16()
    # vLLM switches the default dtype to BF16 during model construction.
    # The indexer explicitly promotes the per-head multipliers to FP32.
    weights = torch.randn((3, 32), generator=generator, device=cpu, dtype=torch.float32)
    lengths = torch.tensor([[127], [59], [0]], dtype=torch.int32, device=cpu)
    table = torch.tensor([[3, 1], [2, 0], [1, 0]], dtype=torch.int32, device=cpu)
    columns = 127
    ordered = keys[table.long()].reshape(3, -1, HEAD_DIM)[:, :columns].float()
    dots = torch.bmm(ordered, q[:, 0].float().transpose(1, 2)).relu_()
    reference = (dots * weights[:, None, :]).sum(-1)
    reference.masked_fill_(torch.arange(columns, device=cpu) >= lengths, -torch.inf)

    # Some MetaX builds change the physical layout of 4D host-to-device
    # transfers. Allocate on the device to exercise the same stride as the KV cache.
    device_q = torch.empty(q.shape, dtype=q.dtype, device=device).copy_(q)
    device_keys = torch.empty(keys.shape, dtype=keys.dtype, device=device).copy_(keys)
    actual = scorer(
        device_q,
        device_keys,
        weights.to(device),
        lengths.to(device),
        table.to(device),
        None,
        columns,
        clean_logits=True,
    )
    try:
        torch.testing.assert_close(actual.cpu(), reference, atol=2e-3, rtol=2e-4)
    except AssertionError as exc:
        raise RuntimeError(
            "HY4 compact915 requires correct BF16 paged MQA scores on this device. "
            "The FlagGems-vllm provider failed the startup numerical check. "
            "Use the eager HY4 profile until the MetaX provider is fixed."
        ) from exc


def _replace_negative_infinity(logits, indices, starts=0):
    if logits.shape[1] == 0:
        return
    if indices.is_cuda and final_enabled() and indices.shape[1] == TOPK:
        from .c550.scores import mask_selected

        # Only for providers without the inline mask. Preserve the row-relative
        # output and avoid allocating several full-size indices and score copies.
        offsets = None if isinstance(starts, int) else starts
        if offsets is not None or starts == 0:
            mask_selected(logits, indices, offsets)
            return
    columns = indices.to(torch.int64) + starts
    valid = (indices >= 0) & (columns >= 0) & (columns < logits.shape[1])
    scores = logits.gather(1, columns.clamp(0, logits.shape[1] - 1))
    indices.masked_fill_(valid & (scores == -torch.inf), -1)


class Compact915Indexer(nn.Module):
    def __init__(
        self, cache_layer, output, max_length, max_gather, max_sequences, operations
    ):
        super().__init__()
        self.cache_layer = cache_layer
        self.output = output
        self.max_length = max_length
        self.max_gather = max_gather
        self.max_sequences = max_sequences
        self.prefill_topk = operations["top_k_per_row_prefill"]
        self.decode_topk = operations["top_k_per_row_decode"]
        self.store = operations["qsa_store_cache_rows"]
        self.paged_scores = operations["bf16_paged_mqa_logits"]
        if final_enabled() and output.is_cuda:
            from vllm.distributed import get_pp_group

            from .c550.fill import prewarm
            from .c550.prewarm import prewarm_linear, prewarm_routes

            prewarm(output.device, max_length, max_sequences)
            prewarm_linear(
                output.device, min(output.shape[0], 2048), get_pp_group().is_last_rank
            )
            prewarm_routes(
                output.device,
                min(output.shape[0], 2048),
                operations.get("concat_mla_q"),
            )
        self.budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024**2
        from vllm_fl.dispatch.backends.flaggems.impl.mla_ops import get_operator

        if final_enabled() and output.is_cuda and max_length >= 65536:
            # Keep the archived selection order and avoid specializing on
            # the number of rows as the scheduler changes the microbatch.
            import hy4_final_prefill
            import hy4_final_topk

            if hy4_final_topk.HAS_TLE or hy4_final_prefill.HAS_TLE:
                raise RuntimeError("HY4 Final requires non-TLE TopK selectors")
            decode_provider = hy4_final_topk.top_k_per_row_decode
            prefill_provider = hy4_final_prefill.top_k_per_row_prefill
            self.decode_topk = decode_provider
            self.prefill_topk = prefill_provider
        else:
            decode_provider = get_operator("top_k_per_row_decode")
            prefill_provider = get_operator("top_k_per_row_prefill")
        self.prefill_masks_negative_infinity = (
            "mask_negative_infinity" in signature(prefill_provider).parameters
        )
        self.decode_masks_negative_infinity = (
            "mask_negative_infinity" in signature(decode_provider).parameters
        )

    def _reserve_profile_workspace(self, device):
        rows = self.output.shape[0]
        decode_rows = min(rows, self.max_sequences)
        scores = min(
            self.budget,
            MAX_SCORE_BYTES,
            rows * (self.max_gather + self.max_length) * 4,
        )
        gather = self.max_length * HEAD_DIM * 2
        prefill = gather + scores + rows * SELECTOR_BYTES_PER_ROW
        decode = decode_rows * (self.max_length * 4 + SELECTOR_BYTES_PER_ROW)
        reserved = torch.empty(max(prefill, decode), device=device, dtype=torch.uint8)
        del reserved
        if device.type == "cuda" and final_enabled() and self.max_length > 2048:
            from .c550.workspace import reserve_prefill_workspace

            # Reserve before vLLM locks its workspace. One worker serves all layers.
            reserve_prefill_workspace(min(rows, 2048), self.max_length, device)

    @staticmethod
    def _gather_window(cache, chunk, first, count):
        if final_enabled() and cache.is_cuda:
            from .c550.scores import gather_keys

            prefix = chunk.cu_seq_lens - first if first else chunk.cu_seq_lens
            return gather_keys(cache, chunk.block_table, prefix, count)
        positions = torch.arange(first, first + count, device=cache.device)
        prefix = chunk.cu_seq_lens
        requests = torch.searchsorted(prefix[1:], positions, right=True)
        offsets = positions - prefix[requests]
        pages = chunk.block_table[requests, offsets // PAGE_SIZE].long()
        keys = cache[pages, offsets % PAGE_SIZE, 0]
        rounded = ((count + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        if rounded != count:
            padded = keys.new_zeros((rounded, HEAD_DIM))
            padded[:count].copy_(keys)
            keys = padded
        return keys.view(-1, PAGE_SIZE, 1, HEAD_DIM)

    def _score_window(self, q, weights, keys, starts, ends, count, first):
        if final_enabled() and q.is_cuda:
            from .c550.scores import prefill_logits

            return prefill_logits(q, keys, weights, starts - first, ends - first)
        lengths = (ends - first).clamp(0, count).to(torch.int32).reshape(-1, 1)
        table = torch.arange(keys.shape[0], device=q.device, dtype=torch.int32)
        table = table.expand(q.shape[0], -1)
        return self.paged_scores(
            q.unsqueeze(1),
            keys,
            weights,
            lengths,
            table,
            None,
            count,
            clean_logits=True,
        )

    def _prefill(self, cache, metadata, q, weights):
        for chunk in metadata.chunks:
            start, stop, columns = (
                chunk.token_start,
                chunk.token_end,
                chunk.total_seq_lens,
            )
            if stop <= start or columns == 0:
                continue
            if columns > self.max_gather:
                raise ValueError(
                    "HY4 indexer packed prefill exceeds the metadata bound"
                )
            window = self.max_length
            whole = (
                self._gather_window(cache, chunk, 0, columns)
                if columns <= window
                else None
            )
            for region in score_row_slices(stop - start, columns, window, self.budget):
                rows = slice(start + region.start, start + region.stop)
                low = chunk.cu_seqlen_ks[region]
                high = chunk.cu_seqlen_ke[region]
                query, weight = q[rows], weights[rows]
                if whole is not None:
                    logits = self._score_window(
                        query, weight, whole, low, high, columns, 0
                    )
                else:
                    logits = torch.empty(
                        (query.shape[0], columns), dtype=torch.float32, device=q.device
                    )
                    for first in range(0, columns, window):
                        count = min(window, columns - first)
                        keys = self._gather_window(cache, chunk, first, count)
                        scores = self._score_window(
                            query, weight, keys, low, high, count, first
                        )
                        logits[:, first : first + count].copy_(scores)
                        del scores, keys
                indices = self.output[rows, :TOPK]
                args = (
                    logits,
                    low,
                    high,
                    indices,
                    logits.shape[0],
                    *logits.stride(),
                    TOPK,
                )
                if self.prefill_masks_negative_infinity:
                    self.prefill_topk(*args, mask_negative_infinity=True)
                else:
                    self.prefill_topk(*args)
                    _replace_negative_infinity(logits, indices, low.unsqueeze(1))
                # args[0] owns logits until explicitly released. Avoid keeping
                # a second score tile live across regions or metadata chunks.
                del args, logits
            del whole

    def _decode(self, cache, metadata, rows, q, weights):
        if (
            metadata.decode_lens.numel() != rows
            or metadata.seq_lens.numel() != rows
            or metadata.block_table.shape[0] != rows
        ):
            raise ValueError("HY4 compact915 requires one indexer row per decode slot")
        lengths = metadata.seq_lens.reshape(rows).to(torch.int32)
        if metadata.requires_padding:
            lengths = lengths.masked_fill(metadata.decode_lens == 0, 0)
        logits = self.paged_scores(
            q[:rows].unsqueeze(1),
            cache,
            weights[:rows],
            lengths.unsqueeze(1),
            metadata.block_table[:rows],
            metadata.schedule_metadata,
            self.max_length,
            clean_logits=True,
        )
        indices = self.output[:rows, :TOPK]
        args = (logits, 1, lengths, indices, rows, *logits.stride(), TOPK)
        if self.decode_masks_negative_infinity:
            self.decode_topk(*args, mask_negative_infinity=True)
        else:
            self.decode_topk(*args)
            _replace_negative_infinity(logits, indices)

    def forward(self, hidden_states, q, k, weights):
        metadata = get_forward_context().attn_metadata
        if not isinstance(metadata, dict):
            self._reserve_profile_workspace(q.device)
            return self.output
        metadata = metadata[self.cache_layer.prefix]
        cache = self.cache_layer.kv_cache
        if cache.ndim == 3:
            cache = cache.unsqueeze(2)
        if (
            cache.dtype != torch.bfloat16
            or cache.shape[1:] != (PAGE_SIZE, 1, HEAD_DIM)
            or not cache.is_contiguous()
        ):
            raise ValueError("HY4 compact915 requires contiguous BF16 indexer pages")
        slots = metadata.slot_mapping
        if (
            final_enabled()
            and cache.is_cuda
            and slots.dtype == torch.int64
            and slots.is_contiguous()
        ):
            from .c550.scores import write_keys

            write_keys(k[: slots.numel()], cache, slots)
        else:
            self.store(cache, slots, k[: slots.numel()])
        self.output[: hidden_states.shape[0]].fill_(-1)
        if metadata.num_decodes:
            self._decode(cache, metadata.decode, metadata.num_decode_tokens, q, weights)
        if metadata.num_prefills:
            self._prefill(cache, metadata.prefill, q, weights)
        return self.output
