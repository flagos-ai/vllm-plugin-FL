"""Sage prefill with the selected backend's KV cache and decode."""

from dataclasses import dataclass, replace

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills

from ..config import full_graph_requested
from .provider import SageAttention
from vllm_fl.dispatch.backends.flaggems.impl.attention import (
    AttentionFLBackend,
    AttentionFLImpl,
    AttentionFLMetadata,
    AttentionFLMetadataBuilder,
)

logger = init_logger("vllm." + __name__)


def select_sage(backend_path, selector):
    if (
        selector.use_mla
        or selector.use_sparse
        or selector.attn_type != AttentionType.DECODER
    ):
        return backend_path
    if backend_path == AttentionBackendEnum.TRITON_ATTN.get_path():
        return f"{__name__}.SageAttentionBackend"
    if backend_path == f"{AttentionFLBackend.__module__}.{AttentionFLBackend.__name__}":
        return f"{__name__}.SageFLAttentionBackend"
    logger.warning_once(
        "SageAttention prefill unavailable for %s, keeping original backend",
        backend_path,
    )
    return backend_path


class SageAttentionBackend(TritonAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return SageAttentionMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return SageAttentionImpl


class SageFLAttentionBackend(AttentionFLBackend):
    @staticmethod
    def get_builder_cls():
        return SageFLMetadataBuilder

    @staticmethod
    def get_impl_cls():
        return SageFLAttentionImpl


@dataclass
class _Prefill:
    starts: torch.Tensor
    lengths: torch.Tensor
    table: torch.Tensor
    decode: TritonAttentionMetadata | AttentionFLMetadata | None = None


class _SageBuilder:
    reorder_batch_threshold = 1

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        if full_graph_requested(vllm_config):
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    def _short(self, common):
        """Map a shared short graph bucket to one causal KV row per token."""
        tokens = common.num_actual_tokens
        starts = common.query_start_loc
        table = common.block_table_tensor
        if not hasattr(self, "_short_table"):
            capacity = self.vllm_config.scheduler_config.max_num_seqs
            self._short_table = table.new_empty((capacity, table.size(1)))
            self._short_lengths = common.seq_lens.new_empty(capacity)
            self._short_starts = starts.new_empty(capacity + 1)
            self._positions = torch.arange(
                capacity + 1, device=starts.device, dtype=starts.dtype
            )
        rows = self._short_table[:tokens]
        lengths = self._short_lengths[:tokens]
        offsets = self._short_starts[: tokens + 1]
        if common.max_query_len == 1 and common.num_reqs == tokens:
            rows.copy_(table)
            lengths.copy_(common.seq_lens)
            offsets.copy_(starts)
        else:
            positions = self._positions[:tokens]
            ends = starts[1:]
            owners = torch.searchsorted(ends, positions, right=True).clamp_max_(
                common.num_reqs - 1
            )
            torch.index_select(table, 0, owners, out=rows)
            torch.minimum(self._positions[: tokens + 1], ends[-1:], out=offsets)
            prefix = (common.seq_lens - ends).index_select(0, owners)
            torch.mul(prefix + positions + 1, positions < ends[-1:], out=lengths)
        return replace(
            common,
            query_start_loc=offsets,
            seq_lens=lengths,
            block_table_tensor=rows,
            max_query_len=1,
            num_reqs=tokens,
        )

    def _packed(self, meta, count):
        """Use stable graph addresses for a varying number of leading decode rows."""
        rows = meta.seq_lens.numel()
        if not hasattr(self, "_packed_starts"):
            capacity = self.vllm_config.scheduler_config.max_num_seqs
            self._packed_starts = meta.query_start_loc.new_empty(capacity + 1)
            self._packed_lengths = meta.seq_lens.new_empty(capacity)
            self._decode_starts = torch.arange(
                capacity + 1,
                device=meta.query_start_loc.device,
                dtype=meta.query_start_loc.dtype,
            )
            self._decode_lengths = meta.seq_lens.new_empty(capacity)
            self._decode_table = meta.block_table.new_empty(
                (capacity, meta.block_table.size(1))
            )
        starts = self._packed_starts[: rows + 1]
        lengths = self._packed_lengths[:rows]
        torch.clamp_min(meta.query_start_loc, count, out=starts)
        lengths.copy_(meta.seq_lens)
        lengths[:count].zero_()
        decode_lengths = self._decode_lengths[:rows]
        table = self._decode_table[:rows]
        decode_lengths[:count].copy_(meta.seq_lens[:count])
        table[:count].copy_(meta.block_table[:count])
        decode_lengths[count:].fill_(1)
        table[count:].zero_()
        decode = replace(
            meta,
            num_actual_tokens=rows,
            max_query_len=1,
            query_start_loc=self._decode_starts[: rows + 1],
            seq_lens=decode_lengths,
            block_table=table,
        )
        return _Prefill(starts, lengths, meta.block_table, decode)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        common = common_attn_metadata
        config = self.vllm_config
        tokens = common.num_actual_tokens
        packed = False
        if (
            full_graph_requested(config)
            and tokens <= config.compilation_config.max_cudagraph_capture_size
        ):
            if tokens <= config.scheduler_config.max_num_seqs:
                common = self._short(common)
            else:
                packed = True
                common = replace(
                    common,
                    max_query_len=min(tokens, config.model_config.max_model_len),
                    max_seq_len=config.model_config.max_model_len,
                )
        meta = super().build(common_prefix_len, common, fast_build)
        if common.max_query_len <= 1:
            return meta
        if common_prefix_len or config.speculative_config is not None:
            logger.warning_once(
                "SageAttention prefill fallback to %s: %s",
                self.original,
                "cascade" if common_prefix_len else "speculative decoding",
            )
            return meta
        flags = common.is_prefilling
        if not packed and (
            flags is None
            or flags.device.type != "cpu"
            or flags.numel() != common.num_reqs
        ):
            logger.warning_once(
                "SageAttention prefill fallback to %s: missing CPU prefill flags",
                self.original,
            )
            return meta
        count, _, _, _ = split_decodes_and_prefills(common)
        if packed:
            meta.sage_prefill = self._packed(meta, count)
        elif count < common.num_reqs:
            if not bool(flags[count:].all()):
                logger.warning_once(
                    "SageAttention prefill fallback to %s: unverified prefill suffix",
                    self.original,
                )
                return meta
            decode = None
            if count:
                decode = replace(
                    meta,
                    num_actual_tokens=count,
                    max_query_len=1,
                    query_start_loc=meta.query_start_loc[: count + 1],
                    seq_lens=meta.seq_lens[:count],
                    block_table=meta.block_table[:count],
                    slot_mapping=meta.slot_mapping[:count],
                )
            meta.sage_prefill = _Prefill(
                meta.query_start_loc[count:],
                meta.seq_lens[count:],
                meta.block_table[count:],
                decode,
            )
        return meta

    def use_cascade_attention(self, *args, **kwargs):
        return False


class SageAttentionMetadataBuilder(_SageBuilder, TritonAttentionMetadataBuilder):
    original = "triton"


class SageFLMetadataBuilder(_SageBuilder, AttentionFLMetadataBuilder):
    original = "flaggems"


class _SageImpl:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prefill = SageAttention(
            self.scale, num_kv_heads=self.num_kv_heads, head_size=self.head_size
        )
        logger.info_once(
            "Using SageAttention: version=%s, prefill=sage, decode=%s (inherited), mixed=split, kv_cache=%s (inherited)",
            self.prefill.version,
            self.original,
            self.original,
            scope="local",
        )

    def _unsupported(self, meta, output, output_scale, output_block_scale):
        if self.attn_type != AttentionType.DECODER or meta.causal is not True:
            return "requires causal decoder attention"
        if (
            self.total_cp_world_size != 1
            or envs.VLLM_BATCH_INVARIANT
            or getattr(self, "batch_invariant_enabled", False)
        ):
            return "context parallel or batch invariant attention"
        if (
            self.alibi_slopes is not None
            or self.sliding_window != (-1, -1)
            or self.logits_soft_cap
        ):
            return "ALiBi, sliding window or soft cap"
        if (
            getattr(self, "sinks", None) is not None
            or getattr(self, "chunk_lookback", -1) != -1
            or getattr(meta, "mm_prefix_range", None) is not None
        ):
            return "special attention mask"
        if output is None or output_scale is not None or output_block_scale is not None:
            return "unsupported output format"
        return None

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=None,
        output_scale=None,
        output_block_scale=None,
    ):
        meta = attn_metadata
        plan = getattr(meta, "sage_prefill", None)
        if plan is not None:
            reason = self._unsupported(meta, output, output_scale, output_block_scale)
            if reason is None:
                tokens = meta.num_actual_tokens
                args = (
                    query[:tokens],
                    *kv_cache.unbind(self.kv_axis),
                    output[:tokens],
                    plan.table,
                    plan.starts,
                    plan.lengths,
                    meta.max_query_len,
                    meta.max_seq_len,
                )
                if self.prefill.supported(*args):
                    if plan.decode is not None:
                        count = plan.decode.num_actual_tokens
                        super().forward(
                            layer,
                            query[:count],
                            key[:count] if key is not None else None,
                            value[:count] if value is not None else None,
                            kv_cache,
                            plan.decode,
                            output[:count],
                        )
                    self.prefill(*args)
                    logger.info_once(
                        "SageAttention v1 prefill %s",
                        "captured"
                        if torch.cuda.is_current_stream_capturing()
                        else "executed",
                        scope="local",
                    )
                    return output
                reason = f"unsupported shapes or KV layout (head_dim={self.head_size}, dtype={kv_cache.dtype})"
            logger.warning_once(
                "SageAttention v1 prefill fallback to %s: %s",
                self.original,
                reason,
                scope="local",
            )
        return super().forward(
            layer,
            query,
            key,
            value,
            kv_cache,
            meta,
            output,
            output_scale,
            output_block_scale,
        )


class SageAttentionImpl(_SageImpl, TritonAttentionImpl):
    original = "triton"
    kv_axis = 1


class SageFLAttentionImpl(_SageImpl, AttentionFLImpl):
    original = "flaggems"
    kv_axis = 0
