"""GDN metadata for packed and uniform decode FULL graphs."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import torch

from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.gdn_attn import (
    GDNAttentionBackend,
    GDNAttentionMetadata,
    GDNAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.utils import (
    PAD_SLOT_ID,
    compute_causal_conv1d_metadata,
    mamba_get_block_table_tensor,
)

from .config import full_graph_requested, provider_name


class GDNAttentionBackendFL(GDNAttentionBackend):
    @staticmethod
    def get_builder_cls():
        return GDNAttentionMetadataBuilderFL


@dataclass
class GDNGraphMetadata(GDNAttentionMetadata):
    prepare_uniform_decode: Callable[[], GDNAttentionMetadata] | None = None
    use_uniform_decode: bool = False


class GDNAttentionMetadataBuilderFL(GDNAttentionMetadataBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._uniform_buckets: set[int] = set()

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        if provider_name(vllm_config) and full_graph_requested(vllm_config):
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

    def build_for_cudagraph_capture(self, common_attn_metadata):
        common = common_attn_metadata
        if not self._shared_full_bucket(common):
            return super().build_for_cudagraph_capture(common)
        packed = gdn_metadata(self, common)
        tokens = common.num_actual_tokens
        if common.num_reqs == tokens <= self.decode_cudagraph_max_bs:
            packed.prepare_uniform_decode = partial(self._prepare_decode, common)
        return packed

    def _prepare_decode(self, common):
        metadata = super().build(0, replace(common, max_query_len=1))
        self._uniform_buckets.add(common.num_actual_tokens)
        return metadata

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        common = common_attn_metadata
        if not self._shared_full_bucket(common):
            return super().build(common_prefix_len, common, *args, **kwargs)
        flags = common.is_prefilling
        if (
            common.num_actual_tokens in self._uniform_buckets
            and common.num_reqs == common.num_actual_tokens
            and common.max_query_len == 1
            and flags is not None
            and flags.device.type == "cpu"
            and flags.numel() == common.num_reqs
            and not flags.any().item()
        ):
            decode = super().build(common_prefix_len, common, *args, **kwargs)
            return GDNGraphMetadata(**vars(decode), use_uniform_decode=True)
        return gdn_metadata(self, common)

    def _shared_full_bucket(self, metadata):
        return (
            provider_name(self.vllm_config) is not None
            and full_graph_requested(self.vllm_config)
            and 1
            < metadata.num_actual_tokens
            <= self.compilation_config.max_cudagraph_capture_size
        )


def _stage(builder, name, source, size, fill=0):
    buffers = builder._graph_buffers
    shape = (size, *source.shape[1:])
    key = (name, shape)
    if key not in buffers:
        buffers[key] = torch.empty(
            shape, device=builder._graph_device, dtype=source.dtype
        )
    target = buffers[key]
    target[: len(source)].copy_(source, non_blocking=True)
    target[len(source) :].fill_(fill)
    return target


def gdn_metadata(builder, m):
    """Use the varlen chunk path for all rows, including decode rows in mixed batches."""
    from vllm.model_executor.layers.fla.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )
    from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE

    if builder.gdn_prefill_backend != "triton":
        raise ValueError("Packed FULL graphs require Triton GDN prefill")
    if not hasattr(builder, "_graph_buffers"):
        builder._graph_buffers = {}
        builder._graph_device = m.query_start_loc.device
    max_tokens = 1 << (m.num_actual_tokens - 1).bit_length()
    requests = m.num_reqs
    starts = m.query_start_loc
    # Use fresh CPU storage for FLA's identity-based tensor cache.
    cpu = m.query_start_loc_cpu.clone()
    states = mamba_get_block_table_tensor(
        m.block_table_tensor,
        m.seq_lens,
        builder.kv_cache_spec,
        builder.vllm_config.cache_config.mamba_cache_mode,
    )[:, 0]
    ids = _stage(builder, "states", states, requests)
    initial = _stage(builder, "initial", m.seq_lens > starts.diff(), requests)
    # Each request may add a partial tile. Extra programs start beyond
    # the end of sequence zero and the FLA kernels mask their stores.
    tiles = (max_tokens + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE
    indices = prepare_chunk_indices(cpu, FLA_CHUNK_SIZE)
    chunks = _stage(builder, "chunks", indices, tiles + requests)
    chunks[len(indices) :, 1].fill_(tiles)
    offsets = _stage(
        builder, "offsets", prepare_chunk_offsets(cpu, FLA_CHUNK_SIZE), requests + 1
    )
    nums, _, _ = compute_causal_conv1d_metadata(cpu, device=starts.device)
    for block, plan in nums.items():
        count = plan["tot"]
        capacity = (max_tokens + block - 1) // block + requests
        for name in ("batch_ptr", "token_chunk_offset_ptr"):
            plan[name] = _stage(
                builder, name, plan[name][:count], capacity, PAD_SLOT_ID
            )
        plan["tot"] = capacity
    return GDNGraphMetadata(
        num_prefills=requests,
        num_prefill_tokens=m.num_actual_tokens,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=m.num_actual_tokens,
        has_initial_state=initial,
        non_spec_query_start_loc=starts,
        non_spec_state_indices_tensor=ids,
        chunk_indices=chunks,
        chunk_offsets=offsets,
        prefill_query_start_loc=starts,
        prefill_state_indices=ids,
        prefill_has_initial_state=initial,
        nums_dict=nums,
        batch_ptr=plan["batch_ptr"],
        token_chunk_offset_ptr=plan["token_chunk_offset_ptr"],
    )
