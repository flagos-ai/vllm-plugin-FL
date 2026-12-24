# Copyright (c) 2026 BAAI. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from vllm_fl.attention.gdn import gdn_metadata


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
def test_gdn_staging():
    # One graph should see the next step's lengths, page IDs and chunk plan.
    builder = SimpleNamespace(
        gdn_prefill_backend="triton",
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=256),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(mamba_cache_mode="none")
        ),
        kv_cache_spec=None,
    )
    cpu = torch.tensor([0, 128, 256], dtype=torch.int32)
    m = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=256,
        query_start_loc=cpu.cuda(),
        query_start_loc_cpu=cpu,
        seq_lens=cpu.diff().cuda(),
        block_table_tensor=torch.tensor([[1], [2]], dtype=torch.int32, device="cuda"),
    )
    first = gdn_metadata(builder, m)
    attrs = (
        "prefill_state_indices",
        "prefill_has_initial_state",
        "prefill_query_start_loc",
        "chunk_indices",
        "chunk_offsets",
        "batch_ptr",
        "token_chunk_offset_ptr",
    )
    recorded = [getattr(first, key) for key in attrs]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        copies = [t.clone() for t in recorded]
    for counts, seq, ids in [
        ([1, 129], [21, 129], [4, 6]),
        ([67, 0], [100, 0], [5, 0]),
        ([65, 65], [65, 120], [3, 1]),
    ]:
        cpu.copy_(torch.tensor([0, counts[0], sum(counts)]))
        m.query_start_loc.copy_(cpu)
        m.seq_lens.copy_(torch.tensor(seq))
        m.block_table_tensor[:, 0].copy_(torch.tensor(ids))
        meta = gdn_metadata(builder, m)
        assert all(
            getattr(meta, key).data_ptr() == t.data_ptr()
            for key, t in zip(attrs, recorded)
        )
        graph.replay()
        states, initial, starts, chunks, offsets, batch, positions = [
            x.tolist() for x in copies
        ]
        assert states == ids and starts == cpu.tolist()
        assert initial == [s > n for s, n in zip(seq, counts)]
        tiles = [[i, j] for i, n in enumerate(counts) for j in range((n + 63) // 64)]
        assert chunks == tiles + [[0, 4]] * (len(chunks) - len(tiles))
        assert offsets == [0, (counts[0] + 63) // 64, len(tiles)]
        conv = [(i, j) for i, n in enumerate(counts) for j in range((n + 7) // 8)]
        assert list(zip(batch, positions)) == conv + [(-1, -1)] * (
            len(batch) - len(conv)
        )


def test_full_graph_opt_in(monkeypatch):
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backend import AttentionCGSupport
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_fl.attention.gdn import GDNAttentionMetadataBuilderFL
    from vllm_fl.attention.sage.backend import SageAttentionMetadataBuilder

    config = SimpleNamespace(
        attention_config=SimpleNamespace(backend=AttentionBackendEnum.CUSTOM),
        additional_config={"fl_attention": {"backend": "sage"}},
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL),
        speculative_config=None,
        model_config=SimpleNamespace(max_model_len=65536),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
        ),
    )

    def supported():
        return all(
            builder.get_cudagraph_support(config, None) == AttentionCGSupport.ALWAYS
            for builder in (SageAttentionMetadataBuilder, GDNAttentionMetadataBuilderFL)
        )

    assert supported()
    config.model_config.max_model_len = 262144
    assert supported()
    for obj, key, value in (
        (config.compilation_config, "cudagraph_mode", CUDAGraphMode.FULL_DECODE_ONLY),
        (config, "speculative_config", object()),
        (config, "additional_config", {}),
        (config.parallel_config, "decode_context_parallel_size", 2),
        (config.parallel_config, "prefill_context_parallel_size", 2),
        (config.parallel_config, "enable_dbo", True),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            assert not supported()


def test_gdn_decode_selection(monkeypatch):
    from dataclasses import replace

    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_fl.attention import gdn

    builder = object.__new__(gdn.GDNAttentionMetadataBuilderFL)
    builder.compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL, max_cudagraph_capture_size=8
    )
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(backend=AttentionBackendEnum.CUSTOM),
        additional_config={"fl_attention": {"backend": "sage"}},
        compilation_config=builder.compilation_config,
        cache_config=SimpleNamespace(mamba_cache_mode="none"),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
        ),
    )
    builder.use_spec_decode = False
    builder._uniform_buckets = set()
    builder.use_full_cuda_graph = True
    builder.decode_cudagraph_max_bs = 2
    builder.kv_cache_spec = None
    builder.non_spec_state_indices_tensor = torch.empty(2, dtype=torch.int32)
    builder.non_spec_query_start_loc = torch.empty(3, dtype=torch.int32)
    monkeypatch.setattr(gdn, "gdn_metadata", lambda *_: SimpleNamespace())
    starts = torch.arange(3, dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=torch.tensor([4, 5]),
        num_reqs=2,
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=8,
        block_table_tensor=torch.tensor([[1], [2]]),
        slot_mapping=torch.tensor([0, 1]),
        is_prefilling=torch.tensor([False, False]),
    )
    capture = builder.build_for_cudagraph_capture(common)
    padded = torch.tensor([0, 1, 1])
    decode = replace(
        common,
        max_query_len=1,
        query_start_loc=padded,
        query_start_loc_cpu=padded,
        seq_lens=torch.tensor([6, 0]),
        block_table_tensor=torch.tensor([[7], [0]]),
    )
    assert not getattr(builder.build(0, decode), "use_uniform_decode", False)
    native = capture.prepare_uniform_decode()
    assert native.num_decodes == 2 and native.num_prefills == 0
    replay = builder.build(0, decode)
    assert replay.use_uniform_decode
    assert native.non_spec_state_indices_tensor.tolist() == [7, 0]
    assert native.non_spec_query_start_loc.tolist() == [0, 1, 1]
    for batch in (
        common,
        replace(decode, is_prefilling=torch.tensor([True, False])),
        replace(decode, is_prefilling=None),
        replace(decode, num_actual_tokens=4),
    ):
        assert not getattr(builder.build(0, batch), "use_uniform_decode", False)
    builder.vllm_config.speculative_config = object()
    assert not hasattr(builder.build(0, decode), "use_uniform_decode")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graphs")
def test_shared_short_bucket():
    from dataclasses import dataclass

    from vllm_fl.attention.sage.backend import SageAttentionMetadataBuilder

    @dataclass
    class Batch:
        query_start_loc: torch.Tensor
        seq_lens: torch.Tensor
        block_table_tensor: torch.Tensor
        max_query_len: int
        num_reqs: int = 4
        num_actual_tokens: int = 4

    builder = SimpleNamespace(
        vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4))
    )

    def device(values):
        return torch.tensor(values, dtype=torch.int32, device="cuda")

    batch = Batch(
        device([0, 1, 2, 3, 4]), device([5, 6, 7, 8]), device([[3], [4], [8], [9]]), 1
    )
    first = SageAttentionMetadataBuilder._short(builder, batch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        table = first.block_table_tensor.clone()
        lengths = first.seq_lens.clone()
        starts = first.query_start_loc.clone()
    batch.max_query_len = 2
    batch.query_start_loc = device([0, 1, 3, 3, 3])
    SageAttentionMetadataBuilder._short(builder, batch)
    graph.replay()
    assert table[:3].tolist() == [[3], [4], [4]]
    assert lengths.tolist() == [5, 5, 6, 0]
    assert starts.tolist() == [0, 1, 2, 3, 3]
