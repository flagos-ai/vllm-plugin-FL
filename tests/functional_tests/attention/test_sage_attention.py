# Copyright (c) 2026 BAAI. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton GPU"),
]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_chunked_sage(dtype):
    from vllm_fl.attention.sage.sage_attention import (
        MODES,
        sage_attention,
    )

    torch.manual_seed(42)
    # Shared prefix, non-monotonic page IDs, incomplete tiles, strided heads.
    q = torch.randn(88, 8, 256, device="cuda", dtype=dtype)[:, ::2]
    k, v = torch.randn(2, 6, 16, 2, 256, device="cuda", dtype=dtype).unbind()
    table = torch.tensor([[4, 0, 2, 1, 5, 3]], device="cuda", dtype=torch.int32)
    for start, end in [(0, 39), (39, 88), (63, 88), (0, 88)]:
        if start == 63:
            k[4].neg_()
        if start == 0 and end == 88:
            table[0, :2] = table[0, :2].flip(0)
        pos = torch.arange(end, device="cuda")
        keys = k[table[0, pos // 16], pos % 16].repeat_interleave(2, 1).float()
        values = v[table[0, pos // 16], pos % 16].repeat_interleave(2, 1).float()
        logits = torch.einsum("qhd,khd->hqk", q[start:end].float(), keys) / 16
        logits.masked_fill_(pos[None, :] > pos[start:, None], -torch.inf)
        ref = torch.einsum("hqk,khd->qhd", logits.softmax(-1), values)
        before = k.clone()
        expected = None
        for mode in MODES:
            out = torch.empty_like(q)[start:end]
            sage_attention(
                q[start:end],
                k,
                v,
                out,
                table,
                torch.tensor([0, end - start], device="cuda", dtype=torch.int32),
                torch.tensor([end], device="cuda", dtype=torch.int32),
                end - start,
                end,
                1 / 16,
                mode=mode,
            )
            assert (out.float() - ref).norm() / ref.norm() < 0.035
            if expected is None:
                expected = out
            elif mode == "stream":
                # Stream may tune a different softmax reduction width.
                diff = (out.float() - expected.float()).norm()
                assert diff / expected.float().norm() < 0.01
            else:
                torch.testing.assert_close(out, expected, atol=0, rtol=0)
            assert torch.equal(before, k)


@pytest.mark.parametrize("original", ["flaggems", "triton"])
@pytest.mark.parametrize("full", [True, False])
def test_mixed_route(original, full, monkeypatch):
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends import triton_attn

    from vllm_fl.attention.sage import backend
    from vllm_fl.dispatch.backends.flaggems.impl import attention

    use_triton = original == "triton"
    adapter = (
        backend.SageAttentionBackend if use_triton else backend.SageFLAttentionBackend
    )
    parent = (
        triton_attn.TritonAttentionBackend
        if use_triton
        else attention.AttentionFLBackend
    )
    assert adapter.get_kv_cache_shape(3, 16, 1, 256) == parent.get_kv_cache_shape(
        3, 16, 1, 256
    )
    impl = adapter.get_impl_cls()(4, 256, 1 / 16, 1, None, None, "auto")
    builder = object.__new__(adapter.get_builder_cls())
    builder.vllm_config = SimpleNamespace(
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        model_config=SimpleNamespace(max_model_len=48),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL if full else CUDAGraphMode.NONE,
            max_cudagraph_capture_size=33,
        ),
    )
    builder.aot_schedule = builder.use_full_cuda_graph = False
    builder.aot_sliding_window = None
    builder.dcp_world_size = 1
    builder.seq_threshold_3D = 64
    builder.num_par_softmax_segments = 16
    builder.softmax_segm_output = None
    builder.softmax_segm_max = None
    builder.softmax_segm_expsum = None
    query = torch.zeros(33, 4, 256, device="cuda", dtype=torch.bfloat16)
    cache = query.new_ones(adapter.get_kv_cache_shape(3, 16, 1, 256))
    table = torch.arange(3, device="cuda", dtype=torch.int32).repeat(2, 1)
    offsets = torch.tensor([0, 1, 33], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=offsets.cuda(),
        query_start_loc_cpu=offsets,
        seq_lens=table.new_tensor([12, 48]),
        num_reqs=2,
        num_actual_tokens=33,
        max_query_len=32,
        max_seq_len=48,
        block_table_tensor=table,
        slot_mapping=table.new_zeros(33),
        is_prefilling=torch.tensor([False, True]),
    )
    layer = SimpleNamespace(**{"_" + x + "_scale": query.new_ones(1) for x in "qkv"})
    calls = []

    def native(**kwargs):
        calls.append(kwargs["max_seqlen_q"])
        if use_triton:
            assert kwargs["num_par_softmax_segments"] == 16
        kwargs["out"].fill_(2)

    if use_triton:
        monkeypatch.setattr(triton_attn, "unified_attention", native)
    else:
        monkeypatch.setattr(attention, "flash_attn_varlen_func", native)

    output = torch.empty_like(query)

    def forward(meta):
        impl.forward(layer, query, None, None, cache, meta, output=output)

    meta = builder.build(0, common)
    forward(meta)
    assert calls == [1]
    assert torch.all(output[:1] == 2) and torch.all(output[1:] == 1)
    if full:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward(meta)
        offsets[1] = 12
        common.query_start_loc.copy_(offsets)
        common.is_prefilling.fill_(True)
        builder.build(0, common)
        graph.replay()
        assert torch.all(output == 1)
        offsets[1] = 1
        common.query_start_loc.copy_(offsets)
        common.is_prefilling[0] = False
        builder.build(0, common)
        graph.replay()
        assert torch.all(output[:1] == 2) and torch.all(output[1:] == 1)
    warnings = []
    monkeypatch.setattr(
        backend.logger,
        "warning_once",
        lambda fmt, *args, **kwargs: warnings.append(fmt % args),
    )
    meta.causal = False
    forward(meta)
    assert torch.all(output == 2)
    assert len(warnings) == 1
    assert f"fallback to {original}" in warnings[0]
    assert "causal" in warnings[0] and "\n" not in warnings[0]


@pytest.mark.parametrize("mode", ["paged", "stream"])
def test_sage_replay(mode, monkeypatch):
    """Replay with a changed block table, a shared prefix and a padded row."""
    from vllm_fl.attention.sage import sage_attention as sage

    if mode == "paged":
        # Force a separate launch per row, including an empty middle row.
        monkeypatch.setattr(sage, "SAGE_MAX_WORKSPACE_BYTES", 65 * 2 * (256 + 4))

    q = torch.randn(51, 4, 256, device="cuda", dtype=torch.bfloat16)
    k, v = q.new_empty(2, 5, 32, 2, 256).normal_().unbind()
    starts = torch.tensor([0, 34, 34, 51], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([65, 0, 52], device="cuda", dtype=torch.int32)
    table = torch.tensor(
        [[1, 0, 2], [-1, -1, -1], [1, 3, -1]], device="cuda", dtype=torch.int32
    )
    out = torch.empty_like(q)
    args = (q, k, v, out, table, starts, lengths, 34, 65, 1 / 16)
    graph = torch.cuda.CUDAGraph()
    sage.graph_attention(*args, mode=mode)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        sage.graph_attention(*args, mode=mode)
    table[0, 1] = 4
    lengths[2] = 50
    out.fill_(float("nan"))
    graph.replay()
    for i, (begin, end, total) in enumerate(((0, 34, 65), (34, 51, 50))):
        pages = table[i * 2, : (total + 31) // 32]
        keys = k[pages].flatten(0, 1)[:total].repeat_interleave(2, 1).float()
        values = v[pages].flatten(0, 1)[:total].repeat_interleave(2, 1).float()
        pos = torch.arange(total, device="cuda")
        logits = torch.einsum("qhd,khd->hqk", q[begin:end].float(), keys) / 16
        logits.masked_fill_(
            pos[None, :] > pos[total - (end - begin) :, None], -torch.inf
        )
        ref = torch.einsum("hqk,khd->qhd", logits.softmax(-1), values)
        assert (out[begin:end].float() - ref).norm() / ref.norm() < 0.035


def test_sage_tile_candidates(monkeypatch):
    # Exercise every candidate even if autotuning never selects it locally.
    from vllm_fl.attention.sage import sage_attention as sage

    q = torch.randn(79, 2, 128, device="cuda", dtype=torch.bfloat16)
    k, v = q.new_empty(2, 7, 16, 1, 128).normal_().unbind()
    table = torch.arange(7, device="cuda", dtype=torch.int32)[None]
    starts = torch.tensor([0, 79], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([101], device="cuda", dtype=torch.int32)
    keys = k.flatten(0, 1)[:101, 0].float()
    values = v.flatten(0, 1)[:101, 0].float()
    logits = (q.float() @ keys.T) * (128**-0.5)
    mask = (
        torch.arange(101, device="cuda") > torch.arange(22, 101, device="cuda")[:, None]
    )
    ref = logits.masked_fill(mask[:, None], -torch.inf).softmax(-1) @ values
    pack_configs = sage._pack_keys.configs
    for i, config in enumerate(sage._forward.configs):
        monkeypatch.setattr(sage._forward, "configs", [config])
        monkeypatch.setattr(
            sage._pack_keys, "configs", [pack_configs[i % len(pack_configs)]]
        )
        for mode in ("paged", "stream"):
            out = torch.full_like(q, float("nan"))
            sage.sage_attention(
                q, k, v, out, table, starts, lengths, 79, 101, 128**-0.5, mode=mode
            )
            assert (out.float() - ref).norm() / ref.norm() < 0.035


def test_cold_autotune_guard(monkeypatch):
    from vllm_fl.attention.sage import sage_attention as sage

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="Warm up"):
        sage._before_tuning([], {})


@pytest.mark.parametrize("workspace", [256 << 20, 1 << 20])
def test_long_context_replay(monkeypatch, workspace):
    from vllm_fl.attention.sage import sage_attention as sage

    monkeypatch.setattr(sage, "SAGE_MAX_WORKSPACE_BYTES", workspace)
    capacity = 262144
    page_size = 256
    pages = capacity // page_size
    query = torch.zeros(2, 2, 256, device="cuda", dtype=torch.bfloat16)
    key = query.new_zeros(pages, page_size, 1, 256)
    value = torch.zeros_like(key)
    value[pages // 2 :].fill_(1)
    table = torch.arange(pages, device="cuda", dtype=torch.int32)[None]
    starts = table.new_tensor([0, 2])
    lengths = table.new_tensor([capacity])
    output = torch.empty_like(query)
    args = (query, key, value, output, table, starts, lengths, 2, capacity, 1 / 16)
    sage.graph_attention(*args, mode="paged")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sage.graph_attention(*args, mode="paged")
    for length in (capacity, capacity // 2, capacity):
        lengths.fill_(length)
        graph.replay()
        expected = max(0, length - capacity // 2) / length
        torch.testing.assert_close(output, torch.full_like(output, expected))


def test_shared_workspace_graph(monkeypatch):
    from vllm.v1.worker import workspace

    from vllm_fl.attention.sage import provider, sage_attention as sage

    manager = workspace.WorkspaceManager(torch.device("cuda"), 1)
    monkeypatch.setattr(workspace, "_manager", manager)
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=128),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
    )
    monkeypatch.setattr(provider, "get_current_vllm_config_or_none", lambda: config)
    first = provider.SageWorkspace(1, 64)
    second = provider.SageWorkspace(1, 64)
    manager.lock()
    packed, scales = first.acquire()
    assert packed.shape == (256, 1, 64)
    assert packed.data_ptr() == second.acquire()[0].data_ptr()
    assert packed.untyped_storage().data_ptr() == scales.untyped_storage().data_ptr()
    assert provider.SageWorkspace(1, 64).acquire() is None
    query = torch.ones(4, 2, 64, device="cuda", dtype=torch.bfloat16)
    key = query.new_ones(4, 32, 1, 64)
    value = key.clone()
    table = torch.arange(4, dtype=torch.int32, device="cuda")[None]
    starts = table.new_tensor([0, 4])
    lengths = table.new_tensor([128])
    output = torch.empty_like(query)

    def forward():
        sage.sage_attention(
            query,
            key,
            value,
            output,
            table,
            starts,
            lengths,
            4,
            128,
            1 / 8,
            workspace=first.acquire(),
        )

    forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    value.fill_(2)
    packed.zero_()
    scales.zero_()
    graph.replay()
    torch.testing.assert_close(output, torch.full_like(output, 2))
    assert torch.all(scales[:128] > 0)


def test_auto_strategy(monkeypatch):
    from vllm_fl.attention.sage import sage_attention as sage

    query = torch.zeros(4, 2, 64, device="cuda", dtype=torch.float16)
    key = query.new_zeros(4, 32, 1, 64)
    table = torch.arange(4, dtype=torch.int32, device="cuda").view(2, 2)
    starts = table.new_tensor([0, 2, 4])
    lengths = table.new_tensor([64, 64])
    calls = []
    monkeypatch.setattr(
        sage, "sage_attention", lambda *args, **kw: calls.append(kw["mode"])
    )
    args = (query, key, key, query, table, starts, lengths, 2, 64, 1 / 8)
    for capacity, expected in [
        (128, ["paged"]),
        (64, ["paged", "paged"]),
        (32, ["stream"]),
    ]:
        calls.clear()
        workspace = (
            key.new_empty(capacity, 1, 64, dtype=torch.int8),
            key.new_empty(capacity, 1, dtype=torch.float32),
        )
        sage.graph_attention(*args, workspace=workspace)
        assert calls == expected


@pytest.mark.parametrize("segments", [False, True])
def test_inherited_triton_decode(segments):
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionImpl,
        TritonAttentionMetadata,
    )

    from vllm_fl.attention.sage.backend import SageAttentionImpl

    args = (12, 256, 1 / 16, 2, None, None, "auto")
    native = TritonAttentionImpl(*args)
    adapted = SageAttentionImpl(*args)
    assert type(adapted).do_kv_cache_update is TritonAttentionImpl.do_kv_cache_update
    query = torch.randn(2, 12, 256, device="cuda", dtype=torch.bfloat16)
    cache = query.new_empty(64, 2, 16, 2, 256).normal_()
    table = torch.randperm(64, device="cuda", dtype=torch.int32).view(2, 32)
    temp = torch.empty(2, 12, 16, 256, device="cuda")
    meta = TritonAttentionMetadata(
        num_actual_tokens=2,
        max_query_len=1,
        query_start_loc=table.new_tensor([0, 1, 2]),
        max_seq_len=512,
        seq_lens=table.new_tensor([373, 511]),
        block_table=table,
        slot_mapping=table.new_tensor([0, 1]),
        seq_threshold_3D=2 if segments else 1,
        num_par_softmax_segments=16,
        softmax_segm_output=temp,
        softmax_segm_max=torch.empty_like(temp[..., 0]),
        softmax_segm_expsum=torch.empty_like(temp[..., 0]),
        causal=True,
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
    )
    layer = SimpleNamespace(_k_scale=query.new_ones(1), _v_scale=query.new_ones(1))
    inputs = (layer, query, None, None, cache, meta)
    expected = native.forward(*inputs, output=torch.empty_like(query))
    actual = adapted.forward(*inputs, output=torch.empty_like(query))
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
