# Copyright (c) 2026 BAAI. All rights reserved.
"""Ascend MiMo DiffKV cache and routing contracts."""

from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def backend():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    from vllm_fl.dispatch.backends.vendor.ascend.impl import mimo_diffkv

    return mimo_diffkv


def _config():
    text = SimpleNamespace(
        swa_head_dim=192,
        swa_v_head_dim=128,
        num_key_value_heads=4,
        swa_num_key_value_heads=8,
        sliding_window_size=128,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text, dtype=torch.bfloat16, enforce_eager=True
        ),
        attention_config=SimpleNamespace(backend=None),
        parallel_config=SimpleNamespace(tensor_parallel_size=16),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        speculative_config=None,
        quant_config=None,
        use_v2_model_runner=False,
    )


@pytest.mark.parametrize("v2", [False, True])
def test_backend_constraints(backend, monkeypatch, v2):
    config = _config()
    config.use_v2_model_runner = v2
    rotary = SimpleNamespace(kind=backend.BackendImplKind.VENDOR)

    def candidates(name):
        assert name == "rotary_embedding"
        return [rotary]

    monkeypatch.setattr(backend.get_default_manager(), "resolve_candidates", candidates)
    with pytest.raises(ValueError, match="rotary_embedding=reference"):
        backend.select_backend(config)
    rotary.kind = backend.BackendImplKind.REFERENCE
    selected = backend.select_backend(config)
    assert backend.select_backend(config) is selected
    assert selected.get_class() is backend.MiMoDiffKVBackend
    config.compilation_config = SimpleNamespace(
        cudagraph_mode=backend.CUDAGraphMode.NONE
    )
    config.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="eager"):
        backend.select_backend(config)
    if v2:
        config.compilation_config.cudagraph_mode = (
            backend.CUDAGraphMode.FULL_DECODE_ONLY
        )
        assert backend.select_backend(config) is selected
        with monkeypatch.context() as m:
            m.setattr(
                backend.torch_npu,
                "_npu_fused_infer_attention_score_v2_get_max_workspace",
                None,
            )
            with pytest.raises(RuntimeError, match="workspace"):
                backend.select_backend(config)
    config.model_config.enforce_eager = True
    config.quant_config = SimpleNamespace(store_dtype="mxfp4")
    with pytest.raises(ValueError, match="BF16 weights"):
        backend.select_backend(config)
    config.quant_config = None
    config.parallel_config.tensor_parallel_size = 4
    with pytest.raises(ValueError, match="TP8"):
        backend.select_backend(config)
    config.parallel_config.tensor_parallel_size = 16
    monkeypatch.setattr(backend.torch_npu, "npu_fused_infer_attention_score_v2", None)
    with pytest.raises(RuntimeError, match="attention v2"):
        backend.select_backend(config)


@pytest.mark.parametrize("window", [None, 128])
@pytest.mark.parametrize("length", [1, 9])
@pytest.mark.parametrize("v2", [False, True])
def test_paged_diffkv(backend, window, length, v2):
    # The first logical block is stored after the second one.
    generator = torch.Generator().manual_seed(123)

    def sample(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.bfloat16)

    q = sample(length, 4, 192)
    k = sample(155, 1, 192)
    v = sample(155, 1, 128)
    sink = sample(4) if window else None
    scores = torch.einsum("thd,sd->hts", q.double(), k[:, 0].double()) / 192**0.5
    distance = torch.arange(155 - length, 155)[:, None] - torch.arange(155)
    scores.masked_fill_(distance < 0, -torch.inf)
    if window:
        scores.masked_fill_(distance >= window, -torch.inf)
        scores = torch.cat(
            (scores, sink.double()[:, None, None].expand(-1, length, 1)), dim=-1
        )
    expected = torch.einsum(
        "hts,sd->thd", scores.softmax(-1)[..., :155], v[:, 0].double()
    )

    planes = torch.zeros(2, 3, 128, 192, dtype=torch.bfloat16)
    planes[0, 1] = k[:128, 0]
    planes[1, 1, :, :128] = v[:128, 0]
    planes[0, 0, : 27 - length] = k[128:-length, 0]
    planes[1, 0, : 27 - length, :128] = v[128:-length, 0]
    manager = planes.npu().transpose(0, 1)
    cache = manager
    if v2:
        from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

        from vllm_fl.kv_cache.ascend.hybrid import _attention_kernel_view

        spec_cls = SlidingWindowSpec if window else FullAttentionSpec
        logical = spec_cls(
            block_size=128,
            num_kv_heads=1,
            head_size=192,
            head_size_v=128,
            dtype=torch.bfloat16,
            sliding_window=window,
        )
        physical = backend.MiMoDiffKVBackend.customize_spec(logical)
        assert logical.head_size_v == 128
        assert physical.head_size_v == 192
        assert physical.page_size_bytes == 2 * 128 * 192 * 2
        cache = _attention_kernel_view(manager, physical, 128)
        assert cache.data_ptr() == manager.data_ptr()
    impl = object.__new__(backend.MiMoDiffKVImpl)
    impl.num_heads = 4
    impl.num_kv_heads = 1
    impl.scale = 192**-0.5
    impl.head_size = 192
    impl.sliding_window = window
    impl.sinks = sink.npu() if window else None
    meta = SimpleNamespace(
        num_actual_tokens=length,
        causal=True,
        slot_mapping=torch.arange(27 - length, 27, device="npu", dtype=torch.int32),
        block_tables=torch.tensor([[1, 0]], device="npu", dtype=torch.int32),
        actual_seq_lengths_q=[length],
        seq_lens_list=[155],
        attn_mask=torch.ones(2048, 2048, dtype=torch.bool).triu(1).npu(),
    )
    output = torch.full(
        (length, 4, 128), float("nan"), dtype=torch.bfloat16, device="npu"
    )
    assert (
        impl.forward(
            None, q.npu(), k[-length:].npu(), v[-length:].npu(), cache, meta, output
        )
        is output
    )
    torch.testing.assert_close(output.cpu().double(), expected, atol=0.01, rtol=0.01)
    torch.testing.assert_close(manager[0, 0, :27].cpu(), k[128:, 0])
    torch.testing.assert_close(manager[0, 1, :27, :128].cpu(), v[128:, 0])
    assert not manager[0, 1, :27, 128:].cpu().count_nonzero()
    assert not manager[2].cpu().count_nonzero()


def test_grouped_topk_without_fused_provider(backend, monkeypatch):
    from vllm_fl import dispatch
    from vllm_fl.ops.fused_moe import router

    registry = SimpleNamespace(get_implementations=lambda name: [])
    monkeypatch.setattr(
        dispatch, "get_default_manager", lambda: SimpleNamespace(registry=registry)
    )
    logits = torch.tensor([[2.0, 1.0, -1.0, -2.0]], device="npu")
    bias = torch.tensor([0.0, 0.0, 0.9, 0.0], device="npu")
    args = dict(
        hidden_states=torch.zeros((1, 8), device="npu"),
        gating_output=logits,
        topk=2,
        renormalize=True,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sigmoid",
        routed_scaling_factor=1.5,
        e_score_correction_bias=bias,
    )
    weights, ids = router._fl_grouped_topk(**args)
    sorted_ids, order = ids.cpu().sort()
    assert sorted_ids.tolist() == [[0, 2]]
    expected = torch.tensor(
        [[0.8807970779778823, 0.2689414213699951]], dtype=torch.float64
    )
    expected = expected * 1.5 / expected.sum()
    torch.testing.assert_close(
        weights.cpu().gather(1, order).double(), expected, atol=1e-5, rtol=1e-5
    )

    registry.get_implementations = lambda name: [object()]

    def fail(*args):
        raise RuntimeError("grouped kernel failed")

    monkeypatch.setattr(router, "_grouped_topk", fail)
    with pytest.raises(RuntimeError, match="grouped kernel failed"):
        router._fl_grouped_topk(**args)


def test_diffkv_rejects_invalid_layout_before_write_and_propagates_failure(
    backend, monkeypatch
):
    impl = object.__new__(backend.MiMoDiffKVImpl)
    impl.head_size = 192
    impl.num_kv_heads = 1
    impl.num_heads = 4
    impl.scale = 192**-0.5
    impl.sinks = None
    impl.sliding_window = None
    writes = []

    def update(key, value, cache, meta):
        writes.append(cache.data_ptr())
        assert value.shape[-1] == 192
        assert not value[..., 128:].count_nonzero()

    def fail(*args, **kwargs):
        raise RuntimeError("Attention launch failed")

    monkeypatch.setattr(impl, "reshape_and_cache", update)
    monkeypatch.setattr(backend.torch_npu, "npu_fused_infer_attention_score_v2", fail)
    meta = SimpleNamespace(
        num_actual_tokens=1,
        causal=True,
        actual_seq_lengths_q=[1],
        seq_lens_list=[1],
        block_tables=None,
        attn_mask=None,
    )
    q = torch.ones((1, 4, 192), dtype=torch.bfloat16)
    k = q[:, :1]
    v = k[..., :128]
    out = q[..., :128].contiguous()
    cache = torch.empty(2, 3, 128, 192, dtype=q.dtype).transpose(0, 1)
    with pytest.raises(ValueError, match="planar"):
        impl.forward(None, q, k, v, cache.contiguous(), meta, out)
    assert not writes
    with pytest.raises(RuntimeError, match="Attention launch failed"):
        impl.forward(None, q, k, v, cache, meta, out)
    assert writes == [cache.data_ptr()]


@pytest.mark.parametrize("window", [None, 128])
def test_mimo_graph_rebinds_lengths(backend, monkeypatch, window):
    from vllm.forward_context import BatchDescriptor

    from vllm_fl.compilation.graph_params import GraphParams

    params = GraphParams()
    descriptor = BatchDescriptor(num_tokens=1)
    params.prepare_capture(descriptor)
    monkeypatch.setattr(backend, "get_graph_params", lambda: params)
    impl = object.__new__(backend.MiMoDiffKVImpl)
    impl.num_heads, impl.num_kv_heads, impl.head_size = 4, 1, 192
    impl.scale, impl.sliding_window = 192**-0.5, window
    impl.sinks = torch.zeros(4, device="npu", dtype=torch.bfloat16) if window else None
    cache = torch.zeros((2, 1, 128, 1, 192), device="npu", dtype=torch.bfloat16)
    q = cache.new_zeros(1, 4, 192)
    k = cache.new_zeros(1, 1, 192)
    v = cache.new_ones(1, 1, 128)
    out = cache.new_empty(1, 4, 128)
    meta = SimpleNamespace(
        num_actual_tokens=1,
        causal=True,
        attn_state=backend.AscendAttentionState.DecodeOnly,
        slot_mapping=torch.zeros(1, device="npu", dtype=torch.int32),
        block_tables=torch.zeros(1, 1, device="npu", dtype=torch.int32),
        actual_seq_lengths_q=[1],
        seq_lens_list=[1],
        attn_mask=torch.ones(2048, 2048, dtype=torch.bool).triu(1).npu(),
    )
    layer = SimpleNamespace(layer_name="attn")
    ctx = SimpleNamespace(
        capturing=False, batch_descriptor=descriptor, attn_metadata={"attn": meta}
    )
    monkeypatch.setattr(backend, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(backend, "get_forward_context", lambda: ctx)
    stream = torch.npu.Stream()
    update = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        impl.forward(layer, q, k, v, cache, meta, out)
        ctx.capturing = True
        with torch.npu.graph(graph, stream=stream):
            impl.forward(layer, q, k, v, cache, meta, out)
        ctx.capturing = False
        for length in (2, 4):
            cache.zero_()
            out.fill_(float("nan"))
            meta.slot_mapping.fill_(length - 1)
            meta.seq_lens_list = [length]
            v.fill_(length + 2)
            stream.synchronize()
            graph.replay()
            impl.update_graph_params(update, ctx, descriptor, None)
            torch.npu.synchronize()
            # Zero logits give equal weights, including the optional sink.
            expected = (length + 2) / (length + int(window is not None))
            torch.testing.assert_close(
                out.cpu(), torch.full_like(out.cpu(), expected), atol=0.01, rtol=0.01
            )
            torch.testing.assert_close(
                cache[1, 0, length - 1, :, :128].cpu(), v[0].cpu()
            )
            assert not cache[1, 0, : length - 1].count_nonzero()
