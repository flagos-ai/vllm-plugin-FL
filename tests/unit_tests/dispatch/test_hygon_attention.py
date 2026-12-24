from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("page_size", [16, 1056])
def test_hygon_paged_kv_update(page_size):
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", None) != "hygon":
        pytest.skip("requires Hygon hardware")
    pytest.importorskip("lightop")
    pytest.importorskip("aiter.ops.triton.unified_attention")
    from vllm_fl.dispatch.backends.vendor.hygon.impl.attention import HygonAttentionImpl

    heads, dim = 2, 128
    scale = torch.ones(1, device="cuda")
    layer = SimpleNamespace(_k_scale=scale, _v_scale=scale)
    impl = HygonAttentionImpl(4, dim, dim**-0.5, heads, None, None, "bfloat16")
    cache = torch.zeros(
        3, 2, page_size, heads, dim, dtype=torch.bfloat16, device="cuda"
    )
    qkv = torch.randn(5, 3, heads, dim, dtype=cache.dtype, device="cuda")
    slots = torch.tensor([page_size + 1, -1, 0, 2 * page_size + 5], device="cuda")
    impl.do_kv_cache_update(layer, qkv[:, 1], qkv[:, 2], cache, slots)

    expected = torch.zeros_like(cache)
    for token, slot in enumerate(slots.tolist()):
        if slot >= 0:
            block, offset = divmod(slot, page_size)
            expected[block, :, offset] = qkv[token, 1:]
    torch.testing.assert_close(cache, expected)


@pytest.mark.parametrize("packed", [False, True])
def test_hygon_vit_dispatch(packed, monkeypatch):
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", None) != "hygon":
        pytest.skip("requires Hygon FlashAttention")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention import mm_encoder_attention as mm
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_fl.dispatch.backends.vendor.hygon.impl.mm_encoder_attention import (
        HygonMMEncoderAttention,
        register_mm_encoder_attention,
    )

    monkeypatch.setattr(
        mm, "get_vit_attn_backend", lambda **kwargs: AttentionBackendEnum.FLASH_ATTN
    )
    with set_current_vllm_config(VllmConfig()):
        register_mm_encoder_attention()
        register_mm_encoder_attention()
        layer = mm.MMEncoderAttention(4, 64, num_kv_heads=2)
        assert type(layer) is HygonMMEncoderAttention
        shape = (1, 12) if packed else (2, 6)

        def sample(heads):
            x = torch.randn(*shape, heads, 128, device="cuda", dtype=torch.bfloat16)[
                ..., ::2
            ]
            return x if packed else x.flatten(2)

        q, k, v = sample(4), sample(2), sample(2)
        bounds = [0, 3, 7, 12] if packed else [0, 6, 12]
        starts = (
            torch.tensor(bounds, device="cuda", dtype=torch.int32) if packed else None
        )
        max_len = torch.tensor(5, dtype=torch.int32) if packed else None
        out = layer(q, k, v, starts, max_len)
        compiled = torch.compile(layer, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(q, k, v, starts, max_len), out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = layer(q, k, v, starts, max_len)
        graph.replay()
        torch.testing.assert_close(out, replay)
        result = out.reshape(-1, 4, 64).float()
        for start, stop in zip(bounds, bounds[1:]):
            q_seq = q.reshape(-1, 4, 64)[start:stop].float().transpose(0, 1)
            k_seq = (
                k.reshape(-1, 2, 64)[start:stop]
                .float()
                .transpose(0, 1)
                .repeat_interleave(2, 0)
            )
            v_seq = (
                v.reshape(-1, 2, 64)[start:stop]
                .float()
                .transpose(0, 1)
                .repeat_interleave(2, 0)
            )
            expected = ((q_seq @ k_seq.transpose(1, 2)) * layer.scale).softmax(
                -1
            ) @ v_seq
            torch.testing.assert_close(
                result[start:stop], expected.transpose(0, 1), atol=0.02, rtol=0.02
            )


def test_hygon_sparse_mla_is_independent_of_dense_symbols(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_fl.dispatch import capabilities
    from vllm_fl.dispatch.backends.vendor.hygon.hygon import HygonBackend

    backend = HygonBackend()
    monkeypatch.setattr(rocm_aiter_ops, "is_mla_enabled", lambda: True)
    monkeypatch.setattr(
        capabilities, "get_vendor_operator", lambda module, symbol: object
    )
    assert (
        backend.attention_backend(use_mla=True)
        == AttentionBackendEnum.ROCM_AITER_MLA.get_path()
    )
    with pytest.raises(NotImplementedError, match="sparse MLA"):
        backend.attention_backend(use_mla=True, use_sparse=True)
    with pytest.raises(ValueError, match="requires use_mla"):
        backend.attention_backend(use_sparse=True)
