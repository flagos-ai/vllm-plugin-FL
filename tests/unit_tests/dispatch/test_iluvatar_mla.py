from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.iluvatar.impl.mla import (
    IluvatarMLABackend,
    IluvatarMLAImpl,
    IluvatarMLAPrefillBackend,
)


@pytest.fixture
def iluvatar_platform():
    if not torch.cuda.is_available():
        pytest.skip("Requires accelerator")
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", None) != "iluvatar":
        pytest.skip("Requires Iluvatar accelerator")


def test_backend_implementation():
    assert IluvatarMLABackend.get_impl_cls() is IluvatarMLAImpl
    assert "fp8" not in IluvatarMLABackend.supported_kv_cache_dtypes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cache_update(dtype, iluvatar_platform):
    latent = torch.randn(4, 512, device="cuda", dtype=dtype)
    rope = torch.randn(4, 1, 64, device="cuda", dtype=dtype)
    cache = torch.zeros(3, 16, 576, device="cuda", dtype=dtype)
    slots = torch.tensor([0, 17, -1, 47], device="cuda", dtype=torch.int64)
    implementation = object.__new__(IluvatarMLAImpl)
    implementation.do_kv_cache_update(latent, rope, cache, slots, "auto", None)
    expected = torch.zeros_like(cache)
    for token, slot in [(0, 0), (1, 17), (3, 47)]:
        expected[slot // 16, slot % 16] = torch.cat((latent[token], rope[token, 0]))
    torch.testing.assert_close(cache, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_prefill_matches_sdpa(dtype, iluvatar_platform):
    backend = object.__new__(IluvatarMLAPrefillBackend)
    backend.scale = 192**-0.5
    starts = torch.tensor([0, 5, 12], device="cuda", dtype=torch.int32)
    backend._prefill_metadata = SimpleNamespace(query_start_loc=starts, max_query_len=7)
    query = torch.randn(12, 8, 192, device="cuda", dtype=dtype)
    key = torch.randn_like(query)
    value = torch.randn(12, 8, 128, device="cuda", dtype=dtype)
    output, lse = backend.run_prefill_new_tokens(query, key, value, True)
    reference = torch.cat(
        [
            torch.nn.functional.scaled_dot_product_attention(
                query[start:end].float().transpose(0, 1),
                key[start:end].float().transpose(0, 1),
                value[start:end].float().transpose(0, 1),
                is_causal=True,
                scale=backend.scale,
            ).transpose(0, 1)
            for start, end in [(0, 5), (5, 12)]
        ]
    )
    torch.testing.assert_close(output.float(), reference, atol=0.04, rtol=0.04)
    assert lse.shape == (8, 12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sequence_length", [7, 35])
def test_decode_matches_reference(dtype, sequence_length, iluvatar_platform):
    implementation = object.__new__(IluvatarMLAImpl)
    implementation.kv_lora_rank = 512
    implementation.scale = 192**-0.5
    implementation._sm_count = 64
    implementation.dcp_world_size = 1
    query = torch.randn(1, 8, 576, device="cuda", dtype=dtype)
    cache = torch.randn(3, 16, 576, device="cuda", dtype=dtype)
    block_table = torch.tensor([[2, 0, 1]], device="cuda", dtype=torch.int32)
    metadata = SimpleNamespace(
        decode=SimpleNamespace(
            block_table=block_table,
            seq_lens=torch.tensor([sequence_length], device="cuda", dtype=torch.int32),
        ),
        max_seq_len=sequence_length,
        causal=True,
    )
    layer = SimpleNamespace(_k_scale=torch.ones((), device="cuda"))
    output, lse = implementation.forward_mqa(query, cache, metadata, layer)
    keys = cache[block_table[0].long()].reshape(-1, 576)[:sequence_length].float()
    scores = torch.einsum("bhd,kd->bhk", query.float(), keys) * implementation.scale
    reference = torch.einsum("bhk,kd->bhd", scores.softmax(-1), keys[:, :512])
    torch.testing.assert_close(output.float(), reference, atol=0.04, rtol=0.04)
    torch.testing.assert_close(lse.float(), scores.logsumexp(-1), atol=0.04, rtol=0.04)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_context_chunk_matches_reference(dtype, iluvatar_platform):
    backend = object.__new__(IluvatarMLAPrefillBackend)
    backend.scale = 192**-0.5
    chunk = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3, 8], device="cuda", dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 7, 18], device="cuda", dtype=torch.int32),
        max_query_len=5,
        max_seq_len=11,
    )
    query = torch.randn(8, 8, 192, device="cuda", dtype=dtype)
    key = torch.randn(18, 8, 192, device="cuda", dtype=dtype)
    value = torch.randn(18, 8, 128, device="cuda", dtype=dtype)
    destination = torch.empty_like(query[..., :128])
    output, lse = backend.run_prefill_context_chunk(
        chunk, query, key, value, out=destination
    )
    assert output is destination
    for query_start, query_end, key_start, key_end in [(0, 3, 0, 7), (3, 8, 7, 18)]:
        scores = (
            torch.einsum(
                "qhd,khd->hqk",
                query[query_start:query_end].float(),
                key[key_start:key_end].float(),
            )
            * backend.scale
        )
        reference = torch.einsum(
            "hqk,khd->qhd", scores.softmax(-1), value[key_start:key_end].float()
        )
        torch.testing.assert_close(
            output[query_start:query_end].float(), reference, atol=0.04, rtol=0.04
        )
        torch.testing.assert_close(
            lse[:, query_start:query_end].float(),
            scores.logsumexp(-1),
            atol=0.04,
            rtol=0.04,
        )


def test_attention_routes():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    from vllm_fl.dispatch.backends.vendor.iluvatar.iluvatar import IluvatarBackend

    backend = object.__new__(IluvatarBackend)
    assert backend.attention_backend() == AttentionBackendEnum.TRITON_ATTN.get_path()
    assert backend.attention_backend(use_mla=True) == (
        "vllm_fl.dispatch.backends.vendor.iluvatar.impl.mla.IluvatarMLABackend"
    )
    with pytest.raises(NotImplementedError, match="Sparse MLA"):
        backend.attention_backend(use_mla=True, use_sparse=True)


def test_prefill_backend_selection(monkeypatch):
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "cuda")
    monkeypatch.setattr(PlatformFL, "vendor_name", "iluvatar")
    assert PlatformFL.get_mla_prefill_backend_cls(None) is IluvatarMLAPrefillBackend


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
@pytest.mark.parametrize("head_dim", [320, 512, 576])
@pytest.mark.parametrize("use_fallback", [False, True])
@pytest.mark.parametrize("sequence_start", [None, 3])
def test_gather_cache_noncontiguous_blocks(
    head_dim, use_fallback, sequence_start, iluvatar_platform
):
    from vllm import _custom_ops

    from vllm_fl.dispatch.backends.vendor.iluvatar.impl.mla import (
        _register_cache_gather,
        gather_mla_cache,
    )

    _register_cache_gather()
    gather = (
        gather_mla_cache if use_fallback else _custom_ops.gather_and_maybe_dequant_cache
    )
    source = (
        torch.arange(3 * 4 * head_dim, device="cuda", dtype=torch.float32)
        .reshape(3, 4, head_dim)
        .to(torch.float16)
    )
    destination = torch.empty(5, head_dim, device="cuda", dtype=torch.float16)
    block_table = torch.tensor([[2, 0], [1, 2]], device="cuda", dtype=torch.int32)
    cu_seq_lens = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)
    token_to_seq = torch.tensor([0, 0, 0, 1, 1], device="cuda", dtype=torch.int32)
    seq_starts = (
        torch.tensor([0, sequence_start], device="cuda", dtype=torch.int32)
        if sequence_start is not None
        else None
    )
    gather(
        source,
        destination,
        block_table,
        cu_seq_lens,
        token_to_seq,
        5,
        "auto",
        torch.ones((), device="cuda"),
        seq_starts,
    )
    expected = torch.cat(
        (source[2, :3], source[1, :2])
        if sequence_start is None
        else (source[2, :3], source[1, 3:4], source[2, 0:1])
    )
    torch.testing.assert_close(destination, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("prefix_length", [7, 19])
def test_cached_context_merge_matches_full_attention(
    dtype, prefix_length, iluvatar_platform
):
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    torch.manual_seed(42)
    backend = object.__new__(IluvatarMLAPrefillBackend)
    backend.scale = 192**-0.5
    query = torch.randn(13, 8, 192, device="cuda", dtype=dtype)
    key = torch.randn(31, 8, 192, device="cuda", dtype=dtype)
    value = torch.randn(31, 8, 128, device="cuda", dtype=dtype)
    query_starts = torch.tensor([0, 13], device="cuda", dtype=torch.int32)

    def attention(start, end):
        key_starts = torch.tensor([0, end - start], device="cuda", dtype=torch.int32)
        return backend._attention(
            query,
            key[start:end],
            value[start:end],
            query_starts,
            key_starts,
            13,
            end - start,
            False,
            True,
        )

    full, _ = attention(0, 31)
    prefix, prefix_lse = attention(0, prefix_length)
    suffix, suffix_lse = attention(prefix_length, 31)
    assert full.dtype == prefix.dtype == suffix.dtype == torch.float32
    context = prefix.clone()
    output = torch.empty_like(context)
    merge_attn_states(output, context, prefix_lse, suffix, suffix_lse)
    torch.testing.assert_close(output, full, atol=2e-6, rtol=2e-5)
