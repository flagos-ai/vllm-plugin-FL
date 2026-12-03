"""Tests for the MUSA MLA prefill backend wiring."""

from types import SimpleNamespace

import pytest
import torch

from tests.utils.device_utils import get_backend

pytestmark = pytest.mark.skipif(get_backend() != "musa", reason="MUSA only")


def test_musa_uses_the_portable_mla_prefill_backend(monkeypatch):
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "musa")
    monkeypatch.setattr(PlatformFL, "vendor_name", "mthreads")

    from vllm_fl.dispatch.backends.vendor.musa.mla_prefill import (
        MusaSDPAMLAPrefillBackend,
    )

    assert PlatformFL.get_mla_prefill_backend_cls(None) is MusaSDPAMLAPrefillBackend


def test_other_platforms_keep_the_upstream_selection(monkeypatch):
    from vllm.platforms import Platform

    from vllm_fl.platform import PlatformFL

    sentinel = object()
    monkeypatch.setattr(
        Platform, "get_mla_prefill_backend_cls", classmethod(lambda cls, cfg: sentinel)
    )
    monkeypatch.setattr(PlatformFL, "device_type", "cuda")
    monkeypatch.setattr(PlatformFL, "vendor_name", "nvidia")

    assert PlatformFL.get_mla_prefill_backend_cls(None) is sentinel


def test_new_tokens_prefill_matches_causal_reference():
    from vllm_fl.dispatch.backends.vendor.musa.mla_prefill import (
        MusaSDPAMLAPrefillBackend,
    )

    torch.manual_seed(0)
    num_heads, head_dim, v_head_dim = 2, 8, 4
    lens = [5, 3]
    total = sum(lens)

    q = torch.randn(total, num_heads, head_dim, dtype=torch.float32)
    k = torch.randn(total, num_heads, head_dim, dtype=torch.float32)
    v = torch.randn(total, num_heads, v_head_dim, dtype=torch.float32)

    backend = MusaSDPAMLAPrefillBackend(
        num_heads=num_heads,
        scale=head_dim**-0.5,
        kv_lora_rank=16,
        qk_nope_head_dim=head_dim,
        qk_rope_head_dim=0,
        v_head_dim=v_head_dim,
        vllm_config=None,
    )
    offsets = torch.tensor([0, lens[0], total], dtype=torch.int32)
    backend._prefill_metadata = SimpleNamespace(query_start_loc=offsets)

    out = backend.run_prefill_new_tokens(q, k, v, return_softmax_lse=False)

    ref = torch.empty_like(out)
    for r, length in enumerate(lens):
        start = int(offsets[r])
        end = int(offsets[r + 1])
        scores = torch.einsum("thd,shd->hts", q[start:end], k[start:end])
        scores = scores * backend.scale
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ref[start:end] = torch.einsum("hts,shd->thd", probs, v[start:end])

    assert torch.allclose(out, ref, atol=1e-5)


def test_new_tokens_prefill_matches_cpu_backend_in_bf16():
    from vllm.v1.attention.backends.mla.prefill.cpu_sdpa import (
        CPUSDPAMLAPrefillBackend,
    )

    from vllm_fl.dispatch.backends.vendor.musa.mla_prefill import (
        MusaSDPAMLAPrefillBackend,
    )

    torch.manual_seed(4)
    lens = [7, 4]
    total = sum(lens)
    backend = MusaSDPAMLAPrefillBackend(
        num_heads=2,
        scale=16**-0.5,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=0,
        v_head_dim=8,
        vllm_config=None,
    )
    backend._prefill_metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, lens[0], total], dtype=torch.int32)
    )
    q = torch.randn(total, 2, 16, dtype=torch.bfloat16)
    k = torch.randn(total, 2, 16, dtype=torch.bfloat16)
    v = torch.randn(total, 2, 8, dtype=torch.bfloat16)

    out = backend.run_prefill_new_tokens(q, k, v, return_softmax_lse=False)
    ref = CPUSDPAMLAPrefillBackend.run_prefill_new_tokens(
        backend, q, k, v, return_softmax_lse=False
    )

    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


def test_context_chunk_prefill_returns_lse():
    from vllm.v1.attention.backends.mla.prefill.cpu_sdpa import (
        CPUSDPAMLAPrefillBackend,
    )

    from vllm_fl.dispatch.backends.vendor.musa.mla_prefill import (
        MusaSDPAMLAPrefillBackend,
    )

    torch.manual_seed(1)
    backend = MusaSDPAMLAPrefillBackend(
        num_heads=2,
        scale=8**-0.5,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=4,
        vllm_config=None,
    )
    q = torch.randn(3, 2, 8)
    k = torch.randn(7, 2, 8)
    v = torch.randn(7, 2, 4)
    chunk = SimpleNamespace(
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 7], dtype=torch.int32),
    )

    out, lse = backend.run_prefill_context_chunk(chunk, q, k, v)
    ref_out, ref_lse = CPUSDPAMLAPrefillBackend.run_prefill_context_chunk(
        backend, chunk, q, k, v
    )

    assert torch.allclose(out, ref_out)
    assert torch.allclose(lse, ref_lse)


def test_concat_and_cache_mla_writes_concat_rows():
    from vllm_fl.dispatch.backends.vendor.musa.mla_cache_ops import (
        concat_and_cache_mla,
    )

    torch.manual_seed(2)
    num_tokens, latent, rope, block_size, num_blocks = 4, 16, 4, 8, 3
    kv_cache = torch.zeros(num_blocks, block_size, 1, latent + rope)
    kv_c = torch.randn(num_tokens, latent)
    k_pe = torch.randn(num_tokens, 1, rope)
    slots = torch.tensor([3, 9, 12, 20], dtype=torch.int64)

    concat_and_cache_mla(kv_c, k_pe, kv_cache, slots, "auto", torch.ones(1))

    rows = kv_cache.view(-1, latent + rope)
    for token, slot in enumerate(slots.tolist()):
        assert torch.equal(rows[slot, :latent], kv_c[token])
        assert torch.equal(rows[slot, latent:], k_pe[token].reshape(-1))
    untouched = [i for i in range(rows.shape[0]) if i not in slots.tolist()]
    assert torch.count_nonzero(rows[untouched]) == 0


def test_concat_and_cache_mla_skips_padded_slots():
    from vllm_fl.dispatch.backends.vendor.musa.mla_cache_ops import (
        concat_and_cache_mla,
    )

    torch.manual_seed(3)
    latent, rope = 16, 4
    kv_cache = torch.zeros(2, 8, 1, latent + rope)
    kv_c = torch.randn(3, latent)
    k_pe = torch.randn(3, 1, rope)
    # Padded tokens carry slot -1 and must be skipped, as upstream does.
    slots = torch.tensor([2, -1, 7], dtype=torch.int64)

    concat_and_cache_mla(kv_c, k_pe, kv_cache, slots, "auto", torch.ones(1))

    rows = kv_cache.view(-1, latent + rope)
    assert torch.equal(rows[2, :latent], kv_c[0])
    assert torch.equal(rows[2, latent:], k_pe[0].reshape(-1))
    assert torch.equal(rows[7, :latent], kv_c[2])
    assert torch.equal(rows[7, latent:], k_pe[2].reshape(-1))
    # Slot -1 must not wrap onto the last cache row.
    assert torch.count_nonzero(rows[-1]) == 0
    assert torch.count_nonzero(rows) == 2 * (latent + rope)


def test_concat_and_cache_mla_rejects_quantized_cache():
    from vllm_fl.dispatch.backends.vendor.musa.mla_cache_ops import (
        concat_and_cache_mla,
    )

    kv_cache = torch.zeros(1, 8, 1, 20)
    with pytest.raises(NotImplementedError, match="kv_cache_dtype"):
        concat_and_cache_mla(
            torch.randn(1, 16),
            torch.randn(1, 1, 4),
            kv_cache,
            torch.tensor([0]),
            "fp8",
            torch.ones(1),
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
