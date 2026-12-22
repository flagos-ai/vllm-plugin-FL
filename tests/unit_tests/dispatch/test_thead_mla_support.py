# Copyright (c) 2026 BAAI. All rights reserved.

"""PPU MLA support pieces that an empty vLLM build does not provide.

Two gaps are covered here: the ``concat_and_cache_mla`` kernel that normally
lives in ``vllm._C``, and the MLA prefill backend that the platform selector
skips because ``vllm.vllm_flash_attn`` is CUDA-only. These are contract and
validation checks; the kernels themselves run on PPU hardware.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="vLLM required for the MLA interfaces")
pytest.importorskip(
    "vllm.v1.attention.backends.mla.prefill.base",
    reason="vLLM 0.32 split MLA prefill backend",
)
# ``impl/__init__.py`` imports the FA3 attention module, which needs the PPU
# wheel. Skip on every other vendor so a shared unit run does not fail at
# collection time.
pytest.importorskip("flash_attn_3", reason="PPU FA3 wheel required")

import torch  # noqa: E402

from vllm_fl.dispatch.backends.vendor.thead.impl.mla_prefill import (  # noqa: E402
    TheadMLAPrefillBackend,
)


def _make_prefill_backend(
    *, qk_head_dim: int = 576, v_head_dim: int = 128
) -> tuple[TheadMLAPrefillBackend, dict]:
    """Build a backend without importing the flash_attn_3 wheel."""
    backend = object.__new__(TheadMLAPrefillBackend)
    backend.num_heads = 8
    backend.scale = 0.125
    backend.kv_lora_rank = 512
    backend.qk_nope_head_dim = qk_head_dim - 64
    backend.qk_rope_head_dim = 64
    backend.v_head_dim = v_head_dim
    backend.vllm_config = None
    backend._qk_head_dim = qk_head_dim
    backend._requires_v_padding = v_head_dim != qk_head_dim

    calls: dict = {}

    def fake_varlen(q, k, v, **kwargs):
        calls["q_shape"] = tuple(q.shape)
        calls["v_shape"] = tuple(v.shape)
        calls["kwargs"] = kwargs
        out = torch.zeros(
            q.shape[0], q.shape[1], v.shape[-1], dtype=q.dtype, device=q.device
        )
        if kwargs.get("return_softmax_lse"):
            return out, torch.zeros(
                q.shape[0], q.shape[1], dtype=q.dtype, device=q.device
            )
        return out

    backend._varlen = fake_varlen
    return backend, calls


def test_prefill_supports_deepseek_mla_dimensions():
    from vllm.v1.attention.backends.mla.prefill.base import MLADimensions

    assert TheadMLAPrefillBackend.supports_mla_dimensions(
        MLADimensions(qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)
    )


def test_prefill_pads_value_to_qk_head_dim():
    backend, calls = _make_prefill_backend()
    backend._prefill_metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        max_query_len=4,
    )
    q = torch.zeros(4, 8, 576)
    k = torch.zeros(4, 8, 576)
    v = torch.zeros(4, 8, 128)

    out = backend.run_prefill_new_tokens(q=q, k=k, v=v, return_softmax_lse=False)

    assert calls["v_shape"] == (4, 8, 576)
    assert tuple(out.shape) == (4, 8, 128)
    # Upstream allocates the accumulating context buffer with a dense
    # v_head_dim layout; merged prefix/suffix outputs must match its stride.
    assert out.is_contiguous()
    assert out.stride(1) == 128


def test_prefill_new_tokens_is_causal():
    backend, calls = _make_prefill_backend()
    backend._prefill_metadata = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        max_query_len=2,
    )
    backend.run_prefill_new_tokens(
        q=torch.zeros(2, 8, 576),
        k=torch.zeros(2, 8, 576),
        v=torch.zeros(2, 8, 128),
        return_softmax_lse=False,
    )
    assert calls["kwargs"]["causal"] is True


def test_prefill_context_chunk_is_non_causal_and_returns_lse():
    backend, calls = _make_prefill_backend()
    chunk = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 6], dtype=torch.int32),
        max_query_len=2,
        max_seq_len=6,
    )

    out, lse = backend.run_prefill_context_chunk(
        chunk,
        q=torch.zeros(2, 8, 576),
        k=torch.zeros(6, 8, 576),
        v=torch.zeros(6, 8, 128),
    )

    assert calls["kwargs"]["causal"] is False
    assert calls["kwargs"]["return_softmax_lse"] is True
    assert tuple(out.shape) == (2, 8, 128)
    assert tuple(lse.shape) == (2, 8)
    assert out.is_contiguous()
    assert out.stride(1) == 128


def test_two_context_chunks_merge_with_dense_head_stride():
    """A continuation chunk must not preserve the padded 192-wide FA stride."""
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states

    if not torch.cuda.is_available():
        pytest.skip("merge_attn_states Triton kernel needs accelerator tensors")
    device = torch.device("cuda")
    backend, _ = _make_prefill_backend()
    chunk = SimpleNamespace(
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        cu_seq_lens=torch.tensor([0, 6], dtype=torch.int32),
        max_query_len=2,
        max_seq_len=6,
    )
    q = torch.zeros(2, 8, 576, device=device)
    k = torch.zeros(6, 8, 576, device=device)
    v = torch.zeros(6, 8, 128, device=device)

    first, _ = backend.run_prefill_context_chunk(chunk, q, k, v)
    second, _ = backend.run_prefill_context_chunk(chunk, q, k, v)
    assert first.stride(1) == 128
    assert second.stride(1) == 128

    output = torch.empty(2, 8, 128, device=device)
    output_lse = torch.empty(8, 2, device=device)
    lse = torch.zeros(8, 2, device=device)
    merge_attn_states(
        output=output,
        prefix_output=first,
        prefix_lse=lse,
        suffix_output=second,
        suffix_lse=lse,
        output_lse=output_lse,
    )
    assert output.stride(1) == 128


def test_mla_cache_rejects_quantized_dtype():
    from vllm_fl.dispatch.backends.vendor.thead.impl.mla_cache import (
        concat_and_cache_mla_thead,
    )

    with pytest.raises(NotImplementedError, match="cache dtype"):
        concat_and_cache_mla_thead(
            torch.zeros(1, 512),
            torch.zeros(1, 64),
            torch.zeros(1, 16, 576, dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.int64),
            "fp8",
            torch.ones(1),
        )


def test_mla_cache_allows_padded_input_rows(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.thead.impl import mla_cache

    calls = []

    def fake_writer(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale):
        calls.append(
            (
                tuple(kv_c.shape),
                tuple(k_pe.shape),
                slot_mapping.tolist(),
                kv_cache_dtype,
            )
        )

    monkeypatch.setattr(mla_cache, "_load_concat_and_cache_mla", lambda: fake_writer)
    kv_c = torch.zeros(3, 512, dtype=torch.bfloat16)
    k_pe = torch.zeros(3, 1, 64, dtype=torch.bfloat16)
    slots = torch.tensor([4, -1], dtype=torch.int64)
    mla_cache.concat_and_cache_mla_thead(
        kv_c,
        k_pe,
        torch.zeros(1, 16, 576, dtype=torch.bfloat16),
        slots,
        "bf16",
        torch.ones(1),
    )
    assert calls == [((3, 512), (3, 64), [4, -1], "auto")]


def test_mla_cache_rejects_fewer_rows_than_slots():
    from vllm_fl.dispatch.backends.vendor.thead.impl.mla_cache import (
        concat_and_cache_mla_thead,
    )

    with pytest.raises(ValueError, match="rows must cover"):
        concat_and_cache_mla_thead(
            torch.zeros(1, 512, dtype=torch.bfloat16),
            torch.zeros(1, 64, dtype=torch.bfloat16),
            torch.zeros(1, 16, 576, dtype=torch.bfloat16),
            torch.zeros(2, dtype=torch.int64),
            "auto",
            torch.ones(1),
        )


def test_mla_cache_requires_matching_head_size():
    from vllm_fl.dispatch.backends.vendor.thead.impl.mla_cache import (
        concat_and_cache_mla_thead,
    )

    with pytest.raises(ValueError, match="head size"):
        concat_and_cache_mla_thead(
            torch.zeros(1, 512),
            torch.zeros(1, 64),
            torch.zeros(1, 16, 512, dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.int64),
            "auto",
            torch.ones(1),
        )


def _gather_inputs(
    seq_lens: list[int],
    *,
    starts: list[int] | None = None,
    block_size: int = 16,
    head_dim: int = 576,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = len(seq_lens)
    starts_t = (
        torch.tensor(starts, dtype=torch.int32, device=device)
        if starts is not None
        else None
    )
    required_blocks = max(
        (s + (starts[i] if starts is not None else 0) + block_size - 1) // block_size
        for i, s in enumerate(seq_lens)
    )
    num_blocks = required_blocks + 8
    cache = (
        torch.arange(
            num_blocks * block_size * head_dim, dtype=torch.float32, device=device
        )
        .reshape(num_blocks, block_size, head_dim)
        .to(dtype)
    )
    cu_seq_lens = torch.tensor(
        [0, *torch.tensor(seq_lens, dtype=torch.int32).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    token_to_seq = torch.repeat_interleave(
        torch.arange(batch, dtype=torch.int32, device=device),
        torch.tensor(seq_lens, dtype=torch.int32, device=device),
    )
    block_table = (
        torch.stack(
            [
                torch.randperm(num_blocks, generator=torch.Generator().manual_seed(i))[
                    :required_blocks
                ]
                for i in range(batch)
            ]
        )
        .to(torch.int32)
        .to(device)
    )
    return cache, cu_seq_lens, token_to_seq, block_table, starts_t


def _expected_gather(
    cache: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    block_table: torch.Tensor,
    starts: torch.Tensor | None,
) -> torch.Tensor:
    num_tokens = token_to_seq.numel()
    token_idx = torch.arange(num_tokens, dtype=torch.long, device=cache.device)
    req = token_to_seq.to(torch.long)
    source_token = token_idx - cu_seq_lens.to(torch.long)[req]
    if starts is not None:
        source_token = source_token + starts.to(torch.long)[req]
    block_size = cache.shape[1]
    physical = block_table.to(torch.long)[req, source_token // block_size]
    return cache[physical, source_token % block_size]


def test_gather_reads_prefix_context_with_seq_starts():
    from vllm_fl.dispatch.backends.vendor.thead.impl.mla_cache import (
        gather_and_maybe_dequant_cache_thead,
    )

    seq_lens = [20, 10, 16]
    starts = [3, 17, 5]
    cache, cu_seq_lens, token_to_seq, block_table, starts_t = _gather_inputs(
        seq_lens, starts=starts
    )
    num_tokens = token_to_seq.numel()
    dst = torch.zeros(
        num_tokens + 3, cache.shape[-1], dtype=cache.dtype, device=cache.device
    )
    gather_and_maybe_dequant_cache_thead(
        cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        num_tokens,
        "auto",
        torch.ones(1, dtype=torch.float32),
        starts_t,
    )
    expected = _expected_gather(cache, cu_seq_lens, token_to_seq, block_table, starts_t)
    torch.testing.assert_close(dst[:num_tokens], expected, rtol=0, atol=0)
    assert torch.count_nonzero(dst[num_tokens:]) == 0


def test_gather_long_chunked_prefill_request():
    """A request beyond a 32K prefill token budget gathers every row."""
    from vllm_fl.dispatch.backends.vendor.thead.impl.mla_cache import (
        gather_and_maybe_dequant_cache_thead,
    )

    seq_lens = [33_000]
    cache, cu_seq_lens, token_to_seq, block_table, _ = _gather_inputs(
        seq_lens, block_size=64, head_dim=64, dtype=torch.bfloat16
    )
    num_tokens = token_to_seq.numel()
    dst = torch.empty(
        num_tokens, cache.shape[-1], dtype=cache.dtype, device=cache.device
    )
    gather_and_maybe_dequant_cache_thead(
        cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        num_tokens,
        "bf16",
        torch.ones(1, dtype=torch.float32),
        None,
    )
    expected = _expected_gather(cache, cu_seq_lens, token_to_seq, block_table, None)
    torch.testing.assert_close(dst, expected, rtol=0, atol=0)


def test_gather_rejects_quantized_cache_dtype():
    from vllm_fl.dispatch.backends.vendor.thead.impl.mla_cache import (
        gather_and_maybe_dequant_cache_thead,
    )

    cache, cu_seq_lens, token_to_seq, block_table, _ = _gather_inputs([4])
    with pytest.raises(NotImplementedError, match="cache dtype"):
        gather_and_maybe_dequant_cache_thead(
            cache,
            torch.zeros(4, cache.shape[-1], dtype=cache.dtype, device=cache.device),
            block_table,
            cu_seq_lens,
            token_to_seq,
            4,
            "fp8",
            torch.ones(1),
            None,
        )


def test_register_mla_cache_ops_preserves_native_dispatch_kernel(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.thead.impl import mla_cache

    events = []

    class FakeLibrary:
        def __init__(self, namespace, kind):
            events.append(("library", namespace, kind))

        def define(self, schema):
            events.append(("define", schema.split("(")[0]))

        def impl(self, name, fn, key):
            events.append(("impl", name, fn.__name__, key))

    def native_concat_kernel(qualified_name, key):
        return key == "CUDA" and qualified_name.endswith("concat_and_cache_mla")

    monkeypatch.setattr(mla_cache, "_STATE", {"library": None, "registered": False})
    monkeypatch.setattr(mla_cache.torch.library, "Library", FakeLibrary)
    monkeypatch.setattr(
        mla_cache.torch._C,
        "_dispatch_has_kernel_for_dispatch_key",
        native_concat_kernel,
    )
    mla_cache.register_mla_cache_ops()
    impls = [e for e in events if e[0] == "impl"]
    assert [e[1] for e in impls] == ["gather_and_maybe_dequant_cache"]
    assert impls[0][2] == "gather_and_maybe_dequant_cache_thead"
    assert impls[0][3] == "CUDA"


def test_register_mla_cache_ops_binds_both_when_empty(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.thead.impl import mla_cache

    events = []

    class FakeLibrary:
        def __init__(self, namespace, kind):
            pass

        def define(self, schema):
            events.append(("define", schema.split("(")[0]))

        def impl(self, name, fn, key):
            events.append(("impl", name, fn.__name__, key))

    monkeypatch.setattr(mla_cache, "_STATE", {"library": None, "registered": False})
    monkeypatch.setattr(mla_cache.torch.library, "Library", FakeLibrary)
    monkeypatch.setattr(
        mla_cache.torch._C,
        "_dispatch_has_kernel_for_dispatch_key",
        lambda qualified_name, key: False,
    )
    mla_cache.register_mla_cache_ops()
    impls = [e for e in events if e[0] == "impl"]
    assert [e[1] for e in impls] == [
        "concat_and_cache_mla",
        "gather_and_maybe_dequant_cache",
    ]
    assert all(e[3] == "CUDA" for e in impls)
