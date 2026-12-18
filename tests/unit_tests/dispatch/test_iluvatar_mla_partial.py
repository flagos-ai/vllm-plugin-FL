import pytest
import torch


@pytest.fixture
def iluvatar_platform():
    if not torch.cuda.is_available():
        pytest.skip("Requires accelerator")
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", None) != "iluvatar":
        pytest.skip("Requires Iluvatar accelerator")

    from vllm_fl.dispatch.backends.vendor.iluvatar.impl.mla_prefill import (
        attention_partial,
    )

    return attention_partial


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_partial_matches_cpu_reference(dtype, causal, strided, iluvatar_platform):
    attention_partial = iluvatar_platform
    torch.manual_seed(42)
    width = 2 if strided else 1
    query = torch.randn(13, 2, 192 * width, device="cuda", dtype=dtype)[..., ::width]
    key = torch.randn(31, 2, 192 * width, device="cuda", dtype=dtype)[..., ::width]
    value = torch.randn(31, 2, 128 * width, device="cuda", dtype=dtype)[..., ::width]
    query_starts = torch.tensor([0, 5, 13], device="cuda", dtype=torch.int32)
    key_starts = torch.tensor([0, 12, 31], device="cuda", dtype=torch.int32)
    scale = 192**-0.5
    output, lse = attention_partial(
        query, key, value, query_starts, key_starts, 8, scale, causal
    )
    assert output.dtype == lse.dtype == torch.float32
    assert output.is_contiguous()
    for query_start, query_end, key_start, key_end in ((0, 5, 0, 12), (5, 13, 12, 31)):
        current_query = query[query_start:query_end].cpu().float().transpose(0, 1)
        current_key = key[key_start:key_end].cpu().float().transpose(0, 1)
        current_value = value[key_start:key_end].cpu().float().transpose(0, 1)
        scores = current_query @ current_key.transpose(-1, -2) * scale
        if causal:
            mask = torch.arange(key_end - key_start)[None, :] > (
                torch.arange(query_end - query_start)[:, None]
                + key_end
                - key_start
                - query_end
                + query_start
            )
            scores.masked_fill_(mask, float("-inf"))
        reference = (scores.softmax(-1) @ current_value).transpose(0, 1)
        torch.testing.assert_close(
            output[query_start:query_end].cpu(), reference, atol=2e-6, rtol=2e-5
        )
        torch.testing.assert_close(
            lse[:, query_start:query_end].cpu(),
            scores.logsumexp(-1),
            atol=2e-6,
            rtol=2e-5,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
def test_partial_empty_context(iluvatar_platform):
    attention_partial = iluvatar_platform
    query = torch.randn(3, 2, 192, device="cuda", dtype=torch.bfloat16)
    key = torch.empty(0, 2, 192, device="cuda", dtype=torch.bfloat16)
    value = torch.empty(0, 2, 128, device="cuda", dtype=torch.bfloat16)
    query_starts = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
    key_starts = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    output, lse = attention_partial(
        query, key, value, query_starts, key_starts, 3, 192**-0.5, False
    )
    torch.testing.assert_close(output, torch.zeros_like(output), atol=0, rtol=0)
    assert torch.isneginf(lse).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires accelerator")
def test_partial_empty_queries(iluvatar_platform):
    attention_partial = iluvatar_platform
    query = torch.empty(0, 2, 192, device="cuda", dtype=torch.bfloat16)
    key = torch.empty_like(query)
    value = torch.empty(0, 2, 128, device="cuda", dtype=torch.bfloat16)
    starts = torch.tensor([0, 0], device="cuda", dtype=torch.int32)
    output, lse = attention_partial(
        query, key, value, starts, starts, 0, 192**-0.5, False
    )
    assert output.shape == (0, 2, 128)
    assert lse.shape == (2, 0)


@pytest.mark.parametrize(
    "vendor,available,should_skip",
    [
        ("kunlunxin", True, True),
        ("nvidia", True, True),
        (None, True, True),
        ("iluvatar", False, True),
        ("iluvatar", True, False),
    ],
)
def test_partial_platform_guard(monkeypatch, vendor, available, should_skip):
    import sys
    from types import SimpleNamespace

    # Exercise the guard without depending on the host accelerator or loading
    # the vendor kernel. The sentinel proves the supported branch is preserved.
    kernel = object()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms",
        SimpleNamespace(current_platform=SimpleNamespace(vendor_name=vendor)),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.dispatch.backends.vendor.iluvatar.impl.mla_prefill",
        SimpleNamespace(attention_partial=kernel),
    )
    if should_skip:
        with pytest.raises(pytest.skip.Exception):
            iluvatar_platform.__wrapped__()
    else:
        assert iluvatar_platform.__wrapped__() is kernel
