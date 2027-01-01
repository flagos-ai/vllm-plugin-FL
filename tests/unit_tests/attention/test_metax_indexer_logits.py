# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Check native indexer bridges against CPU FP32 logits, including replay."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA"
)


def _scores(q, keys, scales, weights):
    dot = torch.einsum("hd,nd->hn", q.float(), keys.float())
    return (dot.relu() * weights[:, None]).sum(0) * scales


def test_prefill_logits_uses_quantized_inputs_and_row_bounds():
    from vllm_fl.dispatch.backends.vendor.metax.patches import indexer

    torch.manual_seed(317)
    q = torch.randn(3, 32, 128).to(torch.float8_e4m3fn)
    keys = torch.randn(87, 128).to(torch.float8_e4m3fn)
    scales = torch.linspace(0.1, 0.7, 87)
    weights = torch.randn(3, 32)
    starts, ends = torch.tensor([0, 7, 11]), torch.tensor([87, 39, 12])
    actual = indexer.fp8_fp4_mqa_logits(
        (q.cuda(), None),
        (keys.cuda(), scales.cuda()),
        weights.cuda(),
        starts.int().cuda(),
        ends.int().cuda(),
        True,
    ).cpu()
    expected = torch.full((3, 87), -torch.inf)
    for row in range(3):
        lo, hi = starts[row], ends[row]
        expected[row, lo:hi] = _scores(q[row], keys[lo:hi], scales[lo:hi], weights[row])
    torch.testing.assert_close(actual, expected, atol=0.015, rtol=0.002)


@pytest.mark.parametrize("next_n", [1, 2])
@pytest.mark.parametrize("page_size", [32, 64])
def test_paged_logits_replay_reads_changed_queries_lengths_and_pages(next_n, page_size):
    from vllm_fl.dispatch.backends.vendor.metax.patches import indexer

    torch.manual_seed(317)
    keys = torch.randn(5, page_size, 128).to(torch.float8_e4m3fn)
    scales = torch.linspace(0.1, 0.7, 5 * page_size).reshape(5, page_size)
    # Native indexer pages store packed FP8 vectors followed by FP32 scales.
    packed = torch.cat(
        (keys.view(torch.uint8).reshape(5, -1), scales.view(torch.uint8)), dim=1
    ).reshape(5, page_size, 1, 132)
    # Hybrid cache groups can leave a gap after each physical indexer page.
    backing = torch.full(
        (5, page_size * 132 + 64), 123, device="cuda", dtype=torch.uint8
    )
    cache = backing[:, : page_size * 132].view(5, page_size, 1, 132)
    cache.copy_(packed)
    q = torch.empty(2, next_n, 32, 128, device="cuda", dtype=torch.float8_e4m3fn)
    weights = torch.empty(2 * next_n, 32, device="cuda")
    lengths = torch.empty(2, next_n, device="cuda", dtype=torch.int32)
    tables = torch.empty(2, 3, device="cuda", dtype=torch.int32)
    schedule = torch.empty(1, 2, device="cuda", dtype=torch.int32)

    def update(seed):
        g = torch.Generator().manual_seed(seed)
        qc = torch.randn(2, next_n, 32, 128, generator=g).to(torch.float8_e4m3fn)
        wc = torch.randn(2 * next_n, 32, generator=g)
        lc = torch.tensor(
            [[65 + j for j in range(next_n)], [11 + j for j in range(next_n)]]
        )
        tc = (
            torch.tensor([[2, 4, 1], [3, 0, 2]])
            if seed == 318
            else torch.tensor([[1, 0, 4], [4, 2, 0]])
        )
        q.copy_(qc)
        weights.copy_(wc)
        lengths.copy_(lc)
        tables.copy_(tc)
        return qc, wc, lc, tc

    def run():
        return indexer.fp8_fp4_paged_mqa_logits(
            (q, None), cache, weights, lengths, tables, schedule, 3 * page_size, True
        )

    update(317)
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    for seed in (318, 319):
        qc, wc, lc, tc = update(seed)
        output.fill_(torch.nan)
        graph.replay()
        expected = torch.full((2 * next_n, 3 * page_size), -torch.inf)
        for batch in range(2):
            for step in range(next_n):
                n = lc[batch, step].item()
                pages = tc[batch].long()
                row = batch * next_n + step
                expected[row, :n] = _scores(
                    qc[batch, step],
                    keys.float()[pages].reshape(-1, 128)[:n],
                    scales[pages].flatten()[:n],
                    wc[row],
                )
        torch.testing.assert_close(output.cpu(), expected, atol=0.015, rtol=0.002)


def test_paged_logits_rejects_unexpanded_varlen_indices():
    from vllm_fl.dispatch.backends.vendor.metax.patches import indexer

    with pytest.raises(NotImplementedError, match="expanded per-row tables"):
        indexer.fp8_fp4_paged_mqa_logits(
            None, None, None, None, None, None, 0, indices=torch.tensor([0])
        )


def test_indexer_install_rolls_back_when_kernel_registration_fails(monkeypatch):
    from vllm.utils import deep_gemm

    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops import _kernel_utils
    from vllm_fl.dispatch.backends.vendor.metax.patches import indexer

    def original(*args, **kwargs):
        pass

    calls = []

    class FailingLibrary:
        def __init__(self, *args):
            pass

        def impl(self, name, function, key):
            calls.append(name)
            if len(calls) == 2:
                raise RuntimeError("injected kernel registration failure")

        def _destroy(self):
            calls.append("destroyed")

    monkeypatch.setattr(indexer, "_topk_library", None)
    monkeypatch.setattr(torch.library, "Library", FailingLibrary)
    monkeypatch.setattr(
        _kernel_utils, "has_cuda_or_composite_kernel", lambda name: False
    )
    monkeypatch.setattr(deep_gemm, "fp8_fp4_mqa_logits", original)
    monkeypatch.setattr(deep_gemm, "fp8_fp4_paged_mqa_logits", original)
    with pytest.raises(RuntimeError, match="injected kernel"):
        indexer.install()
    assert deep_gemm.fp8_fp4_mqa_logits is original
    assert deep_gemm.fp8_fp4_paged_mqa_logits is original
    assert calls[-1] == "destroyed" and indexer._topk_library is None


@pytest.mark.parametrize("decode", [False, True])
def test_topk_real_entry_replay_writes_new_indices(decode):
    from vllm_fl.dispatch.backends.vendor.metax.patches import indexer

    indexer.install()
    logits = torch.empty(3, 1536, device="cuda")
    starts = torch.zeros(3, dtype=torch.int32, device="cuda")
    ends = torch.empty(3, dtype=torch.int32, device="cuda")
    output = torch.empty(3, 512, dtype=torch.int32, device="cuda")

    def run():
        if decode:
            torch.ops._C.top_k_per_row_decode(
                logits, 1, ends, output, 3, logits.stride(0), 1, 512
            )
        else:
            torch.ops._C.top_k_per_row_prefill(
                logits, starts, ends, output, 3, logits.stride(0), 1, 512
            )

    logits.copy_(torch.arange(1536).expand(3, -1))
    ends.copy_(torch.tensor([1536, 900, 12]))
    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for sign in (-1, 1):
        reference = (torch.arange(1536).float() * sign).expand(3, -1)
        limits = torch.tensor([1300, 511, 21])
        logits.copy_(reference)
        ends.copy_(limits)
        output.fill_(-77)
        graph.replay()
        result = output.cpu()
        for row, length in enumerate(limits):
            count = min(512, length.item())
            wanted = reference[row, :length].topk(count).indices
            actual = result[row][result[row] >= 0].long()
            assert actual.numel() == count
            torch.testing.assert_close(actual.sort().values, wanted.sort().values)
            assert torch.all(result[row][result[row] < 0] == -1)


def test_native_gather_entry_replay_updates_keys_and_scales():
    from vllm_fl.dispatch.backends.vendor.metax.patches import indexer

    indexer.install()
    torch.manual_seed(317)
    keys = torch.randn(5, 32, 128).to(torch.float8_e4m3fn)
    scales = torch.linspace(0.1, 0.7, 160).reshape(5, 32)
    packed = torch.cat(
        (keys.view(torch.uint8).reshape(5, -1), scales.view(torch.uint8)), dim=1
    )
    cache = packed.cuda().reshape(5, 32, 132)
    table = torch.tensor([[2, 4], [0, 1]], device="cuda", dtype=torch.int32)
    cumulative = torch.tensor([0, 33, 44], device="cuda", dtype=torch.int32)
    output = torch.empty(44, 128, device="cuda", dtype=torch.float8_e4m3fn)
    output_scales = torch.empty(44, 4, device="cuda", dtype=torch.uint8)

    def run():
        torch.ops._C_cache_ops.cp_gather_indexer_k_quant_cache(
            cache, output, output_scales, table, cumulative
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for pages in ([[4, 2], [1, 0]], [[2, 3], [4, 1]]):
        table.copy_(torch.tensor(pages))
        output.view(torch.uint8).fill_(127)
        output_scales.fill_(255)
        graph.replay()
        expected_keys = torch.cat(
            [
                keys.view(torch.uint8)[pages[0]].reshape(-1, 128)[:33],
                keys.view(torch.uint8)[pages[1]].reshape(-1, 128)[:11],
            ]
        )
        expected_scales = torch.cat(
            [
                scales[pages[0]].flatten()[:33],
                scales[pages[1]].flatten()[:11],
            ]
        )
        torch.testing.assert_close(
            output.cpu().view(torch.uint8), expected_keys, atol=0, rtol=0
        )
        torch.testing.assert_close(
            output_scales.cpu().view(torch.float32).flatten(),
            expected_scales,
            atol=0,
            rtol=0,
        )
