# SPDX-License-Identifier: Apache-2.0
"""Ascend integration tests for the DeepSeek V4 cache and sparse indexer."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_fl.dispatch import OpManager, resolve_op


def test_index_topk_isolates_requests():
    pack = resolve_op("deepseek_v4_pack_index_key")
    select = resolve_op("deepseek_v4_index_topk")
    # Two disjoint sets of ten pages, in reverse physical order. Only one
    # coordinate contributes, so higher amplitudes always win after rotation.
    keys = torch.zeros((2, 640, 128), dtype=torch.bfloat16)
    keys[:, :, 0] = 1
    keys[0, :512, 0] = 4
    keys[1, 128:, 0] = 4
    pages = pack(keys.flatten(0, 1).npu()).view(20, 64, 132)
    assert pages.dtype == torch.uint8
    query = torch.zeros((2, 64, 128), dtype=torch.bfloat16)
    query[:, :, 0] = 1
    table = torch.arange(19, -1, -1, dtype=torch.int32).view(2, 10)
    result = select(
        query.npu(),
        pages.flip(0),
        torch.ones((2, 64), device="npu"),
        torch.tensor([640, 640], device="npu", dtype=torch.int32),
        table.npu(),
        512,
    )
    assert result.cpu().sort().values.tolist() == [
        list(range(512)),
        list(range(128, 640)),
    ]
    with pytest.raises(ValueError, match="packed rows"):
        select(None, pages[:, :, :-1], None, None, None, 512)


def test_paged_scatter_replay(monkeypatch):
    # Other suites may initialize the shared registry with FlagGems disabled.
    # Register the example's operators locally without changing that registry.
    monkeypatch.setenv("USE_FLAGGEMS", "1")
    monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST", raising=False)
    monkeypatch.setenv("VLLM_FL_FLAGOS_WHITELIST", "sigmoid,paged_scatter_triton")
    scatter = OpManager().resolve("paged_scatter_triton")
    backing = torch.full((2, 64, 264), 9, device="npu", dtype=torch.uint8)
    cache = backing[:, :, :132]
    slots = torch.tensor([0, -1], device="npu", dtype=torch.long)
    rows = torch.ones((2, 132), device="npu", dtype=torch.uint8)
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        assert scatter(cache, slots, rows, 64)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        assert scatter(cache, slots, rows, 64)
    torch.npu.synchronize()
    backing.fill_(7)
    rows.fill_(239)
    slots.copy_(torch.tensor([-1, 65], device="npu"))
    graph.replay()
    torch.npu.synchronize()
    expected = torch.full((2, 64, 264), 7, dtype=torch.uint8)
    expected[1, 1, :132] = 239
    assert torch.equal(backing.cpu(), expected)
