# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check replica capture rollback and the host agreement preceding graph replay."""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode

from vllm_fl.dispatch.backends.vendor.metax.patches.deepseek_v41 import graph
from vllm_fl.models.deepseek_v41 import node_experts
from vllm_fl.models.deepseek_v41.indexer_entry import IndexerEntryRoute


class Descriptor(NamedTuple):
    num_tokens: int


def branch(name):
    return SimpleNamespace(replay=lambda: name)


@pytest.mark.parametrize(
    "long_entry,peer_yes,available,expected",
    [
        (False, False, True, "short"),
        (False, True, True, "short"),
        (True, False, True, "long"),
        (True, True, False, "long"),
        (True, True, True, "replica"),
    ],
)
def test_every_rank_votes_before_bypassing_inter_node_moe(
    monkeypatch, long_entry, peer_yes, available, expected
):
    ep = SimpleNamespace(world_size=16, cpu_group=object())
    sent = []

    def all_reduce(vote, op, group):
        assert vote.device.type == "cpu" and vote.dtype == torch.int32
        assert op == graph.dist.ReduceOp.SUM and group is ep.cpu_group
        sent.append(vote.item())
        vote.mul_(8).add_(int(peer_yes) * 8)

    monkeypatch.setattr(graph.dist, "all_reduce", all_reduce)
    entry = graph.EntryGraph(
        SimpleNamespace(long=long_entry),
        branch("short"),
        branch("long"),
        ep=ep,
        local_graph=branch("replica") if available else None,
    )
    assert entry.replay() == expected
    assert sent == [int(long_entry and available)]


@pytest.mark.parametrize("failure", [None, "local", "coverage", "descriptors"])
def test_capture_restores_state_and_rejects_partial_graphs(monkeypatch, failure):
    route = IndexerEntryRoute()
    ix = SimpleNamespace(indexer_entry_route=route, compact_decode_tile=0)
    model = SimpleNamespace(modules=lambda: iter([ix]))
    state = SimpleNamespace(indexer_entry_route=route)
    descs = {CUDAGraphMode.FULL: [Descriptor(64), Descriptor(12)]}
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=40))
    )
    manager = SimpleNamespace(
        graphs={},
        _capture_descs=descs,
        vllm_config=cfg,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    manager.release_graphs = manager.graphs.clear
    monkeypatch.setattr(graph, "uses_node_experts", lambda config: config is cfg)
    monkeypatch.setattr(graph, "get_ep_group", lambda: object())
    monkeypatch.setattr(graph, "_ep_agrees", lambda ep, ok: ok)
    calls = []

    @contextmanager
    def local_capture():
        yield {64: set(range(39 if failure == "coverage" else 40))}

    monkeypatch.setattr(node_experts, "local_decode_capture", local_capture)

    def capture(self, model, state):
        tag = "replica" if ix.compact_decode_tile else "long" if route.long else "short"
        calls.append(tag)
        for desc in self._capture_descs[CUDAGraphMode.FULL]:
            if tag == "long" and failure == "descriptors" and desc.num_tokens == 12:
                continue
            self.graphs[desc] = branch(tag)
        if failure == "local" and tag == "replica":
            raise RuntimeError("injected capture failure")

    wrapped = graph._wrap_target_capture(capture)
    if failure:
        with pytest.raises(RuntimeError):
            wrapped(manager, model, state)
        assert not manager.graphs
    else:
        wrapped(manager, model, state)
        route.runtime = True
        assert manager.graphs[Descriptor(64)].replay() == "replica"
        assert manager.graphs[Descriptor(12)].replay() == "long"
        route.runtime = False
        assert manager.graphs[Descriptor(64)].replay() == "short"
    assert calls == (
        ["short", "long"] if failure == "descriptors" else ["short", "long", "replica"]
    )
    assert ix.compact_decode_tile == 0 and route.capture is None
    assert manager._capture_descs is descs
