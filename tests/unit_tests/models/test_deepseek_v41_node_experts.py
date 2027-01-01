# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check expert ownership, weight lifetimes and reduction boundaries."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_fl.models.deepseek_v41 import node_experts as node

PLAN = Path(__file__).resolve().parents[3] / "examples/deepseek_v41/node-plan.json"
PAIR = [2, 7, 3, 4, 5, 1, 0, 6]


def test_each_node_covers_every_expert_and_restores_decode_owners():
    pairs = json.loads(PLAN.read_text())["pairs"]
    assert len(pairs) == 40
    for pairing in pairs:
        for base in (0, 8):
            owners = {}
            for rank in range(base, base + 8):
                a, b, source = node._placement(pairing, rank)
                assert base + source in range(base, base + 8)
                peer = node._placement(pairing, base + source)
                assert peer[1 if base == 0 else 0] == (rank + 8) % 16
                lookup = node._decode_map(a, b)
                for expert, local in enumerate(lookup):
                    if local < 0:
                        continue
                    assert expert not in owners
                    assert local == expert % 24 + (24 if expert >= 192 else 0)
                    owners[expert] = rank
                assert owners[24 * rank] == rank
            assert set(owners) == set(range(384))


@pytest.mark.parametrize(
    "bad", [PAIR[:-1], [0] * 8, [False, *range(1, 8)], [*range(1, 9)]]
)
def test_reject_invalid_pairings(bad):
    with pytest.raises(ValueError, match="permutation"):
        node._placement(bad, 0)


@pytest.fixture
def make_bank(monkeypatch):
    monkeypatch.setattr(node, "resolve_op", lambda name: pytest.fail if name else None)
    return lambda rank: node.Mirror(PAIR, 17, rank)


@pytest.mark.parametrize("rank", [0, 7, 8, 15])
def test_bind_processed_preserves_packed_bytes_and_native_views(
    monkeypatch, make_bank, rank
):
    ep = SimpleNamespace(
        ranks=list(range(16)), cpu_group=object(), barrier=lambda: None
    )
    monkeypatch.setattr(node, "get_ep_group", lambda: ep)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    bank = make_bank(rank)
    layer = torch.nn.Module()
    original = {}
    for index, name in enumerate(node._TENSORS):
        dtype = torch.float32 if name.endswith("scale") else torch.int32
        value = (torch.arange(48, dtype=dtype) + index * 48).reshape(24, 1, 2)
        original[name] = value.clone()
        layer.register_parameter(name, torch.nn.Parameter(value, requires_grad=False))
    calls = []

    def exchange(group, peer, src, dest):
        assert group is ep.cpu_group
        calls.append(peer)
        dest.copy_(src + 1000)

    monkeypatch.setattr(node, "_exchange_shard", exchange)
    bank.bind_processed(layer)
    bank.bind_processed(layer)
    peer = 8 + PAIR[rank] if rank < 8 else PAIR.index(rank - 8)
    assert calls == [peer] * 4
    for name, value in original.items():
        first, second = getattr(bank, "full_" + name).chunk(2)
        native, replica = (first, second) if rank < 8 else (second, first)
        assert getattr(layer, name).data_ptr() == native.data_ptr()
        assert torch.equal(native, value) and torch.equal(replica, value + 1000)


def test_decode_scope_is_reset_even_on_failure(make_bank):
    runner = SimpleNamespace(routed_experts=SimpleNamespace(node_experts=make_bank(2)))
    with (
        pytest.raises(RuntimeError, match="capture failed"),
        node.local_decode_capture() as seen,
    ):
        assert seen == {}
        assert all(node.use_local_decode(runner, n) for n in (32, 40, 48, 56, 64))
        assert not node.use_local_decode(runner, 24)
        assert not node.use_local_decode(SimpleNamespace(routed_experts=object()), 32)
        raise RuntimeError("capture failed")
    assert not node.use_local_decode(runner, 64)


def test_warm_fence_only_applies_to_the_same_full_batch_stage(monkeypatch, make_bank):
    events = []
    bank = make_bank(3)
    tp = SimpleNamespace(barrier=lambda: events.append("tp"))
    stream = SimpleNamespace(synchronize=lambda: events.append("stream"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    for rows in (8192, 8192, 8191, 8191):
        bank._ready(tp, "input", rows)
    bank._ready(tp, "output", 8192)
    assert events == ["stream", "tp"] * 4


@pytest.mark.parametrize("rank", [0, 15])
def test_decode_keeps_the_peer_bf16_contribution_for_outer_tp_sum(
    monkeypatch, make_bank, rank
):
    bank = make_bank(rank)
    q = torch.zeros(32, 2, dtype=torch.int8)
    partials = torch.empty(32, 2, 2, dtype=torch.bfloat16)
    partials[:, 0] = 4
    partials[:, 1] = 5

    def dense(*args, **kwargs):
        assert kwargs["return_group_partials"]
        return partials

    bank.dense = dense

    def gather(x, dim):
        assert torch.all(x == (5 if rank < 8 else 4)) and dim == 0
        return torch.cat([torch.full_like(x, t) for t in range(8)])

    monkeypatch.setattr(
        node, "get_tp_group", lambda: SimpleNamespace(all_gather=gather)
    )
    out = bank.decode(SimpleNamespace(swiglu_limit=10), q, None, None, None)
    expected = 4 + PAIR.index(rank) if rank < 8 else 5 + PAIR[rank - 8]
    assert torch.equal(out, torch.full_like(q, expected, dtype=torch.bfloat16))


def test_partial_prefill_packet_roundtrip_preserves_types_and_rows(
    monkeypatch, make_bank
):
    bank = make_bank(0)
    monkeypatch.setattr(bank, "_ready", lambda *args: None)
    calls = []

    def gather(x, dim):
        calls.append(x.dtype)
        return torch.cat([x] * 8, dim=dim)

    q = torch.tensor([[1, -1], [2, -3]], dtype=torch.int8)
    scale = torch.tensor([[0.25], [2.0]])
    ids = torch.tensor([[2, 9], [-1, 17]], dtype=torch.int64)
    weights = torch.tensor([[0.7, 0.3], [0.0, 1.0]])
    got = bank._gather(SimpleNamespace(all_gather=gather), q, scale, ids, weights)
    assert calls == [torch.int8, torch.uint8]
    for value, source in zip(got, (q, scale, ids.int(), weights)):
        torch.testing.assert_close(value, source.repeat(8, 1), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="device routing metadata")
@pytest.mark.parametrize("rows", [1, 87, 8192])
def test_route_histogram_keeps_padding_and_owner_groups_distinct(rows):
    raw = torch.arange(rows * 6, dtype=torch.int32).reshape(rows, 6) % 384
    raw[::7, 0] = -1
    raw[::3, 1] = 84
    local, counts = node._local_routes(raw.cuda(), 3, 15)
    owned = [*range(72, 96), *range(360, 384)]
    expected = torch.full_like(raw, -1)
    for slot, expert in enumerate(owned):
        expected[raw == expert] = slot
    assert torch.equal(local.cpu(), expected)
    assert counts == [int((raw == expert).sum()) for expert in owned]


def test_shared_expert_loading_retains_tp_quantization_groups(monkeypatch):
    from vllm_fl.models.deepseek_v41 import local_shared_expert as shared

    monkeypatch.setattr(shared, "resolve_op", lambda _: pytest.fail)
    replica = shared.LocalSharedExpert(5120, 2304, "cpu")
    for name, value in (("w1", 2), ("w3", 3)):
        weight = torch.full((2304, 5120), value, dtype=torch.int8)
        replica.load_part(name, "weight", weight)
        replica.load_part(name, "weight_scale", torch.full((2304, 1), float(value)))
    assert (replica.up_weight[:, :2304] == 2).all()
    assert (replica.up_weight[:, 2304:] == 3).all()
    assert replica.up_scale.tolist() == [2.0] * 2304 + [3.0] * 2304
    weight = torch.arange(8, dtype=torch.int8).repeat_interleave(288).expand(5120, -1)
    replica.load_part("down_proj", "weight", weight)
    replica.load_part("down_proj", "weight_scale", torch.ones(5120, 1))
    for rank, group in enumerate(replica.down_groups):
        assert torch.all(group == rank)
    assert len(replica.loaded) == 6
    with pytest.raises(ValueError, match="duplicate"):
        replica.load_part("w2", "weight", weight)
