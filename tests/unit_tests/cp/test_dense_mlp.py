"""Check replicated dense MLP weights against the unsharded MLP."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_fl.cp.prstyle import _dense_partial, _replicated_dense_mlp


def _silu_and_mul(x):
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]


class _FakeGroup:
    """Single-process stand-in: all_gather returns every rank's TP shard."""

    def __init__(self, rank, gate_up_shards, down_shards):
        self.rank_in_group = rank
        self.world_size = len(gate_up_shards)
        self._shards = {0: gate_up_shards, 1: down_shards}

    def all_gather(self, tensor, dim):
        shards = self._shards[dim]
        assert torch.equal(tensor, shards[self.rank_in_group])
        return torch.cat(shards, dim=dim)


@pytest.mark.parametrize("world,rank", [(2, 0), (2, 1), (4, 3)])
def test_replicated_dense_mlp_matches_unsharded(world, rank):
    torch.manual_seed(0)
    hidden, inter, rows = 16, 8 * world, 5
    gate = torch.randn(inter, hidden, dtype=torch.float64)
    up = torch.randn(inter, hidden, dtype=torch.float64)
    down = torch.randn(hidden, inter, dtype=torch.float64)
    block = inter // world
    # vLLM MergedColumnParallelLinear keeps [gate_r; up_r] per rank.
    gate_up_shards = [torch.cat((gate[r * block:(r + 1) * block],
                                 up[r * block:(r + 1) * block])) for r in range(world)]
    down_shards = [down[:, r * block:(r + 1) * block].contiguous() for r in range(world)]
    mlp = SimpleNamespace(
        gate_up_proj=SimpleNamespace(weight=torch.nn.Parameter(gate_up_shards[rank].clone())),
        down_proj=SimpleNamespace(weight=torch.nn.Parameter(down_shards[rank].clone())),
        act_fn=_silu_and_mul,
    )
    group = _FakeGroup(rank, gate_up_shards, down_shards)
    x = torch.randn(rows, hidden, dtype=torch.float64)

    out = _replicated_dense_mlp(mlp, x, group)

    expected = (F.silu(x @ gate.T) * (x @ up.T)) @ down.T
    torch.testing.assert_close(out, expected)
    # Native TP shards stay intact for decode, now as views of the full weights.
    assert torch.equal(mlp.gate_up_proj.weight, gate_up_shards[rank])
    assert torch.equal(mlp.down_proj.weight, down_shards[rank])
    full_gate_up, full_down, _ = mlp._fl_full_dense
    assert mlp.gate_up_proj.weight.data_ptr() == full_gate_up[rank * 2 * block].data_ptr()
    assert mlp.down_proj.weight.untyped_storage().data_ptr() == full_down.untyped_storage().data_ptr()
    # Weights are gathered once and reused.
    torch.testing.assert_close(_replicated_dense_mlp(mlp, x, group), expected)
    assert mlp._fl_full_dense[0] is full_gate_up


def test_dense_partial_restores_reduce_flag():
    seen = []

    class _Mlp:
        down_proj = SimpleNamespace(reduce_results=True)

        def __call__(self, x):
            seen.append(self.down_proj.reduce_results)
            if x is None:
                raise RuntimeError
            return x

    mlp = _Mlp()
    x = torch.ones(2)
    assert _dense_partial(mlp, x) is x
    with pytest.raises(RuntimeError):
        _dense_partial(mlp, None)
    assert seen == [False, False]
    assert mlp.down_proj.reduce_results is True
