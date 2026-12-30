# Copyright (c) 2026 BAAI. All rights reserved.
"""Unit tests for the batched routed-expert weight loader."""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches.moe_weight_batch import (
    _batched_load_weights,
    _StagingParam,
)


class _FakeParam:
    def __init__(self, data, loader):
        self.data = data
        self._weight_loader = loader

    @property
    def weight_loader(self):
        return self._weight_loader

    @weight_loader.setter
    def weight_loader(self, value):
        self._weight_loader = value

    @property
    def device(self):
        return self.data.device

    @property
    def dtype(self):
        return self.data.dtype


class _FakeMoe(torch.nn.Module):
    def __init__(self, params):
        super().__init__()
        self.layer_name = "fake.layer"
        self._params = params

    def named_parameters(self, recurse=False):
        return iter(self._params)


def _per_expert_loader(
    param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
):
    param.data[expert_id].copy_(loaded_weight)
    return True if return_success else None


def _make_moe(num_experts=4, width=3, device="cpu"):
    weight = torch.zeros(num_experts, width, dtype=torch.float32, device=device)
    param = _FakeParam(weight, _per_expert_loader)
    moe = _FakeMoe([("w13_weight", param)])
    return moe, param


def _weights(num_experts=4, width=3):
    for eid in range(num_experts):
        yield (f"experts.{eid}", torch.full((width,), float(eid + 1)))


def _drive(param, original):
    def wrapped(moe, weights):
        for name, tensor in weights:
            param.weight_loader(
                param=param,
                loaded_weight=tensor,
                weight_name=name,
                shard_id="w1",
                expert_id=int(name.rsplit(".", 1)[-1]),
                return_success=True,
            )
        return set()

    return wrapped


EXPECTED = torch.tensor([[1.0] * 3, [2.0] * 3, [3.0] * 3, [4.0] * 3])


def test_batched_loader_stages_then_copies_once():
    moe, param = _make_moe()
    seen = []

    def loader(
        param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
    ):
        seen.append(isinstance(param, _StagingParam))
        return _per_expert_loader(
            param, loaded_weight, weight_name, shard_id, expert_id, return_success
        )

    param.weight_loader = loader

    def counting_wrapped(moe_, weights):
        for name, tensor in weights:
            param.weight_loader(
                param=param,
                loaded_weight=tensor,
                weight_name=name,
                shard_id="w1",
                expert_id=int(name.rsplit(".", 1)[-1]),
                return_success=True,
            )
        return set()

    assert _batched_load_weights(moe, _weights(), counting_wrapped) == []
    assert torch.equal(param.data, EXPECTED)
    # Every per-expert write went to the staging proxy.
    assert seen == [True, True, True, True]


def test_batched_loader_propagates_first_staging_failure():
    moe, param = _make_moe()
    original = param.weight_loader
    seen = []

    def loader(
        param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
    ):
        if isinstance(param, _StagingParam):
            raise RuntimeError("staging unsupported")
        seen.append(expert_id)
        return _per_expert_loader(
            param, loaded_weight, weight_name, shard_id, expert_id, return_success
        )

    param.weight_loader = loader
    # The first failure surfaces instead of being replayed through a second,
    # differently shaped run, and the original weight loaders are restored.
    with pytest.raises(RuntimeError, match="staging unsupported"):
        _batched_load_weights(moe, _weights(), _drive(param, None))
    assert param.weight_loader is loader
    assert seen == []
    assert original is not loader


def test_batched_loader_preserves_unwritten_slices():
    # A batch that loads a subset of experts must not overwrite the experts
    # and padding it did not touch (the commit copies the whole parameter).
    moe, param = _make_moe()
    param.data.fill_(9.0)
    subset = list(_weights())[:2]
    assert _batched_load_weights(moe, subset, _drive(param, None)) == []
    assert torch.equal(param.data[0], torch.ones(3))
    assert torch.equal(param.data[1], torch.full((3,), 2.0))
    assert torch.equal(param.data[2], torch.full((3,), 9.0))
    assert torch.equal(param.data[3], torch.full((3,), 9.0))
