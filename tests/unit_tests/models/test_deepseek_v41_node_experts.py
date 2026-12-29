# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check expert ownership, weight lifetimes and reduction boundaries."""

import pytest
import torch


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
