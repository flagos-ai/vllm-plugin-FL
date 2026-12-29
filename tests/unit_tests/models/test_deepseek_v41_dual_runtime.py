# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Request cadence and metadata lifetime of the V4.1 dual replica profile."""

from types import SimpleNamespace

import pytest
import torch

from vllm_fl.models.deepseek_v41 import sampling


def source(dtype):
    state = object.__new__(sampling.buffer_utils.UvaBackedTensor)
    state.dtype = dtype
    state.cpu = torch.zeros(4, dtype=dtype)
    state.np = state.cpu.numpy()
    state.pool = SimpleNamespace(copy_to_gpu=lambda x: torch.from_numpy(x.copy()))
    return state


def test_sampler_updates_only_the_active_prefix(monkeypatch):
    monkeypatch.setattr(sampling.buffer_utils, "is_uva_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "MetaX C550")
    temp, seeds, top_k = source(torch.float32), source(torch.int64), object()
    state = SimpleNamespace(temperature=temp, seeds=seeds, top_k=top_k)
    sampling.stage_sampling_metadata(state)
    first = state.temperature
    sampling.stage_sampling_metadata(state)
    assert state.temperature is first and state.top_k is top_k
    for original, current in [(temp, state.temperature), (seeds, state.seeds)]:
        assert current.cpu is original.cpu and current.np is original.np
        assert current.pool is original.pool
        old = current.gpu
        original.np[:2] = [3, 7]
        assert current.copy_to_uva(2).tolist() == [3, 7]
        assert old.tolist() == [0, 0, 0, 0]
        assert current.copy_to_uva(0).numel() == 0


def test_sampler_preflights_both_fields_before_mutation(monkeypatch):
    monkeypatch.setattr(sampling.buffer_utils, "is_uva_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "MetaX C550")
    temp = source(torch.float32)
    state = SimpleNamespace(temperature=temp, seeds=object())
    with pytest.raises(RuntimeError, match="native UVA"):
        sampling.stage_sampling_metadata(state)
    assert state.temperature is temp


def test_no_uva_keeps_native_sampler(monkeypatch):
    monkeypatch.setattr(sampling.buffer_utils, "is_uva_available", lambda: False)
    state = SimpleNamespace(temperature=object(), seeds=object())
    before = vars(state).copy()
    sampling.stage_sampling_metadata(state)
    assert vars(state) == before
