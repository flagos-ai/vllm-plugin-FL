# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Request cadence and metadata lifetime of the V4.1 dual replica profile."""

from types import SimpleNamespace

import pytest
import torch

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from vllm_fl.models.deepseek_v41 import sampling, scheduler


def make_scheduler(interval, *, decoding, bound):
    obj = object.__new__(scheduler.DeepseekV41AsyncScheduler)
    obj.scheduler_config = SimpleNamespace(prefill_schedule_interval=interval)
    obj.prefill_capacity_bound = bound
    obj.running = [SimpleNamespace(is_prefill_chunk=True)]
    if decoding:
        obj.running.append(SimpleNamespace(is_prefill_chunk=False))
    return obj


@pytest.mark.parametrize(
    "interval,decoding,bound,throttle,expected",
    [
        (3, True, True, True, True),
        (3, True, False, True, True),
        (3, True, True, False, False),
        (3, False, True, True, False),
        (8, True, True, True, False),
    ],
)
def test_uses_native_cadence_on_both_cores(
    monkeypatch, interval, decoding, bound, throttle, expected
):
    def observe(self, throttle_prefills):
        return (
            throttle_prefills
            and not self.prefill_capacity_bound
            and any(not r.is_prefill_chunk for r in self.running)
        )

    monkeypatch.setattr(AsyncScheduler, "schedule", observe)
    obj = make_scheduler(interval, decoding=decoding, bound=bound)
    assert obj.schedule(throttle_prefills=throttle) is expected
    assert obj.prefill_capacity_bound == bound


def test_native_release_updates_tracking_and_failure_is_not_retried(monkeypatch):
    calls = []

    def schedule(self, throttle_prefills):
        calls.append((throttle_prefills, self.prefill_capacity_bound))
        if throttle_prefills:
            raise RuntimeError("native scheduling failed")
        self.prefill_capacity_bound = False

    monkeypatch.setattr(AsyncScheduler, "schedule", schedule)
    obj = make_scheduler(3, decoding=True, bound=True)
    with pytest.raises(RuntimeError, match="native scheduling failed"):
        obj.schedule(True)
    assert obj.prefill_capacity_bound
    obj.schedule(False)
    assert not obj.prefill_capacity_bound
    assert calls == [(True, False), (False, True)]


def test_wrong_platform_rejected_before_scheduler_creation(monkeypatch):
    monkeypatch.setattr(
        scheduler, "current_platform", SimpleNamespace(vendor_name="other")
    )
    with pytest.raises(ValueError, match="asynchronous MetaX"):
        scheduler.DeepseekV41AsyncScheduler(None)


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
