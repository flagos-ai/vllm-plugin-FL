# Copyright (c) 2026 BAAI. All rights reserved.

"""Unit tests for the T-Head worker graph-memory headroom."""

from types import SimpleNamespace

from vllm.config import CUDAGraphMode

from vllm_fl.dispatch.backends.vendor.thead import worker as thead_worker


class _Platform:
    def __init__(self, total_memory: int):
        self._total_memory = total_memory

    def get_device_total_memory(self) -> int:
        return self._total_memory


def _config(mode: CUDAGraphMode):
    return SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=mode))


def test_thead_headroom_zero_when_graphs_disabled(monkeypatch):
    monkeypatch.setattr(thead_worker, "current_platform", _Platform(64 * 1024**3))

    assert thead_worker.cudagraph_memory_headroom(_config(CUDAGraphMode.NONE)) == 0


def test_thead_headroom_is_capped_by_device_fraction(monkeypatch):
    gib = 1024**3
    monkeypatch.setattr(thead_worker, "current_platform", _Platform(96 * gib))

    assert thead_worker.cudagraph_memory_headroom(_config(CUDAGraphMode.PIECEWISE)) == (
        int(4.0 * gib)
    )

    monkeypatch.setattr(thead_worker, "current_platform", _Platform(8 * gib))

    headroom = thead_worker.cudagraph_memory_headroom(
        _config(CUDAGraphMode.FULL_AND_PIECEWISE)
    )
    assert headroom == int(8 * gib * thead_worker.DEVICE_BUDGET_FRACTION)
