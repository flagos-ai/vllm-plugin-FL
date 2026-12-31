# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU probes for the LPU aligned-state-index replacement."""

import torch

from vllm_fl.dispatch.backends.vendor.evas.patches.mamba_precopy import (
    _compute_aligned_indices_torch,
    _compute_aligned_state_indices,
)


def _tables():
    return [torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)]


def test_aligned_indices_follow_first_cached_block():
    out = torch.full((1, 2, 2), -1, dtype=torch.int32)
    result = _compute_aligned_indices_torch(
        torch.tensor([3, 1], dtype=torch.int32), 2, _tables(), 2, out
    )
    # seq_len 3 -> first block (3-1)//2 = 1 -> slots [11, 12]
    # seq_len 1 -> first block 0            -> slots [20, 21]
    assert result.tolist() == [[[11, 12], [20, 21]]]


def test_aligned_indices_empty_batch():
    out = torch.zeros((1, 3, 2), dtype=torch.int32)
    result = _compute_aligned_indices_torch(
        torch.tensor([5, 5, 5], dtype=torch.int32), 0, _tables(), 2, out
    )
    assert result.shape == (1, 0, 2)


def test_aligned_indices_reject_table_without_room():
    out = torch.zeros((1, 1, 2), dtype=torch.int32)
    narrow = [torch.tensor([[7]], dtype=torch.int32)]
    try:
        _compute_aligned_indices_torch(
            torch.tensor([5], dtype=torch.int32), 1, narrow, 2, out
        )
    except ValueError as exc:
        assert "reaches slot" in str(exc)
    else:  # pragma: no cover - the call must fail
        raise AssertionError("expected ValueError for a too-narrow table")


def test_aligned_indices_reject_capacity_mismatch():
    out = torch.zeros((2, 1, 2), dtype=torch.int32)
    try:
        _compute_aligned_indices_torch(
            torch.tensor([1], dtype=torch.int32), 1, _tables(), 2, out
        )
    except ValueError as exc:
        assert "mamba groups" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for a group mismatch")


def test_dispatcher_keeps_upstream_path_off_lpu():
    class _Fake:
        def _evas_original_compute_aligned(self, lens, n):
            return "cuda"

        block_size = 2
        aligned_state_indices = torch.zeros((1, 1, 1), dtype=torch.int32)

    assert (
        _compute_aligned_state_indices(_Fake(), torch.tensor([1], dtype=torch.int32), 1)
        == "cuda"
    )
