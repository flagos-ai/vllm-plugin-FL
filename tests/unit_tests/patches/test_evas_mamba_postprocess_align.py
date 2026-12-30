# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU contracts for the EVAS mamba align postprocess decision and host reads."""

from types import SimpleNamespace

import torch

from vllm_fl.dispatch.backends.vendor.evas.patches.mamba_postprocess_align import (
    _decide,
    _postprocess_align,
)


def _ctx():
    table = torch.zeros(8, 8, dtype=torch.int32)
    table[6, :4] = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    conv = torch.zeros(8, 4, 2)
    temporal = torch.zeros(8, 2, 2)
    entries = [(conv, "conv", False, 4), (temporal, "temporal", False, 0)]
    ctx = SimpleNamespace(
        is_initialized=True,
        block_size=4,
        _evas_precopy_plan=[(table, entries)],
    )
    return ctx, conv, temporal


def test_decide_skips_mapped_out_and_resets_aligned_source():
    resets, copies = _decide(
        slots=[-1, 6],
        accepted=[0, 2],
        src_cols=[0, 0],
        new_computed=[0, 4],
        block_size=4,
    )
    assert resets == [6]
    assert copies == [(6, 0, 0, 1)]


def test_decide_rejects_negative_source_column():
    try:
        _decide([6], [1], [-1], [4], 4)
    except ValueError as exc:
        assert "negative source column" in str(exc)
    else:  # pragma: no cover - corrupt input must raise
        raise AssertionError("negative source column must raise")


def test_postprocess_resets_accepted_and_copies_temporal_and_conv():
    ctx, conv, temporal = _ctx()
    conv[1] = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    temporal[2] = 7.0
    accepted = torch.tensor([0, 0, 0, 0, 0, 0, 2, 0], dtype=torch.int32)
    state_idx = torch.zeros(8, dtype=torch.int32)
    new_computed = torch.tensor([0, 0, 0, 0, 0, 0, 4, 0], dtype=torch.int32)
    _postprocess_align(
        ctx,
        1,
        accepted,
        state_idx,
        new_computed,
        torch.tensor([6], dtype=torch.int64),
    )
    assert accepted[6].item() == 1
    assert torch.equal(conv[1, :3], torch.tensor([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]))
    assert torch.equal(temporal[1], temporal[2])


def test_postprocess_plain_copy_leaves_accepted_unchanged():
    ctx, conv, temporal = _ctx()
    conv[1] = 3.0
    temporal[1] = 5.0
    accepted = torch.tensor([1] * 8, dtype=torch.int32)
    state_idx = torch.zeros(8, dtype=torch.int32)
    new_computed = torch.tensor([8] * 8, dtype=torch.int32)
    _postprocess_align(
        ctx,
        1,
        accepted,
        state_idx,
        new_computed,
        torch.tensor([6], dtype=torch.int64),
    )
    assert accepted[6].item() == 1
    assert torch.equal(conv[2], conv[1])
    assert torch.equal(temporal[2], temporal[1])
