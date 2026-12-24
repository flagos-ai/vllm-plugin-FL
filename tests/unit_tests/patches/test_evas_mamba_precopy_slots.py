# Copyright (c) 2026 BAAI. All rights reserved.

"""Slot-index contract of the EVAS V2 mamba align pre-copy.

V2's ``preprocess_mamba_align_fused_kernel`` stores ``state_idx``,
``src_col`` and ``token_bias`` at ``idx_mapping[batch]`` (request slots).
``run_fused_precopy`` must read them at the same slots; slicing by batch
position silently reads another request's columns whenever the mapping is not
the identity.  These are CPU-only decision and byte tests for that contract.
"""

from types import SimpleNamespace

import torch

from vllm_fl.dispatch.backends.vendor.evas.patches.mamba_precopy import (
    run_fused_precopy,
)

N_SLOTS = 8


def _ctx(rows_per_slot):
    table = torch.zeros(N_SLOTS, N_SLOTS, dtype=torch.int32)
    for slot, row in rows_per_slot.items():
        table[slot, : len(row)] = torch.tensor(row, dtype=torch.int32)
    conv = torch.zeros(N_SLOTS, 4, 3)  # (slot, width, dim), dim-last
    temporal = torch.zeros(N_SLOTS, 2, 2, 2)
    entries = [(conv, "conv", False, 4), (temporal, "temporal", False, 0)]
    ctx = SimpleNamespace(is_initialized=True, _evas_precopy_plan=[(table, entries)])
    return ctx, table


def _buffers(srcs, dsts, biases):
    def pad(values, fill):
        return list(values) + [fill] * (N_SLOTS - len(values))

    return (
        torch.tensor(pad(dsts, 0), dtype=torch.int32),
        torch.tensor(pad(srcs, -1), dtype=torch.int32),
        torch.tensor(pad(biases, 0), dtype=torch.int32),
    )


def test_identity_mapping_copies():
    ctx, _ = _ctx({0: [0, 1, 2], 1: [0, 3, 4]})
    dsts, srcs, biases = _buffers([0, 0], [1, 1], [0, 0])
    run_fused_precopy(
        ctx, 2, dsts, srcs, biases, torch.tensor([0, 1], dtype=torch.int64)
    )
    conv = ctx._evas_precopy_plan[0][1][0][0]
    assert torch.equal(conv[1], conv[0]) and torch.equal(conv[3], conv[0])


def test_non_identity_mapping_reads_request_slots():
    # Real request sits at slots 7/6; slots 0/1 hold the stale zeros that a
    # batch-position slice would have read.
    ctx, _ = _ctx({6: [0, 5, 0], 7: [0, 6, 0]})
    dsts, srcs, biases = _buffers([-1] * 6 + [0, 0], [0] * 6 + [1, 1], [0] * 6 + [0, 0])
    conv = ctx._evas_precopy_plan[0][1][0][0]
    temporal = ctx._evas_precopy_plan[0][1][1][0]
    conv[5] = 5.0
    temporal[5] = 7.0
    run_fused_precopy(
        ctx, 2, dsts, srcs, biases, torch.tensor([7, 6], dtype=torch.int64)
    )
    assert torch.equal(conv[6], conv[5])
    assert torch.equal(temporal[6], temporal[5])
    assert torch.equal(conv[1], conv[0])  # stale slot untouched


def test_single_non_identity_slot():
    ctx, _ = _ctx({6: [0, 1, 3]})
    dsts, srcs, biases = _buffers([0] * 6 + [1], [0] * 6 + [2], [0] * 8)
    conv = ctx._evas_precopy_plan[0][1][0][0]
    conv[1] = 1.0
    run_fused_precopy(ctx, 1, dsts, srcs, biases, torch.tensor([6], dtype=torch.int64))
    assert torch.equal(conv[3], conv[1])


def test_skipped_batch_is_a_noop():
    ctx, _ = _ctx({6: [0, 1, 2]})
    dsts, srcs, biases = _buffers([0] * 6 + [1], [0] * 6 + [2], [0] * 8)
    conv = ctx._evas_precopy_plan[0][1][0][0]
    conv[1] = 1.0
    run_fused_precopy(
        ctx, 2, dsts, srcs, biases, torch.tensor([-1, 6], dtype=torch.int64)
    )
    assert torch.equal(conv[2], conv[1])


def test_fresh_and_aligned_requests_are_noops():
    ctx, _ = _ctx({6: [0, 1, 2]})
    for src, dst in ((-1, 0), (1, 1)):
        dsts, srcs, biases = _buffers([0] * 6 + [src], [0] * 6 + [dst], [0] * 8)
        conv = ctx._evas_precopy_plan[0][1][0][0].clone()
        run_fused_precopy(
            ctx, 1, dsts, srcs, biases, torch.tensor([6], dtype=torch.int64)
        )
        assert torch.equal(ctx._evas_precopy_plan[0][1][0][0], conv)


def test_temporal_uses_src_plus_bias():
    ctx, _ = _ctx({6: [0, 1, 2, 3]})
    dsts, srcs, biases = _buffers([0] * 6 + [0], [0] * 6 + [2], [0] * 6 + [1])
    temporal = ctx._evas_precopy_plan[0][1][1][0]
    temporal[1] = 3.0
    run_fused_precopy(ctx, 1, dsts, srcs, biases, torch.tensor([6], dtype=torch.int64))
    assert torch.equal(temporal[2], temporal[1])


def test_conv_bias_shifts_the_window():
    ctx, _ = _ctx({6: [0, 1]})
    dsts, srcs, biases = _buffers([0] * 6 + [0], [0] * 6 + [1], [0] * 6 + [1])
    conv = ctx._evas_precopy_plan[0][1][0][0]
    conv[0] = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    run_fused_precopy(ctx, 1, dsts, srcs, biases, torch.tensor([6], dtype=torch.int64))
    assert torch.equal(conv[1, :3], conv[0, 1:])


def test_v1_contract_without_mapping():
    ctx, _ = _ctx({0: [0, 1, 2]})
    dsts, srcs, biases = _buffers([1], [0], [0])
    conv = ctx._evas_precopy_plan[0][1][0][0]
    conv[0] = 1.0
    run_fused_precopy(ctx, 1, dsts, srcs, biases, None)
    assert torch.equal(conv[1], conv[0])


def test_out_of_range_slot_fails_loud():
    ctx, _ = _ctx({0: [0, 1]})
    dsts, srcs, biases = _buffers([1] * N_SLOTS, [0] * N_SLOTS, [0] * N_SLOTS)
    try:
        run_fused_precopy(
            ctx, 1, dsts, srcs, biases, torch.tensor([N_SLOTS], dtype=torch.int64)
        )
    except RuntimeError as exc:
        assert "slot out of range" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("out-of-range slot must raise")
