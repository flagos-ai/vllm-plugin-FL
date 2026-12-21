# Copyright (c) 2026 BAAI. All rights reserved.

"""Contract of the EVAS GDN prefill initial-state zeroing rewrite.

The upstream statement ``initial_state[~prefill_has_initial_state, ...] = 0``
turns into an empty bool-mask assignment whenever every prefill sequence
already carries a state.  EVAS ``index_put`` writes element 0 of the indexed
axis for an empty selection, so the patch replaces the statement with a
row-wise ``zero_`` walk.  These are CPU-only tests for the rewrite anchor and
for the kept/cleared row semantics (bitwise retention, +0 fill, in-place
storage).
"""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches.gdn_prefill_state import (
    _GATHER_CALL,
    _GATHER_STATEMENT,
    _SCATTER_CALL,
    _SCATTER_STATEMENT,
    _ZERO_CALL,
    _ZERO_STATEMENT,
    _evas_zero_initial_state_rows,
    _rewrite_forward_core,
)

SAMPLE = (
    "    def _forward_core(self, mixed_qkv, b, a, core_attn_out):\n"
    "        if True:\n"
    f"            {_GATHER_STATEMENT}\n"
    f"            {_ZERO_STATEMENT}\n"
    "            out = self.chunk_gated_delta_rule(initial_state=initial_state)\n"
    f"            {_SCATTER_STATEMENT}\n"
)


def _bits(t):
    return t.contiguous().view(torch.int32)


def _assert_bits_equal(actual, expected):
    assert tuple(actual.shape) == tuple(expected.shape)
    assert torch.equal(_bits(actual), _bits(expected))


def _row_of(dtype, n=16):
    values = torch.arange(1, n + 1, dtype=torch.float32)
    values[0] = float("nan")
    values[1] = float("inf")
    values[2] = -0.0
    return values.to(dtype)


def test_rewrite_requires_exactly_one_statement():
    patched = _rewrite_forward_core(SAMPLE)
    for statement, call in (
        (_ZERO_STATEMENT, _ZERO_CALL),
        (_GATHER_STATEMENT, _GATHER_CALL),
        (_SCATTER_STATEMENT, _SCATTER_CALL),
    ):
        assert statement not in patched
        assert patched.count(call) == 1


def test_rewrite_rejects_missing_or_duplicated_statement():
    with pytest.raises(RuntimeError):
        _rewrite_forward_core("def _forward_core(self):\n    return 0\n")
    for statement in (_ZERO_STATEMENT, _GATHER_STATEMENT, _SCATTER_STATEMENT):
        doubled = SAMPLE + f"            {statement}\n"
        with pytest.raises(RuntimeError):
            _rewrite_forward_core(doubled)
        missing = SAMPLE.replace(f"            {statement}\n", "")
        with pytest.raises(RuntimeError):
            _rewrite_forward_core(missing)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_all_true_keeps_every_row_bitwise(dtype):
    t = torch.stack([_row_of(dtype) for _ in range(3)])
    before = t.clone()
    ptr = t.data_ptr()
    _evas_zero_initial_state_rows(t, torch.tensor([True, True, True]))
    _assert_bits_equal(t, before)
    assert t.data_ptr() == ptr


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_all_false_clears_every_row_to_positive_zero(dtype):
    t = torch.stack([_row_of(dtype) for _ in range(3)])
    _evas_zero_initial_state_rows(t, torch.tensor([False, False, False]))
    assert not torch.isnan(t).any()
    assert not torch.isinf(t).any()
    assert torch.equal(t, torch.zeros_like(t))
    assert not torch.signbit(t).any()


def test_mixed_mask_keeps_true_rows_and_clears_false_rows():
    t = torch.stack([_row_of(torch.float32) for _ in range(3)])
    before = t.clone()
    view = t[1]
    mask = torch.tensor([True, False, True])
    _evas_zero_initial_state_rows(t, mask)
    _assert_bits_equal(t[0], before[0])
    _assert_bits_equal(t[2], before[2])
    assert torch.equal(t[1], torch.zeros_like(t[1]))
    assert not torch.signbit(t[1]).any()
    # in place: a view created before the call observes the cleared row
    assert torch.equal(view, torch.zeros_like(view))


def test_stride_and_storage_are_preserved():
    base = torch.stack([_row_of(torch.float32) for _ in range(3)])
    t = base.transpose(0, 1)  # [16, 3] non-contiguous view over the storage
    stride = t.stride()
    ptr = t.data_ptr()
    mask = torch.tensor([False] + [True] * 15)
    _evas_zero_initial_state_rows(t, mask)
    assert t.stride() == stride
    assert t.data_ptr() == ptr
    assert torch.equal(t[0], torch.zeros(3))
    _assert_bits_equal(t[1], base[:, 1])
    _assert_bits_equal(t[2], base[:, 2])


def test_integer_and_list_masks_use_nonzero_truthiness():
    t = torch.ones(2, 4)
    _evas_zero_initial_state_rows(t, torch.tensor([0, 1], dtype=torch.int32))
    assert torch.equal(t[0], torch.zeros(4))
    assert torch.equal(t[1], torch.ones(4))
    t2 = torch.ones(2, 4)
    _evas_zero_initial_state_rows(t2, [True, False])
    assert torch.equal(t2[0], torch.ones(4))
    assert torch.equal(t2[1], torch.zeros(4))


def test_mask_longer_than_rows_is_bounded():
    t = torch.ones(2, 4)
    _evas_zero_initial_state_rows(t, torch.tensor([False, False, False, False]))
    assert torch.equal(t, torch.zeros_like(t))
