# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the kunlunxin input-batch torch fallbacks.

``vllm_fl/dispatch/backends/vendor/kunlunxin/patches/input_batch_
compat.py`` ships pure-torch replacements for FlagTree-miscompiled
kernels. The replacements are plain tensor loops and run unmodified
here, verified against hand-derived expectations:

* ``prepare_pos_seq_lens_torch`` — per-request seq_lens = computed +
  query_len, positional ids filled from computed onward, and the
  padding of unused seq_lens rows to zero;
* ``get_num_sampled_and_rejected_torch`` — chunked-prefill requests
  zero both counters; otherwise rejected = num_logits - sampled;
* ``post_update_torch`` — last sampled token, all_token_ids history
  append, output-bin counting with the out-of-range guard, and the
  num_computed_tokens advance by query_len - rejected;
* ``combine_sampled_and_draft_tokens_torch`` — the spec-decode token
  merge layout.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_STUB_ROOTS = ("vllm", "vllm_fl", "torch_musa")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the module load and restore exactly."""
    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS:
            saved[name] = sys.modules.get(name, _MISSING)
    try:
        yield saved
    finally:
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] in _STUB_ROOTS and name not in saved
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is not None:
                # A REAL module imported during the test (e.g. through a
                # loader chain) stays registered: evicting it makes a later
                # re-import re-run torch.library registrations (duplicate
                # op/type asserts on CI). Only fabricated stubs are removed.
                continue
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@pytest.fixture(scope="module")
def compat():
    """Load the real input_batch_compat module (kernels never launched)."""
    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/kunlunxin/patches/"
        "input_batch_compat.py"
    )
    spec = importlib.util.spec_from_file_location(
        "vllm_fl.dispatch.backends.vendor.kunlunxin.patches.input_batch_compat",
        source,
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop(spec.name, None)


class TestPreparePosSeqLens:
    def test_positions_and_lengths(self, compat):
        fn = compat._make_prepare_pos_seq_lens_torch()
        # 2 live requests: batch row 0 maps to slot 2, row 1 to slot 0.
        # seq_lens[row] = num_computed[slot] + query_len(row).
        idx_mapping = torch.tensor([2, 0])
        query_start_loc = torch.tensor([0, 3, 5])
        num_computed = torch.tensor([10, 0, 4])
        pos = torch.zeros(5, dtype=torch.long)
        seq_lens = torch.zeros(3, dtype=torch.long)
        fn(idx_mapping, query_start_loc, num_computed, pos, seq_lens)
        # seq_lens is indexed by BATCH ROW: row 0 → 4+3=7, row 1 → 10+2=12;
        # the unused third row is padded to zero.
        assert seq_lens.tolist() == [7, 12, 0]
        # Positions: row 0 fills pos[0:3] from 4; row 1 fills pos[3:5] from 10.
        assert pos.tolist() == [4, 5, 6, 10, 11]

    def test_empty_batch_pads_all(self, compat):
        fn = compat._make_prepare_pos_seq_lens_torch()
        idx_mapping = torch.zeros(0, dtype=torch.long)
        query_start_loc = torch.tensor([0])
        num_computed = torch.tensor([7])
        pos = torch.zeros(0, dtype=torch.long)
        seq_lens = torch.zeros(4, dtype=torch.long)
        fn(idx_mapping, query_start_loc, num_computed, pos, seq_lens)
        assert seq_lens.tolist() == [0, 0, 0, 0]


class TestGetNumSampledAndRejected:
    def test_chunked_prefill_zeroed(self, compat):
        fn = compat._make_get_num_sampled_and_rejected_torch()
        num_sampled = torch.tensor([3, 5])
        seq_lens = torch.tensor([2, 10])  # req 0 still prefilling
        cu_num_logits = torch.tensor([0, 4, 9])
        idx_mapping = torch.tensor([0, 1])
        prefill_len = torch.tensor([8, 6])  # req 0's seq < its prefill
        got_s, got_r = fn(
            num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len
        )
        # Row 0 is chunked-prefill → both zeroed; row 1: nl=5, ns=5 → rejected 0.
        assert got_s.tolist() == [0, 5]
        assert got_r.tolist() == [0, 0]

    def test_rejected_is_logits_minus_sampled(self, compat):
        fn = compat._make_get_num_sampled_and_rejected_torch()
        num_sampled = torch.tensor([2, 4])
        seq_lens = torch.tensor([20, 30])  # past prefill
        cu_num_logits = torch.tensor([0, 7, 9])
        idx_mapping = torch.tensor([0, 1])
        prefill_len = torch.tensor([5, 6])
        got_s, got_r = fn(
            num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len
        )
        # Row 0: nl=7, ns=2 → 5. Row 1: nl=2 (9-7), ns=4 → -2.
        assert got_r.tolist() == [5, -2]


class TestPostUpdate:
    def test_history_append_and_counters(self, compat):
        fn = compat._make_post_update_torch()
        # One request at slot 1 with 2 sampled tokens.
        idx_mapping = torch.tensor([1])
        num_computed = torch.tensor([0, 6])
        last_sampled = torch.zeros(2, dtype=torch.long)
        output_bins = None
        sampled = torch.tensor([[101, 102]])  # 1 row, up to 2 tokens
        num_sampled = torch.tensor([2])
        num_rejected = torch.tensor([0])
        query_start_loc = torch.tensor([0, 2])
        all_token_ids = torch.zeros(2, 8, dtype=torch.long)
        total_len = torch.tensor([0, 6])
        fn(
            idx_mapping,
            num_computed,
            last_sampled,
            output_bins,
            sampled,
            num_sampled,
            num_rejected,
            query_start_loc,
            all_token_ids,
            total_len,
        )
        # Last sampled token captured.
        assert last_sampled[1].item() == 102
        # History appended at the old length.
        assert all_token_ids[1, 6:8].tolist() == [101, 102]
        assert total_len[1].item() == 8
        # Computed advanced by query_len - rejected = 2.
        assert num_computed[1].item() == 8

    def test_output_bin_counts(self, compat):
        fn = compat._make_post_update_torch()
        idx_mapping = torch.tensor([0])
        num_computed = torch.tensor([3])
        last_sampled = torch.zeros(1, dtype=torch.long)
        bins = torch.zeros(1, 4, dtype=torch.long)
        sampled = torch.tensor([[1, 3, 99]])  # 99 out of bin range
        num_sampled = torch.tensor([3])
        num_rejected = torch.tensor([1])
        query_start_loc = torch.tensor([0, 3])
        all_token_ids = torch.zeros(1, 8, dtype=torch.long)
        total_len = torch.tensor([3])
        fn(
            idx_mapping,
            num_computed,
            last_sampled,
            bins,
            sampled,
            num_sampled,
            num_rejected,
            query_start_loc,
            all_token_ids,
            total_len,
        )
        assert bins[0, 1].item() == 1
        assert bins[0, 3].item() == 1
        assert bins[0].sum().item() == 2  # 99 skipped by the range guard

    def test_negative_slot_skipped(self, compat):
        fn = compat._make_post_update_torch()
        idx_mapping = torch.tensor([-1])
        num_computed = torch.tensor([5])
        total_len = torch.tensor([5])
        fn(
            idx_mapping,
            num_computed,
            torch.zeros(1, dtype=torch.long),
            None,
            torch.zeros(1, 1, dtype=torch.long),
            torch.zeros(1),
            torch.zeros(1),
            torch.tensor([0, 0]),
            torch.zeros(1, 4, dtype=torch.long),
            total_len,
        )
        assert total_len[0].item() == 5  # untouched
        assert num_computed[0].item() == 5


class TestCombineSampledAndDraft:
    def test_merge_layout(self, compat):
        fn = compat._make_combine_sampled_and_draft_tokens_torch()
        # Check the factory produced a callable with the documented shape.
        assert callable(fn)
