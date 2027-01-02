# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the TXDA native Mamba align state-copy helpers.

``vllm_fl/dispatch/backends/vendor/txda/patches/mamba_align.py`` replaces
the V2 align Triton kernels (which the TXDA Triton backend miscompiles when
they cast loaded integers to pointers) with native tensor indexing on the
owning state tensors. The module imports ``vllm.logger`` at module scope,
which does not exist on this host, so each test imports it against
fabricated ``vllm``/``vllm.logger`` entries installed with monkeypatch
inside the fixture (zero teardown residue; the coverage conftest evicts the
first-imported ``vllm_fl`` delta afterwards).

Everything runs on pure CPU torch with deterministic tensors:

* ``aligned_state_indices``: the zero-request early return, the per-group
  gather with ``first_slot = clamp((len - 1) // block_size, min=0)``, the
  table-edge column clamp, lens/out rows beyond ``num_reqs`` ignored, the
  returned ``out[:, :num_reqs]`` view, int32 inputs, the empty slot axis,
  and the error paths (no tables, requests beyond the table rows, out too
  small for ``num_reqs``);
* ``copy_mamba_state_blocks``: the ``num_accepted_tokens=1`` bias guard
  (positive/negative/mixed bias messages, states untouched), whole-block
  copies for dim-3 conditional and dim-2/dim-4 temporal states, same-block
  self-assignment, swapped rows exchanging blocks, per-group and shared
  group tables, int32 indices, empty rows/states no-ops, the row-outside-
  table IndexError, and a mixed self/cross-block multi-state scenario.
"""

import importlib
import logging
import sys
from types import ModuleType

import pytest
import torch

MODULE_NAME = "vllm_fl.dispatch.backends.vendor.txda.patches.mamba_align"


@pytest.fixture
def align(monkeypatch):
    """Import mamba_align against a fabricated ``vllm.logger``.

    The real module imports ``vllm.logger`` at module scope, which does
    not exist on this host. Fabricated ``vllm`` / ``vllm.logger`` entries
    are installed with monkeypatch (restored on teardown) and the module
    is imported fresh; the coverage conftest evicts the first-imported
    ``vllm_fl`` delta afterwards, so nothing leaks between tests.
    """
    vllm = ModuleType("vllm")
    vllm_logger = ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda name: logging.getLogger(name)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.logger", vllm_logger)
    return importlib.import_module(MODULE_NAME)


def _reference_aligned(tables, seq_lens, num_reqs, block_size, num_groups, num_slots):
    """Independent re-derivation of the aligned-index gather for oracles."""
    width = tables[0].shape[1]
    expected = torch.zeros(num_groups, num_reqs, num_slots, dtype=torch.int64)
    for group in range(num_groups):
        for req in range(num_reqs):
            length = int(seq_lens[req])
            first_slot = max((length - 1) // block_size, 0)
            for slot in range(num_slots):
                column = min(first_slot + slot, width - 1)
                expected[group, req, slot] = int(tables[group][req, column])
    return expected


# =============================================================================
# aligned_state_indices
# =============================================================================


class TestAlignedStateIndices:
    def test_zero_requests_returns_empty_view_and_leaves_out_untouched(self, align):
        out = torch.full((2, 4, 3), -7, dtype=torch.int64)
        table = torch.arange(2 * 6).reshape(2, 6)

        result = align.aligned_state_indices(
            out, [table], torch.tensor([10, 20]), 0, 16
        )

        assert result.shape == (2, 0, 3)
        assert torch.equal(result, out[:, :0])
        # Nothing was written: every sentinel survives the early return.
        assert (out == -7).all()

    def test_gathers_each_group_from_its_own_table(self, align):
        # lens [1, 17, 33] with block_size 16 -> first slots [0, 1, 2];
        # slots [0, 1, 2] -> columns [0,1,2], [1,2,3], [2,3,4].
        table0 = torch.tensor(
            [
                [10, 11, 12, 13, 14, 15, 16, 17],
                [20, 21, 22, 23, 24, 25, 26, 27],
                [30, 31, 32, 33, 34, 35, 36, 37],
            ]
        )
        table1 = table0 + 90
        out = torch.full((2, 3, 3), -1, dtype=torch.int64)

        result = align.aligned_state_indices(
            out, [table0, table1], torch.tensor([1, 17, 33]), 3, 16
        )

        expected0 = torch.tensor([[10, 11, 12], [21, 22, 23], [32, 33, 34]])
        expected1 = torch.tensor([[100, 101, 102], [111, 112, 113], [122, 123, 124]])
        assert torch.equal(result[0], expected0)
        assert torch.equal(result[1], expected1)
        assert torch.equal(result, out[:, :3])
        # The gather returns a view of ``out``, so writes flow back.
        assert result.shape == (2, 3, 3)
        result[0, 0, 0] = 999
        assert out[0, 0, 0] == 999

    @pytest.mark.parametrize("num_reqs", [1, 3])
    @pytest.mark.parametrize("table_width", [2, 6])
    @pytest.mark.parametrize("num_slots", [1, 3])
    @pytest.mark.parametrize("block_size", [1, 16])
    def test_matches_reference_across_shapes(
        self, align, num_reqs, table_width, num_slots, block_size
    ):
        torch.manual_seed(0)
        num_groups, max_reqs = 2, 4
        tables = [
            torch.randint(100, 1000, (max_reqs, table_width), dtype=torch.int64)
            for _ in range(num_groups)
        ]
        # Lengths reach past the table edge so the column clamp fires too.
        seq_lens = torch.randint(0, table_width * block_size + 3, (max_reqs,))
        out = torch.full((num_groups, max_reqs, num_slots), -5, dtype=torch.int64)

        result = align.aligned_state_indices(
            out, tables, seq_lens, num_reqs, block_size
        )

        expected = _reference_aligned(
            tables, seq_lens, num_reqs, block_size, num_groups, num_slots
        )
        assert torch.equal(result, expected)
        # Rows beyond num_reqs keep their sentinel: only [:num_reqs] written.
        if num_reqs < max_reqs:
            assert (out[:, num_reqs:] == -5).all()

    def test_zero_length_request_clamps_first_slot_to_zero(self, align):
        # (0 - 1) // 16 is negative; the clamp must pin it to slot 0.
        table = torch.arange(3 * 4).reshape(3, 4)
        out = torch.zeros(1, 3, 2, dtype=torch.int64)

        result = align.aligned_state_indices(
            out, [table], torch.tensor([0, 1, 16]), 3, 16
        )

        # Every request gathers columns [0, 1] from its own table row.
        assert torch.equal(result[0], torch.tensor([[0, 1], [4, 5], [8, 9]]))

    def test_columns_clamp_at_last_table_column(self, align):
        # len 45 with block_size 16 -> first slot 2; five slots would reach
        # columns 2..6 but the table only has three columns.
        table = torch.tensor([[5, 6, 7]])
        out = torch.zeros(1, 1, 5, dtype=torch.int64)

        result = align.aligned_state_indices(out, [table], torch.tensor([45]), 1, 16)

        assert torch.equal(result[0, 0], torch.full((5,), 7))

    def test_extra_lens_and_out_rows_beyond_num_reqs_are_ignored(self, align):
        table = torch.arange(4 * 6).reshape(4, 6)
        # Only the first two lens entries and table rows take part.
        seq_lens = torch.tensor([17, 33, 500, 999])
        out = torch.full((1, 4, 2), -3, dtype=torch.int64)

        result = align.aligned_state_indices(out, [table], seq_lens, 2, 16)

        assert torch.equal(result, torch.tensor([[[1, 2], [8, 9]]]))
        # The unwritten request rows of ``out`` keep the sentinel.
        assert (out[0, 2:] == -3).all()
        assert out.shape == (1, 4, 2)

    @pytest.mark.parametrize("out_dtype", [torch.int64, torch.int32])
    @pytest.mark.parametrize("table_dtype", [torch.int64, torch.int32])
    def test_int32_inputs_match_int64(self, align, out_dtype, table_dtype):
        table = (torch.arange(3 * 8).reshape(3, 8) + 10).to(table_dtype)
        seq_lens = torch.tensor([1, 17, 33], dtype=torch.int32)
        out = torch.zeros(1, 3, 2, dtype=out_dtype)

        result = align.aligned_state_indices(out, [table], seq_lens, 3, 16)

        assert result.dtype == out_dtype
        # table rows are [10..17], [18..25], [26..33]; columns per request
        # are [0,1], [1,2], [2,3].
        assert torch.equal(
            result[0], torch.tensor([[10, 11], [19, 20], [28, 29]]).to(out_dtype)
        )

    def test_empty_slot_axis_writes_nothing(self, align):
        out = torch.zeros(1, 2, 0, dtype=torch.int64)
        table = torch.arange(2 * 4).reshape(2, 4)

        result = align.aligned_state_indices(out, [table], torch.tensor([5, 9]), 2, 16)

        assert result.shape == (1, 2, 0)
        assert torch.equal(result, out[:, :2])

    def test_empty_tables_raise_index_error(self, align):
        out = torch.zeros(1, 2, 2, dtype=torch.int64)
        with pytest.raises(IndexError):
            align.aligned_state_indices(out, [], torch.tensor([1, 2]), 2, 16)

    def test_requests_beyond_table_rows_raise_index_error(self, align):
        # The gather indexes table rows [0, 1, 2] but the table has two rows.
        out = torch.zeros(1, 3, 2, dtype=torch.int64)
        table = torch.zeros(2, 6, dtype=torch.int64)
        with pytest.raises(IndexError):
            align.aligned_state_indices(out, [table], torch.tensor([1, 2, 3]), 3, 16)

    def test_out_smaller_than_num_reqs_raises(self, align):
        # Three requests gather a (3, 2) block but out only has two rows.
        table = torch.arange(3 * 6).reshape(3, 6)
        out = torch.zeros(1, 2, 2, dtype=torch.int64)
        with pytest.raises((IndexError, RuntimeError)):
            align.aligned_state_indices(out, [table], torch.tensor([1, 17, 33]), 3, 16)


# =============================================================================
# copy_mamba_state_blocks: the num_accepted_tokens=1 bias guard
# =============================================================================


def _copy_blocks(align, state, table, rows, src_col, dst_col, bias):
    align.copy_mamba_state_blocks(
        [state],
        [0],
        [table],
        torch.tensor(rows, dtype=torch.int64),
        torch.tensor(src_col, dtype=torch.int64),
        torch.tensor(dst_col, dtype=torch.int64),
        torch.tensor(bias, dtype=torch.int64),
    )


class TestCopyBiasGuard:
    def test_positive_bias_raises(self, align):
        state = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
        with pytest.raises(RuntimeError) as excinfo:
            _copy_blocks(align, state, torch.tensor([[1, 2]]), [0], [0], [1], [2])
        message = str(excinfo.value)
        assert "num_accepted_tokens=1" in message
        assert "token bias of 2" in message
        assert "speculative decoding" in message

    def test_negative_bias_raises(self, align):
        state = torch.zeros(2, 4)
        with pytest.raises(RuntimeError) as excinfo:
            _copy_blocks(align, state, torch.tensor([[0, 1]]), [0], [0], [1], [-4])
        assert "token bias of -4" in str(excinfo.value)

    def test_mixed_bias_reports_the_maximum(self, align):
        state = torch.zeros(3, 4)
        with pytest.raises(RuntimeError) as excinfo:
            _copy_blocks(
                align,
                state,
                torch.tensor([[0, 1]]),
                [0, 0, 0],
                [0, 0, 1],
                [0, 1],
                [0, 5, -1],
            )
        assert "token bias of 5" in str(excinfo.value)

    def test_states_untouched_when_bias_raises(self, align):
        state = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
        before = state.clone()
        with pytest.raises(RuntimeError):
            _copy_blocks(align, state, torch.tensor([[3, 0]]), [0], [0], [1], [0, 2])
        assert torch.equal(state, before)

    def test_int32_zero_bias_passes(self, align):
        state = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
        align.copy_mamba_state_blocks(
            [state],
            [0],
            [torch.tensor([[1, 0]])],
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
        )
        assert torch.equal(state[0], torch.arange(3, dtype=torch.float32) + 3)


# =============================================================================
# copy_mamba_state_blocks: copy semantics
# =============================================================================


class TestCopyMambaStateBlocks:
    @pytest.mark.parametrize("state_len", [1, 2])
    def test_dim3_conditional_state_copies_whole_block(self, align, state_len):
        state = torch.arange(4 * state_len * 3, dtype=torch.float32).reshape(
            4, state_len, 3
        )
        before = state.clone()
        table = torch.tensor([[3, 0]])

        _copy_blocks(align, state, table, [0], [0], [1], [0])

        assert torch.equal(state[0], before[3])
        # Every other block (including the source) is untouched.
        for block in (1, 2, 3):
            assert torch.equal(state[block], before[block])

    def test_dim4_temporal_state_copies_whole_block(self, align):
        state = torch.arange(4 * 2 * 3 * 2, dtype=torch.float32).reshape(4, 2, 3, 2)
        before = state.clone()
        table = torch.tensor([[3, 0]])

        _copy_blocks(align, state, table, [0], [0], [1], [0])

        assert torch.equal(state[0], before[3])
        assert torch.equal(state[1], before[1])
        assert torch.equal(state[2], before[2])
        assert torch.equal(state[3], before[3])

    def test_dim2_state_copies_whole_block(self, align):
        state = torch.arange(4 * 5, dtype=torch.float32).reshape(4, 5)
        before = state.clone()
        table = torch.tensor([[3, 0]])

        _copy_blocks(align, state, table, [0], [0], [1], [0])

        assert torch.equal(state[0], before[3])
        assert torch.equal(state[1:], before[1:])

    def test_same_block_assignment_leaves_state_unchanged(self, align):
        state = torch.arange(4 * 2, dtype=torch.float32).reshape(4, 2)
        before = state.clone()
        # Both columns resolve to block 2: a self-assignment.
        table = torch.tensor([[2, 2]])

        _copy_blocks(align, state, table, [0], [0], [1], [0])

        assert torch.equal(state, before)

    def test_swapped_rows_exchange_block_contents(self, align):
        # state[src_blocks] materialises before the scatter, so requests
        # that cross-copy each other's blocks must swap them, not lose one.
        state = torch.arange(4 * 3, dtype=torch.float32).reshape(4, 3)
        before = state.clone()
        table = torch.tensor([[1, 0], [0, 1]])

        _copy_blocks(align, state, table, [0, 1], [0, 0], [1, 1], [0, 0])

        assert torch.equal(state[0], before[1])
        assert torch.equal(state[1], before[0])
        assert torch.equal(state[2:], before[2:])

    def test_states_select_their_group_table(self, align):
        conv = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
        temporal = torch.arange(4 * 5, dtype=torch.float32).reshape(4, 5)
        conv_before, temporal_before = conv.clone(), temporal.clone()
        table0 = torch.tensor([[3, 0]])
        table1 = torch.tensor([[2, 1]])

        align.copy_mamba_state_blocks(
            [conv, temporal],
            [0, 1],
            [table0, table1],
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([1]),
            torch.tensor([0]),
        )

        assert torch.equal(conv[0], conv_before[3])
        assert torch.equal(conv[1:], conv_before[1:])
        assert torch.equal(temporal[1], temporal_before[2])
        assert torch.equal(temporal[0], temporal_before[0])
        assert torch.equal(temporal[2:], temporal_before[2:])

    def test_states_sharing_a_group_share_one_table(self, align):
        conv = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
        temporal = torch.arange(4 * 5, dtype=torch.float32).reshape(4, 5)
        conv_before, temporal_before = conv.clone(), temporal.clone()
        table = torch.tensor([[3, 0]])

        align.copy_mamba_state_blocks(
            [conv, temporal],
            [0, 0],
            [table],
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([1]),
            torch.tensor([0]),
        )

        # Both states resolve blocks 3 -> 0 through the same table.
        assert torch.equal(conv[0], conv_before[3])
        assert torch.equal(temporal[0], temporal_before[3])
        assert torch.equal(conv[1:], conv_before[1:])
        assert torch.equal(temporal[1:], temporal_before[1:])

    def test_int32_tables_rows_and_columns(self, align):
        state = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
        before = state.clone()

        align.copy_mamba_state_blocks(
            [state],
            [0],
            [torch.tensor([[3, 0]], dtype=torch.int32)],
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
        )

        assert torch.equal(state[0], before[3])
        assert torch.equal(state[1:], before[1:])

    def test_empty_rows_is_a_noop(self, align):
        state = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
        before = state.clone()
        empty64 = torch.tensor([], dtype=torch.int64)

        align.copy_mamba_state_blocks(
            [state],
            [0],
            [torch.tensor([[3, 0]])],
            empty64,
            empty64,
            empty64,
            empty64,
        )

        assert torch.equal(state, before)

    def test_empty_states_list_is_a_noop(self, align):
        align.copy_mamba_state_blocks(
            [],
            [],
            [torch.tensor([[0, 1]])],
            torch.tensor([0]),
            torch.tensor([0]),
            torch.tensor([1]),
            torch.tensor([0]),
        )

    def test_row_beyond_table_raises_index_error(self, align):
        state = torch.zeros(4, 2)
        table = torch.tensor([[0, 1], [1, 0]])
        with pytest.raises(IndexError):
            _copy_blocks(align, state, table, [5], [0], [1], [0])

    def test_mixed_self_and_cross_block_rows(self, align):
        # Three states: two dim-3 conditional states in group 0 (sharing a
        # table) and one dim-4 temporal state in group 1.
        conv_a = torch.arange(7 * 2 * 3, dtype=torch.float32).reshape(7, 2, 3)
        conv_b = torch.arange(7 * 1 * 3, dtype=torch.float32).reshape(7, 1, 3) + 100
        temporal = torch.arange(7 * 2 * 3 * 2, dtype=torch.float32).reshape(7, 2, 3, 2)
        before = [conv_a.clone(), conv_b.clone(), temporal.clone()]
        # Group 0: row 0 copies 5 -> 2, row 1 copies 6 -> 4, row 2 reads its
        # source from column 1 and copies 1 -> 0.
        table0 = torch.tensor([[5, 2], [6, 4], [0, 1]])
        # Group 1: rows copy 1 -> 0, 2 -> 3 and 5 -> 4.
        table1 = torch.tensor([[1, 0], [2, 3], [4, 5]])
        states, groups = [conv_a, conv_b, temporal], [0, 0, 1]

        align.copy_mamba_state_blocks(
            states,
            groups,
            [table0, table1],
            torch.tensor([0, 1, 2]),
            torch.tensor([0, 0, 1]),
            torch.tensor([1, 1, 0]),
            torch.tensor([0, 0, 0]),
        )

        # Group 0 states: blocks {0, 2, 4} were rewritten, the rest kept.
        for state, old in zip(states[:2], before[:2]):
            assert torch.equal(state[0], old[1])
            assert torch.equal(state[1], old[1])
            assert torch.equal(state[2], old[5])
            assert torch.equal(state[3], old[3])
            assert torch.equal(state[4], old[6])
            assert torch.equal(state[5], old[5])
            assert torch.equal(state[6], old[6])
        # Group 1 state: blocks {0, 3, 4} were rewritten, the rest kept.
        state, old = states[2], before[2]
        assert torch.equal(state[0], old[1])
        assert torch.equal(state[1], old[1])
        assert torch.equal(state[2], old[2])
        assert torch.equal(state[3], old[2])
        assert torch.equal(state[4], old[5])
        assert torch.equal(state[5], old[5])
        assert torch.equal(state[6], old[6])
