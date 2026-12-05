# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: io_common counters and module listing.

The remaining io_common gaps are the per-step counter machinery (module
and op type indices, call counts, seen sets, step advance with callback
firing) and ``list_model_layers`` depth filtering. All pure state — runs
verbatim.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

ioc_mod = pytest.importorskip("vllm_fl.dispatch.io_common")

import vllm_fl.dispatch.io_common as ioc


@pytest.fixture(autouse=True)
def _clean_counters():
    ioc.reset_step()
    ioc._reset_per_step_counters()
    saved_cb = list(ioc._step_callbacks)
    ioc._step_callbacks[:] = []
    yield
    ioc._step_callbacks[:] = saved_cb
    ioc._reset_per_step_counters()


class TestModuleCountersStage4:
    def test_first_call_assigns_index_zero(self):
        idx, count = ioc.next_module_counter("DecoderLayer")
        assert idx == 0
        assert count == 1

    def test_repeat_call_increments_count(self):
        ioc.next_module_counter("A")
        idx, count = ioc.next_module_counter("A")
        assert idx == 0
        assert count == 2

    def test_new_type_gets_next_index(self):
        ioc.next_module_counter("A")
        idx, count = ioc.next_module_counter("B")
        assert idx == 1
        assert count == 1

    def test_reset_clears_indices(self):
        ioc.next_module_counter("A")
        ioc.next_module_counter("B")
        seen_m, seen_o = ioc._reset_per_step_counters()
        # after reset, A starts over at index 0
        idx, count = ioc.next_module_counter("A")
        assert idx == 0
        assert count == 1


class TestOpCountersStage4:
    def test_op_index_and_count(self):
        i0, c0 = ioc.next_op_counter("silu")
        i1, c1 = ioc.next_op_counter("silu")
        assert (i0, c0) == (0, 1)
        assert (i1, c1) == (0, 2)

    def test_second_op_indexes_independently(self):
        ioc.next_op_counter("silu")
        idx, count = ioc.next_op_counter("gelu")
        assert idx == 1
        assert count == 1


class TestStepAdvanceStage4:
    def test_advance_step_fires_callbacks_with_summary(self):
        fired = []
        ioc._step_callbacks.append(
            lambda step, seen_m, seen_o: fired.append((step, seen_m, seen_o))
        )
        # seen sets are filled by record_seen (the dump hooks' entry point)
        ioc.record_seen("silu", (), module_name="A")
        ioc.record_seen("silu", (), module_name="A")
        new_step = ioc.advance_step()
        assert new_step == 1
        assert len(fired) == 1
        step, seen_m, seen_o = fired[0]
        assert step == 0  # the completed step is reported
        assert seen_m == {"A"}
        assert seen_o == {"silu"}

    def test_failing_callback_does_not_break_advance(self, caplog):
        def boom(step, m, o):
            raise RuntimeError("cb failed")

        ioc._step_callbacks.append(boom)
        before = ioc.get_step()
        new_step = ioc.advance_step()
        assert new_step == before + 1

    def test_reset_step_zeroes_counter(self):
        ioc.advance_step()
        ioc.advance_step()
        ioc.reset_step()
        assert ioc.get_step() == 0


class TestListModelLayersStage4:
    def _model(self):
        inner = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        outer = torch.nn.Sequential(inner, torch.nn.Linear(2, 2))
        return outer

    def test_full_depth_listing(self):
        model = self._model()
        paths = ioc.list_model_layers(model)
        assert len(paths) == 4  # 0, 0.0, 0.1, 1 (root skipped)
        assert any("(Sequential)" in p for p in paths)
        assert any("(Linear)" in p for p in paths)

    def test_depth_filter(self):
        model = self._model()
        paths = ioc.list_model_layers(model, max_depth=1)
        assert len(paths) == 2  # 0 and 1 only

    def test_empty_model_returns_empty(self):
        bare = torch.nn.Module()
        assert ioc.list_model_layers(bare) == []
