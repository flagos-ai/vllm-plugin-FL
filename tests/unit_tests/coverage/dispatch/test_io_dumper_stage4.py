# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: io_dumper deep arms.

Extends ``test_io_dumper_supplementary.py`` (58 tests over the core dump
paths) into the remaining arm structure: step-range and max-calls limits
inside ``_check_limits``, the composable filter gates of
``_should_dump`` with module-context matching, tensor-ref extraction for
outputs (tuple and single), the default-impl probe of
``_is_default_backend_impl``, and the module-hook attach/detach cycle of
``attach_to_model``.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_fl.dispatch import io_common, io_dumper as d

pytestmark = [pytest.mark.supplementary]

from tests.unit_tests.coverage.dispatch.test_io_dumper_supplementary import (
    _drain_module_context,
    _drain_pairing_stacks,
)


@pytest.fixture(autouse=True)
def _reset_state(clean_fl_env):
    saved_stats = list(io_common._TENSOR_STAT_REGISTRY)
    saved_callbacks = list(io_common._step_callbacks)
    io_common.reset_step()
    io_common.reset_exec_order()
    io_common.reset_rank()
    io_common.dispatch_mode_mgr.exit_all()
    io_common.func_mode_mgr.exit_all()
    _drain_module_context()
    _drain_pairing_stacks()
    d.disable_io_dump()
    yield
    io_common._TENSOR_STAT_REGISTRY[:] = saved_stats
    io_common._step_callbacks[:] = saved_callbacks


class TestCheckLimitsStage4:
    def _set(self, **kw):
        for k, v in kw.items():
            setattr(d, k, v)

    def teardown_method(self):
        self._set(_step_range=None, _max_calls=0)
        d._call_counters.clear()

    def test_step_range_before_start_rejects(self):
        io_common.reset_step()
        self._set(_step_range=(2, 5))
        assert d._check_limits("op") is False

    def test_step_range_inside_accepts(self):
        io_common.reset_step()
        for _ in range(3):
            io_common.advance_step()
        self._set(_step_range=(2, 5))
        assert d._check_limits("op") is True

    def test_step_range_at_end_rejects(self):
        io_common.reset_step()
        for _ in range(5):
            io_common.advance_step()
        self._set(_step_range=(2, 5))
        assert d._check_limits("op") is False

    def test_max_calls_cap_enforced(self):
        self._set(_max_calls=2)
        d._call_counters["op"] = 2
        assert d._check_limits("op") is False
        d._call_counters["op"] = 1
        assert d._check_limits("op") is True

    def test_max_calls_zero_unlimited(self):
        self._set(_max_calls=0)
        d._call_counters["op"] = 10_000
        assert d._check_limits("op") is True


class TestShouldDumpFiltersStage4:
    def teardown_method(self):
        d._layer_filter = set()
        d._module_filter = set()
        d._op_filter = set()
        d._match_all = False
        d._call_counters.clear()
        d._step_range = None
        d._max_calls = 0

    def test_layer_filter_without_context_rejects(self):
        d._layer_filter = {"DecoderLayer"}
        assert d._should_dump("op", ()) is False

    def test_module_filter_matches_module_context(self):
        d._module_filter = {"MyModel"}
        from vllm_fl.dispatch.io_common import push_module_context

        push_module_context("MyModel", Mock())
        try:
            assert d._should_dump("op", ()) is True
        finally:
            _drain_module_context()

    def test_module_filter_matches_class_of_args(self):
        # get_module_class_name reads type(args[0]).__name__ only for
        # real nn.Modules; the filter matches that class name.
        d._module_filter = {"Linear"}
        linear = torch.nn.Linear(2, 2)  # class name is "Linear"
        assert d._should_dump("op", (linear,)) is True

    def test_module_filter_rejects_other_class(self):
        d._module_filter = {"Linear"}
        conv = torch.nn.Conv1d(2, 2, 1)  # class name is "Conv1d"
        assert d._should_dump("op", (conv,)) is False

    def test_op_filter_requires_membership(self):
        d._op_filter = {"silu", "gelu"}
        assert d._should_dump("gelu", ()) is True
        assert d._should_dump("relu", ()) is False

    def test_no_filters_active_dumps_nothing(self):
        assert d._should_dump("anything", ()) is False

    def test_match_all_short_circuits(self):
        d._match_all = True
        d._op_filter = set()
        d._module_filter = set()
        assert d._should_dump("anything", ()) is True


class TestExtractTensorRefsStage4:
    def test_single_output_tensor(self):
        t = torch.ones(3)
        refs = d._extract_tensor_refs((t,), {}, is_output=True)
        assert set(refs) == {"result"}
        assert torch.equal(refs["result"], t)

    def test_tuple_output_tensors(self):
        a, b = torch.ones(2), torch.zeros(2)
        refs = d._extract_tensor_refs(((a, b),), {}, is_output=True)
        assert set(refs) == {"result_0", "result_1"}

    def test_output_non_tensor_ignored(self):
        refs = d._extract_tensor_refs(("text",), {}, is_output=True)
        assert refs == {}

    def test_input_args_tensors(self):
        x, y = torch.ones(1), torch.zeros(1)
        refs = d._extract_tensor_refs((x, y, "s"), {}, is_output=False)
        assert set(refs) == {"arg_0", "arg_1"}


class TestIsDefaultBackendImplStage4:
    def test_registry_lookup_default_kind(self):
        import vllm_fl.dispatch.io_dumper as mod
        import vllm_fl.dispatch.manager as mgr_mod
        from vllm_fl.dispatch.types import BackendImplKind

        mgr = Mock()
        mgr._called_ops = {"op_x": "impl7"}
        snap = NS(
            impls_by_op={"op_x": [NS(impl_id="impl7", kind=BackendImplKind.DEFAULT)]}
        )
        mgr._registry.snapshot.return_value = snap

        saved = mgr_mod.get_default_manager
        mgr_mod.get_default_manager = lambda: mgr
        try:
            # The resolved impl is the DEFAULT kind -> probe answers True.
            assert mod._is_flaggems_op("op_x", "") is True
            # A non-matching impl_id falls through to False.
            snap.impls_by_op["op_x"][0].impl_id = "other"
            assert mod._is_flaggems_op("op_x", "") is False
        finally:
            mgr_mod.get_default_manager = saved

    def test_registry_exception_returns_false(self):
        import vllm_fl.dispatch.io_dumper as mod
        import vllm_fl.dispatch.manager as mgr_mod

        def boom():
            raise RuntimeError("registry down")

        saved = mgr_mod.get_default_manager
        mgr_mod.get_default_manager = boom
        try:
            assert mod._is_flaggems_op("op_x", "") is False
        finally:
            mgr_mod.get_default_manager = saved

    def test_no_called_op_returns_false(self):
        import vllm_fl.dispatch.io_dumper as mod
        import vllm_fl.dispatch.manager as mgr_mod

        mgr = Mock()
        mgr._called_ops = {}
        saved = mgr_mod.get_default_manager
        mgr_mod.get_default_manager = lambda: mgr
        try:
            assert mod._is_flaggems_op("op_x", "") is False
        finally:
            mgr_mod.get_default_manager = saved


class TestAttachToModelStage4:
    def test_disabled_attach_is_noop(self):
        model = torch.nn.Linear(2, 2)
        d._enabled = False
        d.register_io_module_hooks(model)  # must not touch the module
        assert not hasattr(model, "_io_dump_handles")

    def test_attach_registers_module_hooks(self):
        d._enabled = True
        try:
            model = torch.nn.Sequential(torch.nn.Linear(2, 2))
            d._remove_module_hooks = lambda: None
            registered = []
            for mod in model.modules():
                orig_pre = mod.register_forward_pre_hook

                def hook(h, *a, _orig=orig_pre, **k):
                    registered.append("pre")
                    return _orig(h, *a, **k)

                mod.register_forward_pre_hook = hook
            d.register_io_module_hooks(model)
            assert registered
        finally:
            d._enabled = False
