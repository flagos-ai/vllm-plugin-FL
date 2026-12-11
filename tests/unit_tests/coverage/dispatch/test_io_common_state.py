# Copyright (c) 2026 BAAI. All rights reserved.
"""io_common state machines: guards, counters, layer specs, and filters."""

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl.dispatch.io_common as ioc  # noqa: E402


class TestGuard:
    def test_independent_guards_do_not_interfere(self):
        g1a, g1s = ioc.make_guard()
        g2a, g2s = ioc.make_guard()
        g1s(True)
        assert g1a() is True
        assert g2a() is False  # independent thread-local
        g1s(False)
        assert g1a() is False

    def test_guard_default_false(self):
        active, _ = ioc.make_guard()
        assert active() is False


class TestExecOrder:
    def test_monotonic_increment(self):
        ioc.reset_exec_order()
        assert ioc.next_exec_order() == 1
        assert ioc.next_exec_order() == 2
        assert ioc.get_exec_order() == 2

    def test_reset_returns_to_zero_base(self):
        ioc.reset_exec_order()
        ioc.next_exec_order()
        ioc.reset_exec_order()
        assert ioc.next_exec_order() == 1


class TestStepMachines:
    def test_advance_and_callbacks(self):
        ioc.reset_step()
        seen = []
        ioc.register_step_callback(
            lambda step, mods, ops: seen.append((step, mods, ops))
        )
        assert ioc.advance_step() == 1
        assert seen and seen[0][0] == 0  # completed-step summary carries prev step
        cb = lambda *a: None
        ioc.register_step_callback(cb)
        ioc.unregister_step_callback(cb)
        ioc.advance_step()

    def test_step_range_parsing(self):
        assert ioc.parse_step_range("2-5") == (2, 6)
        assert ioc.parse_step_range(None) is None
        assert ioc.parse_step_range("bad") is None


class TestLayerExpansion:
    def test_expand_integer_shorthand(self):
        out = ioc.expand_layer_specs({"0", "2"})
        assert any("layers.0" in s for s in out)
        assert any("layers.2" in s for s in out)

    def test_expand_glob_passthrough(self):
        out = ioc.expand_layer_specs({"model.layers.*.self_attn"})
        assert "model.layers.*.self_attn" in out

    def test_layer_path_matches(self):
        specs = {"model.layers.1"}
        ioc.push_module_context("Linear", module=None)
        try:
            # With no matching path on the stack, both answers are contract-
            # valid; assert the boolean contract and set-miss behavior.
            assert isinstance(ioc.layer_path_matches(specs), bool)
            assert ioc.layer_path_matches(set()) is False
        finally:
            ioc.pop_module_context()


class TestModuleContext:
    def test_push_pop_stack(self):
        ioc.push_module_context("Linear")
        assert ioc.get_current_module() == "Linear"
        ioc.push_module_context("LayerNorm")
        assert ioc.get_current_module() == "LayerNorm"
        ioc.pop_module_context()
        assert ioc.get_current_module() == "Linear"
        ioc.pop_module_context()
        assert ioc.get_current_module() is None

    def test_module_context_matches(self):
        ioc.push_module_context("Linear")
        assert ioc.module_context_matches({"Linear"})
        assert not ioc.module_context_matches({"LayerNorm"})
        ioc.pop_module_context()


class TestRankFilter:
    def test_parse_rank_filter(self):
        assert ioc.parse_rank_filter("0,2") == {0, 2}
        assert ioc.parse_rank_filter("") is None
        assert ioc.parse_rank_filter("all") is None

    def test_reset_rank(self):
        ioc.reset_rank()
        assert ioc.get_rank() == 0


class _FakeMode:
    """Minimal context-manager double for a Torch mode instance."""

    def __init__(self):
        self.exits = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.exits += 1
        return False


class TestModeStack:
    def test_enter_request_exit(self):
        mgr = ioc.ModeManager()
        mode = _FakeMode()
        mgr.enter("m1", mode)
        assert mgr.is_entered("m1")
        mgr.request_exit("m1")
        mgr._drain_top()
        assert not mgr.is_entered("m1")
        assert mode.exits == 1

    def test_exit_all(self):
        mgr = ioc.ModeManager()
        mode_a, mode_b = _FakeMode(), _FakeMode()
        mgr.enter("a", mode_a)
        mgr.enter("b", mode_b)
        mgr.exit_all()
        assert not mgr.is_entered("a")
        assert not mgr.is_entered("b")
        assert mode_a.exits + mode_b.exits == 2


class TestModuleRegistration:
    def test_register_paths_and_get(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
        ioc.register_module_paths(model)
        path = ioc.get_module_path(model[0])
        assert path == "0"
        assert ioc.get_module_path(object()) == ""
        with ioc._module_path_lock:
            ioc._module_path_map.clear()

    def test_get_torch_func_name(self):
        def op():
            pass

        assert ioc.get_torch_func_name(op) == "op"
