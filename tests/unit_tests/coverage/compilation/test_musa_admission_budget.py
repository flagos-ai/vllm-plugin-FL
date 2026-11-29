# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the MUSA graph admission budget.

``vllm_fl/dispatch/backends/vendor/musa/graph.py`` guards MUSA CUDA-graph
capture against unbounded native-graph accumulation. The admission budget
(``_MusaGraphAdmissionBudget``) is a pure state machine — thread lock,
weak-set of live graphs, pending-reservation counter — and is driven here
through its complete contract with real objects:

* capture admission below the cap vs rejection at the cap;
* the pending reservation must be committed by ``register`` — leaving it
  open raises, and any failure poisons the budget permanently;
* ``register`` outside a reservation raises, and returns the
  "first_native_admission" / "cap_reached" event flags exactly once each;
* replay during capture and capture during replay are both rejected;
* errors inside replay/eager poison the budget; clearing during capture
  or replay is rejected;
* ``cleared_to_zero`` bumps the epoch only once per live→empty cycle and
  resets every once-flag for the next cycle;
* a non-positive cap is rejected at construction.

The module-level budget instance is shared production state, so the
tests build fresh private instances (the class is the unit under test).
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Generic, TypeVar

import pytest

_STUB_ROOTS = ("vllm", "vllm_fl")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the stub install and restore exactly."""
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


def _leaf(modules, name, **attrs):
    parts = name.split(".")
    for length in range(1, len(parts) + 1):
        partial = ".".join(parts[:length])
        if partial not in modules:
            module = ModuleType(partial)
            module.__path__ = []
            modules[partial] = module
    for length in range(1, len(parts)):
        setattr(
            modules[".".join(parts[:length])],
            parts[length],
            modules[".".join(parts[: length + 1])],
        )
    for key, value in attrs.items():
        setattr(modules[name], key, value)
    return modules[name]


_T = TypeVar("_T")


class _Graph:
    """Weakref-able stand-in for a native graph handle."""

    def __init__(self):
        self.replay_count = 0

    def replay(self):
        self.replay_count += 1


@pytest.fixture
def musa_graph(monkeypatch):
    """Load the real musa graph module under a minimal vllm stub graph."""
    modules = {}

    class _GraphEntry(Generic[_T]):
        pass

    class _GraphWrapper(Generic[_T]):
        pass

    compilation = _leaf(modules, "vllm_fl.compilation.graph")
    compilation.GraphEntry = _GraphEntry
    compilation.GraphWrapper = _GraphWrapper
    _leaf(
        modules,
        "vllm.config",
        CUDAGraphMode=SimpleNamespace(FULL="full", PIECEWISE="piecewise", NONE="none"),
    )
    _leaf(modules, "vllm.logger", init_logger=lambda name: SimpleNamespace())

    # The module reads torch.musa at class-definition time (MUSAGraph type,
    # current_device). CPU torch builds lack it, so attach a stub namespace.
    import torch as _torch

    if not hasattr(_torch, "musa"):
        _torch.musa = SimpleNamespace(
            MUSAGraph=type("MUSAGraph", (), {"__init__": None}),
            current_device=lambda: 0,
        )

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/musa/graph.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.musa.graph"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    return module


class TestAdmissionBudgetConstruction:
    """Cap validation."""

    def test_non_positive_cap_rejected(self, musa_graph):
        budget_cls = musa_graph._MusaGraphAdmissionBudget
        with pytest.raises(ValueError, match="cap must be positive"):
            budget_cls(cap=0)

    def test_default_budget_is_a_module_singleton(self, musa_graph):
        assert isinstance(
            musa_graph._musa_admission_budget, musa_graph._MusaGraphAdmissionBudget
        )


class TestCaptureAdmission:
    """Capture admission, commit protocol, and poisoning."""

    def _budget(self, musa_graph, cap=4):
        return musa_graph._MusaGraphAdmissionBudget(cap=cap)

    def test_admit_and_register_first_event(self, musa_graph):
        budget = self._budget(musa_graph)
        graph = _Graph()  # referenced for the whole assertion block
        with budget.capture() as admitted:
            assert admitted is True
            events = budget.register(graph)
        assert events == ["first_native_admission"]
        snap = budget.snapshot()
        assert snap["live"] == 1
        assert snap["total_admitted"] == 1
        assert snap["poisoned"] is False

    def test_capture_at_cap_is_rejected(self, musa_graph):
        budget = self._budget(musa_graph, cap=2)
        keep_alive = []
        for _ in range(2):
            with budget.capture() as admitted:
                assert admitted is True
                keep_alive.append(_Graph())
                budget.register(keep_alive[-1])
        with budget.capture() as admitted:
            # At the cap with both graphs still live: not admitted, but
            # the context still runs (the caller falls back to eager).
            assert admitted is False

    def test_cap_reached_event_once(self, musa_graph):
        budget = self._budget(musa_graph, cap=1)
        graph = _Graph()
        with budget.capture():
            first = budget.register(graph)
        assert first == ["first_native_admission", "cap_reached"]
        # After the graph dies and the epoch cycles, the flags re-arm.
        del graph
        import gc

        gc.collect()
        assert budget.cleared_to_zero() is True
        with budget.capture():
            again = budget.register(_Graph())
        assert "cap_reached" in again
        assert "first_native_admission" in again

    def test_uncommitted_capture_poisons(self, musa_graph):
        budget = self._budget(musa_graph)
        with pytest.raises(RuntimeError, match="not committed"), budget.capture():
            pass  # admitted but never registered
        # The budget is poisoned: every later entry point raises.
        with pytest.raises(RuntimeError, match="poisoned"), budget.replay():
            pass

    def test_error_inside_capture_poisons(self, musa_graph):
        budget = self._budget(musa_graph)
        with pytest.raises(ValueError), budget.capture():
            raise ValueError("user error")
        assert budget.snapshot()["poisoned"] is True

    def test_register_outside_reservation_raises(self, musa_graph):
        budget = self._budget(musa_graph)
        with pytest.raises(RuntimeError, match="no capture reservation"):
            budget.register(_Graph())

    def test_capture_during_capture_rejected(self, musa_graph):
        budget = self._budget(musa_graph)
        # The nested raise propagates out through the outer capture too
        # (which poisons the budget — a real capture bug must do exactly
        # that), so the outer context re-raises the same RuntimeError.
        with (
            pytest.raises(RuntimeError, match="during capture or replay"),
            budget.capture(),
            budget.capture(),
        ):
            pass

    def test_capture_during_replay_rejected(self, musa_graph):
        budget = self._budget(musa_graph)
        # The second capture raises at with-entry, inside the replay.
        with (
            budget.replay(),
            pytest.raises(RuntimeError, match="during capture or replay"),
            budget.capture(),
        ):
            pass

    def test_replay_during_capture_rejected(self, musa_graph):
        budget = self._budget(musa_graph)
        # The replay raises at with-entry, inside the capture.
        with (
            pytest.raises(RuntimeError, match="during capture"),
            budget.capture(),
            budget.replay(),
        ):
            pass


class TestReplayEagerClearing:
    """Replay/eager context guards and the cleared_to_zero epoch."""

    def _budget(self, musa_graph, cap=4):
        return musa_graph._MusaGraphAdmissionBudget(cap=cap)

    def test_replay_error_poisons(self, musa_graph):
        budget = self._budget(musa_graph)
        with pytest.raises(RuntimeError, match="replay failed"), budget.replay():
            raise RuntimeError("replay failed")
        assert budget.snapshot()["poisoned"] is True

    def test_eager_error_poisons(self, musa_graph):
        budget = self._budget(musa_graph)
        with pytest.raises(ValueError), budget.eager():
            raise ValueError("eager failed")
        with pytest.raises(RuntimeError, match="poisoned"):
            budget._healthy()

    def test_clearing_during_capture_rejected(self, musa_graph):
        budget = self._budget(musa_graph)
        with (
            pytest.raises(RuntimeError, match="during capture or replay"),
            budget.capture(),
            budget.clearing(),
        ):
            pass

    def test_cleared_to_zero_epoch_cycle(self, musa_graph):
        budget = self._budget(musa_graph)
        assert budget.cleared_to_zero() is False  # nothing ever lived
        keeper = _Graph()
        with budget.capture():
            budget.register(keeper)
        assert budget.cleared_to_zero() is False  # still live
        # Drop the last reference and force collection out of the WeakSet.
        import gc

        del keeper
        gc.collect()
        assert budget.cleared_to_zero() is True
        assert budget.snapshot()["epoch"] == 1
        # Second call without new life does not bump again.
        assert budget.cleared_to_zero() is False

    def test_rejected_flag_flips_once(self, musa_graph):
        budget = self._budget(musa_graph, cap=1)
        keeper = _Graph()  # stays live through the second capture
        with budget.capture():
            budget.register(keeper)
        with budget.capture() as admitted:
            assert admitted is False  # at cap, the graph is still live
        assert budget.rejected() is True  # first rejection
        assert budget.rejected() is False  # already announced
