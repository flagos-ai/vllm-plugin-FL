# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU platform-compat helpers that are independent of the device."""

import sys
from types import ModuleType

import pytest

from vllm_fl.dispatch.backends.vendor.evas.patches import platform_compat as pc


@pytest.fixture
def evas_options_cls(monkeypatch):
    """Mock the EVAS Triton compiler module for non-LPU platforms."""
    package = ModuleType("triton.backends.evas")
    package.__path__ = []
    compiler = ModuleType("triton.backends.evas.compiler")

    class EvasOptions:
        pass

    compiler.EvasOptions = EvasOptions
    package.compiler = compiler
    monkeypatch.setitem(sys.modules, "triton.backends.evas", package)
    monkeypatch.setitem(sys.modules, "triton.backends.evas.compiler", compiler)
    return EvasOptions


@pytest.fixture
def fake_torch_lpu(monkeypatch):
    """Mock torch_lpu.lpu so the event binding runs without the SDK."""
    package = ModuleType("torch_lpu")
    package.__path__ = []
    lpu = ModuleType("torch_lpu.lpu")
    lpu.Event = None
    package.lpu = lpu
    monkeypatch.setitem(sys.modules, "torch_lpu", package)
    monkeypatch.setitem(sys.modules, "torch_lpu.lpu", lpu)
    return lpu


def test_evas_options_gains_launch_cooperative_grid(evas_options_cls):
    EvasOptions = evas_options_cls

    pc._define_evas_options_fields()
    assert hasattr(EvasOptions, "launch_cooperative_grid")
    assert EvasOptions.launch_cooperative_grid is False

    # idempotent and non-destructive for a build that already defines it
    pc._define_evas_options_fields()
    assert EvasOptions.launch_cooperative_grid is False


def test_lpu_event_replacements_delegate_to_sdk_events(monkeypatch, fake_torch_lpu):
    import torch

    lpu = fake_torch_lpu

    calls = []

    class _FakeSdkEvent:
        def __init__(self, enable_timing=False, blocking=False):
            self.enable_timing = enable_timing
            self.blocking = blocking
            calls.append(("new", enable_timing, blocking))

        def record(self, stream=None):
            calls.append(("record", stream))

        def wait(self, stream=None):
            calls.append(("wait", stream))

        def query(self):
            calls.append(("query",))
            return False

        def synchronize(self):
            calls.append(("synchronize",))

        def elapsed_time(self, end):
            calls.append(("elapsed", end))
            return 1.5

    class _BrokenTorchEvent:
        _lpu_event_patch = False

        def record(self, stream=None):
            raise RuntimeError("operation not supported")

        def wait(self, stream=None):
            raise RuntimeError("operation not supported")

        def query(self):
            raise RuntimeError("operation not supported")

        def synchronize(self):
            raise RuntimeError("operation not supported")

    class _BrokenCudaEvent:
        _lpu_event_patch = False

    monkeypatch.setattr(lpu, "Event", _FakeSdkEvent)
    monkeypatch.setattr(pc, "_event_err_match", lambda exc: True)
    monkeypatch.setattr(torch, "Event", _BrokenTorchEvent)
    monkeypatch.setattr(torch.cuda, "Event", _BrokenCudaEvent)

    pc._patch_event_synchronize()

    # torch.Event stand-in: record/wait/query/synchronize reach the SDK event
    # instead of pretending to succeed.
    ev = torch.Event()
    stream = object()
    ev.record(stream)
    ev.wait(stream)
    assert ev.query() is False
    ev.synchronize()
    assert ("record", stream) in calls
    assert ("wait", stream) in calls
    assert ("query",) in calls
    assert ("synchronize",) in calls

    # torch.cuda.Event stand-in: query reflects the SDK event, not a constant.
    cev = torch.cuda.Event(enable_timing=True, blocking=True)
    assert cev.query() is False
    cev.record(stream)
    cev.wait(stream)
    cev.synchronize()
    end_event = torch.cuda.Event()
    end_event.record(stream)
    assert cev.elapsed_time(end_event) == 1.5
    assert ("new", True, True) in calls


def test_lpu_event_mirrors_when_base_record_silently_succeeds(
    monkeypatch, fake_torch_lpu
):
    """LPU's base torch.Event.record() succeeds without raising and its
    query() stays True, so an error-driven mirror never engages.  The
    replacement must delegate unconditionally (same shape as the
    torch.cuda.Event stand-in), otherwise synchronize() waits on an
    unrecorded SDK event and returns immediately -- the V1 runner then reads
    a pinned D2H buffer before the copy completes."""
    import torch

    lpu = fake_torch_lpu

    calls = []

    class _FakeSdkEvent:
        def __init__(self, enable_timing=False, blocking=False):
            calls.append(("new", enable_timing, blocking))

        def record(self, stream=None):
            calls.append(("record", stream))

        def wait(self, stream=None):
            calls.append(("wait", stream))

        def query(self):
            calls.append(("query",))
            return False

        def synchronize(self):
            calls.append(("synchronize",))

        def elapsed_time(self, end):
            calls.append(("elapsed", end))
            return 2.5

    class _SilentBase:
        """Mimics torch.Event on LPU: no raise on record/wait/query."""

        _lpu_event_patch = False

        def record(self, stream=None):
            calls.append(("base-record", stream))

        def wait(self, stream=None):
            calls.append(("base-wait", stream))

        def query(self):
            calls.append(("base-query",))
            return True

        def synchronize(self):
            raise RuntimeError("Backend doesn't support synchronizing events.")

    class _BrokenCudaEvent:
        _lpu_event_patch = False

    monkeypatch.setattr(lpu, "Event", _FakeSdkEvent)
    monkeypatch.setattr(torch, "Event", _SilentBase)
    monkeypatch.setattr(torch.cuda, "Event", _BrokenCudaEvent)

    pc._patch_event_synchronize()

    ev = torch.Event()
    stream = object()
    ev.record(stream)
    # The SDK event is the authority; the silent base is never used.
    assert ("record", stream) in calls
    assert not any(call[0].startswith("base-") for call in calls)
    assert ev.query() is False
    ev.wait(stream)
    ev.synchronize()
    end = torch.Event()
    end.record(stream)
    assert ev.elapsed_time(end) == 2.5
    assert ("synchronize",) in calls


def test_lpu_torch_compile_direct_call_with_kwargs_returns_model():
    def fn(x):
        return x + 1

    assert pc._lpu_torch_compile(fn) is fn
    assert pc._lpu_torch_compile(fn, backend="eager") is fn
    assert pc._lpu_torch_compile(fn, backend="eager")(3) == 4
    assert (
        pc._lpu_torch_compile(
            fn,
            fullgraph=True,
            dynamic=False,
            backend="eager",
            mode="default",
            options={"max_autotune": False},
            disable=True,
        )
        is fn
    )
    assert pc._lpu_torch_compile(model=fn, mode="reduce-overhead") is fn


def test_lpu_torch_compile_decorator_factory_forms_return_identity():
    def fn(x):
        return x + 1

    assert pc._lpu_torch_compile()(fn) is fn
    assert pc._lpu_torch_compile(backend="eager")(fn) is fn
    assert pc._lpu_torch_compile(mode="default", dynamic=True)(fn)(3) == 4

    @pc._lpu_torch_compile(backend="eager")
    def decorated(x):
        return x + 2

    assert decorated(3) == 5
