# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU platform-compat helpers and platform invariants that are device-independent."""

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.platforms.interface import DeviceCapability

import vllm_fl
from vllm_fl.dispatch.backends.vendor.evas.patches import platform_compat as pc
from vllm_fl.platform import PlatformFL


def _install_fake_sdk_package(monkeypatch, name, child, **attrs):
    parts = name.split(".")
    package = types.ModuleType(name)
    package.__path__ = []
    child_module = types.ModuleType(f"{name}.{child}")
    for key, value in attrs.items():
        setattr(child_module, key, value)
    setattr(package, child, child_module)
    monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, f"{name}.{child}", child_module)
    # Ensure any imported parent package exposes the mocked subpackage.
    parent_parts = parts[:-1]
    if parent_parts:
        parent = sys.modules.get(".".join(parent_parts))
        if parent is not None:
            monkeypatch.setattr(parent, parts[-1], package, raising=False)
    return package, child_module


@pytest.fixture
def evas_options_cls(monkeypatch):
    """Mock the EVAS Triton compiler module for non-LPU platforms."""

    class EvasOptions:
        pass

    _, compiler = _install_fake_sdk_package(
        monkeypatch,
        "triton.backends.evas",
        "compiler",
        EvasOptions=EvasOptions,
    )
    assert compiler.EvasOptions is EvasOptions
    return EvasOptions


@pytest.fixture
def fake_torch_lpu(monkeypatch):
    """Mock torch_lpu.lpu so event binding runs without the SDK."""
    _, lpu = _install_fake_sdk_package(monkeypatch, "torch_lpu", "lpu", Event=None)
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


def test_pin_memory_available_includes_lpu():
    with patch.object(PlatformFL, "device_type", "lpu"):
        assert PlatformFL.is_pin_memory_available()


def test_use_custom_allreduce_is_off_for_evas():
    for backend in ("flagcx", "nccl", "zccl"):
        with (
            patch.object(PlatformFL, "vendor_name", "evas"),
            patch.object(PlatformFL, "dist_backend", backend),
        ):
            assert not PlatformFL.use_custom_allreduce()

    with (
        patch.object(PlatformFL, "vendor_name", "nvidia"),
        patch.object(PlatformFL, "dist_backend", "nccl"),
    ):
        assert PlatformFL.use_custom_allreduce()
    with (
        patch.object(PlatformFL, "vendor_name", "nvidia"),
        patch.object(PlatformFL, "dist_backend", "flagcx"),
    ):
        assert not PlatformFL.use_custom_allreduce()


def test_supports_fp8_stays_disabled_on_evas_to_preserve_block_kernel_routing():
    """EVAS routes FP8 linear/MoE via dedicated block-FP8 selectors.

    Keeping ``supports_fp8()`` False on EVAS prevents upstream's
    ``PyTorchScaledMMKernel`` from claiming FP8 layers via ``torch._scaled_mm``.
    """
    with patch.object(PlatformFL, "vendor_name", "evas"):
        assert not PlatformFL.supports_fp8()


def test_lpu_compile_backend_stays_eager():
    tree = ast.parse(
        (Path(vllm_fl.__file__).resolve().parent / "platform.py").read_text(
            encoding="utf-8"
        )
    )
    assigns = [
        node
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "simple_compile_backend"
                for t in node.targets
            )
        )
        or (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "simple_compile_backend"
            and node.value is not None
        )
    ]
    assert assigns, "simple_compile_backend assignment disappeared from platform.py"
    for node in assigns:
        value = node.value
        assert isinstance(value, ast.IfExp)
        tested = {
            c.value
            for c in ast.walk(value.test)
            if isinstance(c, ast.Constant) and isinstance(c.value, str)
        }
        assert "lpu" in tested
        assert isinstance(value.body, ast.Constant) and value.body.value == "eager"


def test_get_device_communicator_cls_uses_communicatorfl_for_evas():
    communicator = "vllm_fl.distributed.communicator.CommunicatorFL"
    for backend in ("zccl", "nccl", "flagcx"):
        with (
            patch.object(PlatformFL, "vendor_name", "evas"),
            patch.object(PlatformFL, "dist_backend", backend),
        ):
            assert PlatformFL.get_device_communicator_cls() == communicator


def test_get_device_capability_delegates_to_lpu_device_fn():
    fake_device_fn = SimpleNamespace(get_device_capability=lambda device_id: (9, 0))
    with (
        patch.object(PlatformFL, "device_type", "lpu"),
        patch.object(PlatformFL, "torch_device_fn", fake_device_fn),
    ):
        capability = PlatformFL.get_device_capability(0)

    assert capability == DeviceCapability(9, 0)


def test_lpu_cache_block_size_branch_stays_128():
    src = (Path(vllm_fl.__file__).resolve().parent / "platform.py").read_text(
        encoding="utf-8"
    )
    assert 'elif cls.device_type == "lpu":' in src
    lpu_branch = src.split('elif cls.device_type == "lpu":', 1)[1].split("else:")[0]
    assert "cache_config.block_size = 128" in lpu_branch


def test_model_runner_registers_lpu_graph_capture_and_has_no_early_slot_fill():
    runner = (
        Path(vllm_fl.__file__).resolve().parent / "worker" / "model_runner.py"
    ).read_text(encoding="utf-8")
    assert '("musa", "npu", "lpu")' in runner
    assert "sm.fill_(-1)" not in runner
