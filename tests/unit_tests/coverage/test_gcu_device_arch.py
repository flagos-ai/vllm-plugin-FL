# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU architecture probe.

``vllm_fl/dispatch/backends/vendor/gcu/impl/device_arch.py`` normalizes
architecture strings and resolves the active SoC through a three-stage
fallback: the ``triton_gcu`` driver, ``torch.gcu`` device properties and
the ``ARCH`` environment variable.  Every vendor access is replaced with a
fake module or a patched ``torch`` attribute, so the detection logic runs
on CPU.  The module-level ``lru_cache`` is cleared around each test.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/impl/device_arch.py"

_LOADED = False


def _load_under_test():
    """Load ``device_arch`` under test once, at test time."""
    global _LOADED, device_arch
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location("gcu_device_arch_under_test", _SOURCE)
    device_arch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(device_arch)
    _LOADED = True


_INJECTED = []


def _install_module(monkeypatch, name, module):
    parent_name, _, child = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    parent_had = parent is not None and hasattr(parent, child)
    parent_previous = getattr(parent, child, None) if parent_had else None
    previous = sys.modules.get(name)
    had = name in sys.modules
    monkeypatch.setitem(sys.modules, name, module)
    if parent is not None:
        monkeypatch.setattr(parent, child, module, raising=False)
    _INJECTED.append((name, previous, had, parent, child, parent_had, parent_previous))
    return module


def _clear_detection_cache():
    cache_clear = getattr(device_arch._detected_gcu_arch, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()


@pytest.fixture(autouse=True)
def _isolate_arch_state(monkeypatch):
    _load_under_test()
    _clear_detection_cache()
    monkeypatch.delenv("VLLM_FL_GCU_FORCE_ARCH", raising=False)
    monkeypatch.delenv("ARCH", raising=False)
    yield
    _clear_detection_cache()
    while _INJECTED:
        name, previous, had, parent, child, parent_had, parent_previous = (
            _INJECTED.pop()
        )
        if had:
            sys.modules[name] = previous
        else:
            sys.modules.pop(name, None)
        if parent is not None and parent_had:
            setattr(parent, child, parent_previous)


def _install_failing_triton(monkeypatch):
    driver = ModuleType("triton_gcu.triton.driver")

    class _GCUDriver:
        def __init__(self):
            raise RuntimeError("triton_gcu driver unavailable")

    driver._GCUDriver = _GCUDriver
    _install_module(monkeypatch, driver.__name__, driver)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("gcu300", "gcu300"),
        ("gcu 300", "gcu300"),
        ("GCU400", "gcu400"),
        (" 300 ", "gcu300"),
        ("300", "gcu300"),
        ("gcu30", "gcu30"),
        ("prefix gcu 400 suffix", "gcu400"),
        ("gcu", None),
        ("garbage", None),
    ],
)
def test_normalize_accepts_arch_strings(value, expected):
    assert device_arch._normalize(value) == expected


def test_detected_arch_prefers_triton_driver(monkeypatch):
    driver = ModuleType("triton_gcu.triton.driver")

    class _GCUDriver:
        def get_arch(self):
            return "gcu 300"

    driver._GCUDriver = _GCUDriver
    _install_module(monkeypatch, driver.__name__, driver)

    assert device_arch._detected_gcu_arch() == "gcu300"


def test_detected_arch_ignores_unparsable_triton_result(monkeypatch):
    driver = ModuleType("triton_gcu.triton.driver")

    class _GCUDriver:
        def get_arch(self):
            return "unknown"

    driver._GCUDriver = _GCUDriver
    _install_module(monkeypatch, driver.__name__, driver)
    monkeypatch.setattr(
        torch,
        "gcu",
        SimpleNamespace(get_device_properties=lambda index: SimpleNamespace(major=4)),
        raising=False,
    )

    assert device_arch._detected_gcu_arch() == "gcu400"


@pytest.mark.parametrize(("major", "expected"), [(3, "gcu300"), (4, "gcu400")])
def test_detected_arch_falls_back_to_torch_device_properties(
    monkeypatch, major, expected
):
    _install_failing_triton(monkeypatch)
    seen = []

    def get_device_properties(index):
        seen.append(index)
        return SimpleNamespace(major=major)

    monkeypatch.setattr(
        torch,
        "gcu",
        SimpleNamespace(get_device_properties=get_device_properties),
        raising=False,
    )

    assert device_arch._detected_gcu_arch() == expected
    assert seen == [0]


def test_detected_arch_falls_back_to_arch_environment(monkeypatch):
    _install_failing_triton(monkeypatch)
    monkeypatch.delattr(torch, "gcu", raising=False)
    monkeypatch.setenv("ARCH", "400")

    assert device_arch._detected_gcu_arch() == "gcu400"


def test_detected_arch_returns_none_when_every_probe_fails(monkeypatch):
    _install_failing_triton(monkeypatch)
    monkeypatch.delattr(torch, "gcu", raising=False)

    assert device_arch._detected_gcu_arch() is None


def test_detected_arch_is_cached(monkeypatch):
    _install_failing_triton(monkeypatch)
    monkeypatch.delattr(torch, "gcu", raising=False)
    monkeypatch.setenv("ARCH", "400")
    assert device_arch._detected_gcu_arch() == "gcu400"

    # A changed environment must not be re-probed while the cache is warm.
    monkeypatch.setenv("ARCH", "300")
    assert device_arch._detected_gcu_arch() == "gcu400"


def test_get_gcu_arch_force_override_takes_precedence(monkeypatch):
    monkeypatch.setenv("VLLM_FL_GCU_FORCE_ARCH", "gcu 400")
    monkeypatch.setattr(
        device_arch,
        "_detected_gcu_arch",
        lambda: pytest.fail("forced arch must not probe the device"),
    )

    assert device_arch.get_gcu_arch() == "gcu400"


def test_get_gcu_arch_ignores_unparsable_force_value(monkeypatch):
    monkeypatch.setenv("VLLM_FL_GCU_FORCE_ARCH", "garbage")
    monkeypatch.setattr(device_arch, "_detected_gcu_arch", lambda: "gcu300")

    assert device_arch.get_gcu_arch() == "gcu300"


def test_get_gcu_arch_numeric_force_value(monkeypatch):
    monkeypatch.setenv("VLLM_FL_GCU_FORCE_ARCH", "300")
    monkeypatch.setattr(device_arch, "_detected_gcu_arch", lambda: "gcu400")

    assert device_arch.get_gcu_arch() == "gcu300"


def test_get_gcu_arch_uses_detection_without_override(monkeypatch):
    monkeypatch.setattr(device_arch, "_detected_gcu_arch", lambda: "gcu400")

    assert device_arch.get_gcu_arch() == "gcu400"


@pytest.mark.parametrize(
    ("arch", "expected"),
    [("gcu300", True), ("gcu30", True), ("gcu400", False), (None, False)],
)
def test_is_gcu300_checks_arch_family(monkeypatch, arch, expected):
    monkeypatch.setattr(device_arch, "get_gcu_arch", lambda: arch)

    assert device_arch.is_gcu300() is expected
