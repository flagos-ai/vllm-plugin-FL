# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU UVA override and V2 buffer hooks.

Two small runtime shims are covered here:

* ``impl/uva_compat.py`` reports UVA as unavailable on gcu300 and rebinds
  ``is_uva_available`` in every already-imported ``vllm`` module.
* ``v2_buffers.py`` wraps the upstream ``is_uva_available`` and
  ``BlockTables._make_ptr_tensor`` so GCU uses the explicit-copy path and
  translates segment addresses through ``kv_zeroer``.

Both modules are loaded against fake ``vllm`` packages.  The gcu300 gate,
the V2 wrappers, the idempotency guards and the GCU-only address
translation are exercised with recording stubs; all ``sys.modules``
injections are restored by the autouse fixture.
"""

import importlib.util
import logging
import sys
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = "vllm_fl.dispatch.backends.vendor.gcu"
_UVA_SOURCE = (
    _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/impl/uva_compat.py"
)
_BUFFERS_SOURCE = (
    _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/v2_buffers.py"
)

_INJECTED = []


def _load_uva_module():
    logger_module = ModuleType("vllm.logger")
    logger_module.init_logger = logging.getLogger
    vllm_module = ModuleType("vllm")
    vllm_module.__path__ = []
    saved = {
        "vllm": sys.modules.get("vllm"),
        "vllm.logger": sys.modules.get("vllm.logger"),
    }
    sys.modules["vllm"] = vllm_module
    sys.modules["vllm.logger"] = logger_module
    try:
        spec = importlib.util.spec_from_file_location(
            f"{_PACKAGE}.impl.uva_compat", _UVA_SOURCE
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


_SPEC = importlib.util.spec_from_file_location(
    "gcu_v2_buffers_under_test", _BUFFERS_SOURCE
)
v2_buffers = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(v2_buffers)

uva_compat = _load_uva_module()
_DEVICE_ARCH = ModuleType(f"{_PACKAGE}.impl.device_arch")
_DEVICE_ARCH.is_gcu300 = lambda: False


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


def _ensure_package(monkeypatch, name):
    parts = name.split(".")
    for index in range(1, len(parts) + 1):
        current = ".".join(parts[:index])
        if current not in sys.modules:
            package = ModuleType(current)
            package.__path__ = []
            _install_module(monkeypatch, current, package)
    return sys.modules[name]


@pytest.fixture(autouse=True)
def _isolate_runtime_state(monkeypatch):
    _DEVICE_ARCH.is_gcu300 = lambda: False
    _install_module(monkeypatch, _DEVICE_ARCH.__name__, _DEVICE_ARCH)
    yield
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


@contextmanager
def _captured_logger_records(logger):
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def _install_platform_utils(monkeypatch, original):
    _ensure_package(monkeypatch, "vllm.utils")
    module = ModuleType("vllm.utils.platform_utils")
    module.is_uva_available = original
    _install_module(monkeypatch, module.__name__, module)
    return module


def test_uva_patch_is_noop_off_gcu300(monkeypatch):
    original = lambda: True
    platform_utils = _install_platform_utils(monkeypatch, original)

    assert uva_compat.apply_uva_unavailable_gcu_patch() is False
    assert platform_utils.is_uva_available is original
    assert not getattr(platform_utils, "_fl_gcu_uva_patched", False)


def test_uva_patch_rebinds_every_imported_consumer(monkeypatch):
    _DEVICE_ARCH.is_gcu300 = lambda: True
    original = lambda: True
    platform_utils = _install_platform_utils(monkeypatch, original)
    consumer = ModuleType("vllm.sample_consumer")
    consumer.is_uva_available = original
    plain = ModuleType("vllm.plain_consumer")
    _install_module(monkeypatch, consumer.__name__, consumer)
    _install_module(monkeypatch, plain.__name__, plain)

    with _captured_logger_records(uva_compat.logger) as stream:
        assert uva_compat.apply_uva_unavailable_gcu_patch() is True

    assert platform_utils.is_uva_available is uva_compat._uva_unavailable
    assert getattr(platform_utils, "_fl_gcu_uva_patched", False) is True
    assert consumer.is_uva_available is uva_compat._uva_unavailable
    assert not hasattr(plain, "is_uva_available")
    assert uva_compat._uva_unavailable() is False
    assert "reported UVA as unavailable" in stream.getvalue()


def test_uva_patch_is_idempotent(monkeypatch):
    _DEVICE_ARCH.is_gcu300 = lambda: True
    platform_utils = _install_platform_utils(monkeypatch, lambda: True)

    assert uva_compat.apply_uva_unavailable_gcu_patch() is True
    installed = platform_utils.is_uva_available
    assert uva_compat.apply_uva_unavailable_gcu_patch() is False
    assert platform_utils.is_uva_available is installed


def _install_v2_dependencies(monkeypatch, device_type):
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(device_type=device_type)
    _install_module(monkeypatch, platforms.__name__, platforms)

    _ensure_package(monkeypatch, "vllm.v1.worker.gpu")
    buffer_utils = ModuleType("vllm.v1.worker.gpu.buffer_utils")
    original_uva = lambda: True
    buffer_utils.is_uva_available = original_uva
    _install_module(monkeypatch, buffer_utils.__name__, buffer_utils)

    block_table = ModuleType("vllm.v1.worker.gpu.block_table")
    original_calls = []

    def original_ptr(self, tensors):
        original_calls.append(tuple(tensors))
        return ("raw", tuple(tensors))

    class BlockTables:
        _make_ptr_tensor = staticmethod(original_ptr)

    block_table.BlockTables = BlockTables
    _install_module(monkeypatch, block_table.__name__, block_table)

    kv_zeroer = ModuleType(f"{_PACKAGE}.impl.kv_zeroer")
    translated = []

    def device_segment_addresses(raw):
        translated.append(raw)
        return "translated"

    kv_zeroer._device_segment_addresses = device_segment_addresses
    _install_module(monkeypatch, kv_zeroer.__name__, kv_zeroer)
    return buffer_utils, BlockTables, original_uva, original_calls, translated


def test_v2_buffers_report_uva_unavailable_on_gcu(monkeypatch):
    buffer_utils, block_tables, _, _, _ = _install_v2_dependencies(monkeypatch, "gcu")

    v2_buffers.install_gcu_v2_buffers()

    assert buffer_utils.is_uva_available() is False
    assert buffer_utils.is_uva_available._fl_gcu_uva_guard is True
    assert block_tables._make_ptr_tensor._fl_gcu_v2_buffers_guard is True


def test_v2_buffers_keep_original_uva_off_gcu(monkeypatch):
    buffer_utils, _, original_uva, _, _ = _install_v2_dependencies(monkeypatch, "cuda")

    v2_buffers.install_gcu_v2_buffers()

    assert buffer_utils.is_uva_available is not original_uva
    assert buffer_utils.is_uva_available() is True


def test_v2_buffers_translate_addresses_only_for_gcu(monkeypatch):
    _, block_tables, _, original_calls, translated = _install_v2_dependencies(
        monkeypatch, "gcu"
    )
    v2_buffers.install_gcu_v2_buffers()

    cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"))
    gcu = SimpleNamespace(device=SimpleNamespace(type="gcu"))

    assert block_tables._make_ptr_tensor(cpu, [1, 2]) == ("raw", (1, 2))
    assert translated == []
    assert block_tables._make_ptr_tensor(gcu, [3, 4]) == "translated"
    assert original_calls == [(1, 2), (3, 4)]
    assert translated == [("raw", (3, 4))]


def test_v2_buffers_install_is_idempotent(monkeypatch):
    buffer_utils, block_tables, _, _, _ = _install_v2_dependencies(monkeypatch, "gcu")
    v2_buffers.install_gcu_v2_buffers()
    uva_hook = buffer_utils.is_uva_available
    ptr_hook = block_tables._make_ptr_tensor

    v2_buffers.install_gcu_v2_buffers()

    assert buffer_utils.is_uva_available is uva_hook
    assert block_tables._make_ptr_tensor is ptr_hook
