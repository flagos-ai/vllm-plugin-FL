# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU opaque gated-RMSNorm installer.

``vllm_fl/dispatch/backends/vendor/gcu/impl/norm_gated_compat.py`` swaps
``RMSNormGated.forward_native`` for a call into an opaque ``torch.library``
custom op so Inductor cannot fuse the gated norm on gcu300.  The tests
here replace ``torch.library.custom_op`` and ``torch.ops`` with recorders,
inject a fake ``RMSNormGated`` and a fake ``device_arch`` module, and check
the environment gate (force off / force on / arch default), idempotency,
the ``forward_native`` rebinding and the non-fatal failure path.  The
``_INSTALL_STATE`` dictionary, environment variables and injected modules
are restored by ``monkeypatch`` and the autouse fixture.
"""

import importlib.util
import logging
import sys
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_PACKAGE = "vllm_fl.dispatch.backends.vendor.gcu.impl"
_SOURCE = (
    _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/impl/norm_gated_compat.py"
)

_ENV = "VLLM_FL_GCU_BREAK_NORM_FUSION"
_DEVICE_ARCH = ModuleType(f"{_PACKAGE}.device_arch")
_DEVICE_ARCH.is_gcu300 = lambda: False

_LOADED = False


def _load_under_test():
    """Load ``norm_gated_compat`` under test once, at test time."""
    global _LOADED, norm_gated
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location(
        f"{_PACKAGE}.norm_gated_compat", _SOURCE
    )
    norm_gated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(norm_gated)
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


@pytest.fixture(autouse=True)
def _isolate_install_state(monkeypatch):
    _load_under_test()
    monkeypatch.setitem(norm_gated._INSTALL_STATE, "installed", False)
    monkeypatch.delenv(_ENV, raising=False)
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


class _FakeOpaqueOp:
    def __init__(self, function):
        self.function = function
        self.fake = None

    def register_fake(self, function):
        self.fake = function
        return function

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)


def _install_fake_custom_op(monkeypatch, captured):
    def custom_op(name, mutates_args=()):
        assert mutates_args == ()

        def decorator(function):
            captured["name"] = name
            captured["op"] = _FakeOpaqueOp(function)
            return captured["op"]

        return decorator

    monkeypatch.setattr(torch.library, "custom_op", custom_op)


def _install_fake_rms_norm_gated(monkeypatch, calls):
    class RMSNormGated:
        @staticmethod
        def forward_static(
            x, z, weight, epsilon, orig_dtype, group_size, norm_before_gate, activation
        ):
            calls.append(
                (
                    x,
                    z,
                    weight,
                    epsilon,
                    orig_dtype,
                    group_size,
                    norm_before_gate,
                    activation,
                )
            )
            return "static-result"

    module = ModuleType("vllm.model_executor.layers.layernorm")
    module.RMSNormGated = RMSNormGated
    _install_module(monkeypatch, module.__name__, module)
    return RMSNormGated


def test_register_op_installs_opaque_forward_native(monkeypatch):
    captured = {}
    static_calls = []
    _install_fake_custom_op(monkeypatch, captured)
    rms_norm_gated = _install_fake_rms_norm_gated(monkeypatch, static_calls)
    ops_calls = []
    fake_ops = SimpleNamespace(
        vllm_fl=SimpleNamespace(
            rms_norm_gated=lambda *args: ops_calls.append(args) or "op-result"
        )
    )
    monkeypatch.setattr(torch, "ops", fake_ops, raising=False)

    norm_gated._register_op()

    assert captured["name"] == "vllm_fl::rms_norm_gated"
    x = torch.zeros(2, 3)
    weight = torch.ones(3)
    assert captured["op"](x, None, weight, 1e-6, torch.float32, 4, True, "silu") == (
        "static-result"
    )
    assert len(static_calls) == 1
    assert static_calls[0][0] is x
    assert static_calls[0][1] is None
    assert static_calls[0][2] is weight
    assert static_calls[0][4] is torch.float32
    assert static_calls[0][5] == 4
    assert static_calls[0][6] is True
    assert static_calls[0][7] == "silu"

    fake = captured["op"].fake(x, None, weight, 1e-6, torch.float32, 4, True, "silu")
    assert fake.shape == x.shape
    assert fake.dtype == x.dtype

    assert getattr(rms_norm_gated.forward_native, "_fl_gcu_opaque_norm_gated", False)
    layer = SimpleNamespace(
        weight=weight,
        eps=1e-5,
        group_size=2,
        norm_before_gate=False,
        activation="silu",
    )
    assert rms_norm_gated.forward_native(layer, x) == "op-result"
    assert ops_calls == [(x, None, weight, 1e-5, torch.float32, 2, False, "silu")]


@pytest.mark.parametrize("mode", ["0", "false", "no", "FALSE", "No"])
def test_install_env_force_off_skips_registration(monkeypatch, mode):
    _DEVICE_ARCH.is_gcu300 = lambda: True
    calls = []
    monkeypatch.setattr(norm_gated, "_register_op", lambda: calls.append("register"))
    monkeypatch.setenv(_ENV, mode)

    norm_gated.install_rms_norm_gated_opaque()

    assert calls == []
    assert norm_gated._INSTALL_STATE["installed"] is False


@pytest.mark.parametrize("mode", ["1", "true", "yes", "TRUE", "Yes"])
def test_install_env_force_on_registers_even_off_gcu300(monkeypatch, mode):
    calls = []
    monkeypatch.setattr(norm_gated, "_register_op", lambda: calls.append("register"))
    monkeypatch.setenv(_ENV, mode)

    with _captured_logger_records(norm_gated.logger) as stream:
        norm_gated.install_rms_norm_gated_opaque()

    assert calls == ["register"]
    assert norm_gated._INSTALL_STATE["installed"] is True
    assert "opaque custom op" in stream.getvalue()


def test_install_default_skips_registration_off_gcu300(monkeypatch):
    calls = []
    monkeypatch.setattr(norm_gated, "_register_op", lambda: calls.append("register"))

    norm_gated.install_rms_norm_gated_opaque()

    assert calls == []
    assert norm_gated._INSTALL_STATE["installed"] is False


def test_install_default_registers_on_gcu300(monkeypatch):
    _DEVICE_ARCH.is_gcu300 = lambda: True
    calls = []
    monkeypatch.setattr(norm_gated, "_register_op", lambda: calls.append("register"))

    norm_gated.install_rms_norm_gated_opaque()

    assert calls == ["register"]
    assert norm_gated._INSTALL_STATE["installed"] is True


def test_install_is_idempotent(monkeypatch):
    monkeypatch.setitem(norm_gated._INSTALL_STATE, "installed", True)
    calls = []
    monkeypatch.setattr(norm_gated, "_register_op", lambda: calls.append("register"))
    monkeypatch.setenv(_ENV, "1")

    norm_gated.install_rms_norm_gated_opaque()

    assert calls == []
    assert norm_gated._INSTALL_STATE["installed"] is True


def test_install_failure_logs_warning_and_stays_uninstalled(monkeypatch):
    def explode():
        raise RuntimeError("injected registration failure")

    monkeypatch.setattr(norm_gated, "_register_op", explode)
    monkeypatch.setenv(_ENV, "1")

    with _captured_logger_records(norm_gated.logger) as stream:
        norm_gated.install_rms_norm_gated_opaque()

    assert "failed to register the opaque gated RMSNorm op" in stream.getvalue()
    assert norm_gated._INSTALL_STATE["installed"] is False
