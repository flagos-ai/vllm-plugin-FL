# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU compilation-config adjustment.

``vllm_fl/dispatch/backends/vendor/gcu/impl/platform_config.py`` extends
CUDA-graph capture coverage for hybrid+MoE models (or disables replay when
``VLLM_FL_GCU_KEEP_CUDAGRAPH_CAP=1``).  The tests inject a fake
``vllm.config`` exposing ``CUDAGraphMode`` / ``CompilationMode`` sentinels
and drive the function with ``SimpleNamespace`` config objects, covering
the early returns, the cap-keeping branch and the coverage-extension
branch.  The logger handler, environment and injected module are restored
per test.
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
_SOURCE = (
    _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/impl/platform_config.py"
)

_LOADED = False


def _load_under_test():
    """Load ``platform_config`` under test once, at test time."""
    global _LOADED, platform_config
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location(
        "gcu_platform_config_under_test", _SOURCE
    )
    platform_config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(platform_config)
    _LOADED = True


_ENV = "VLLM_FL_GCU_KEEP_CUDAGRAPH_CAP"


class CompilationMode:
    NONE = object()
    VLLM_COMPILE = object()


class CUDAGraphMode:
    NONE = object()
    PIECEWISE = object()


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


def _install_vllm_config(monkeypatch):
    module = ModuleType("vllm.config")
    module.CompilationMode = CompilationMode
    module.CUDAGraphMode = CUDAGraphMode
    _install_module(monkeypatch, module.__name__, module)


@pytest.fixture(autouse=True)
def _isolate_config_state(monkeypatch):
    _load_under_test()
    monkeypatch.delenv(_ENV, raising=False)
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


def _build_configs(
    sizes,
    *,
    is_hybrid=True,
    is_moe=True,
    mode=CompilationMode.VLLM_COMPILE,
    cudagraph_mode=CUDAGraphMode.PIECEWISE,
):
    model_config = SimpleNamespace(is_hybrid=is_hybrid, is_moe=is_moe)
    compilation_config = SimpleNamespace(
        mode=mode,
        cudagraph_mode=cudagraph_mode,
        cudagraph_capture_sizes=list(sizes),
        max_cudagraph_capture_size=max(sizes) if sizes else None,
    )
    return model_config, compilation_config


def test_default_capture_sizes_cover_vllm_range():
    sizes = platform_config._default_capture_sizes()

    assert sizes == sorted(set(sizes))
    assert sizes[0] == 1
    assert sizes[-1] == 512
    for expected in (2, 4, 8, 248, 256, 384, 512):
        assert expected in sizes


def test_adjust_returns_for_missing_config_objects():
    platform_config.adjust_compilation_config_for_gcu(None, None)
    platform_config.adjust_compilation_config_for_gcu(SimpleNamespace(), None)


def test_adjust_returns_when_vllm_config_is_unavailable(monkeypatch):
    monkeypatch.delitem(sys.modules, "vllm.config", raising=False)
    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    model_config, compilation_config = _build_configs([1, 2, 4, 8, 16, 32])

    platform_config.adjust_compilation_config_for_gcu(model_config, compilation_config)

    assert compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8, 16, 32]
    assert compilation_config.max_cudagraph_capture_size == 32


def test_adjust_returns_when_model_is_not_hybrid(monkeypatch):
    _install_vllm_config(monkeypatch)
    model_config, compilation_config = _build_configs([1, 2, 4], is_hybrid=False)

    platform_config.adjust_compilation_config_for_gcu(model_config, compilation_config)

    assert compilation_config.cudagraph_capture_sizes == [1, 2, 4]


def test_adjust_returns_when_model_is_not_moe(monkeypatch):
    _install_vllm_config(monkeypatch)
    model_config, compilation_config = _build_configs([1, 2, 4], is_moe=False)

    platform_config.adjust_compilation_config_for_gcu(model_config, compilation_config)

    assert compilation_config.cudagraph_capture_sizes == [1, 2, 4]


def test_adjust_returns_for_compilation_mode_none(monkeypatch):
    _install_vllm_config(monkeypatch)
    model_config, compilation_config = _build_configs(
        [1, 2, 4], mode=CompilationMode.NONE
    )

    platform_config.adjust_compilation_config_for_gcu(model_config, compilation_config)

    assert compilation_config.cudagraph_capture_sizes == [1, 2, 4]


@pytest.mark.parametrize("cudagraph_mode", [None, CUDAGraphMode.NONE])
def test_adjust_returns_when_replay_already_disabled(monkeypatch, cudagraph_mode):
    _install_vllm_config(monkeypatch)
    model_config, compilation_config = _build_configs(
        [1, 2, 4], cudagraph_mode=cudagraph_mode
    )

    platform_config.adjust_compilation_config_for_gcu(model_config, compilation_config)

    assert compilation_config.cudagraph_capture_sizes == [1, 2, 4]
    assert compilation_config.cudagraph_mode is cudagraph_mode


def test_adjust_returns_for_empty_capture_sizes(monkeypatch):
    _install_vllm_config(monkeypatch)
    model_config, compilation_config = _build_configs([])

    platform_config.adjust_compilation_config_for_gcu(model_config, compilation_config)

    assert compilation_config.cudagraph_capture_sizes == []


@pytest.mark.parametrize("sizes", [[512], [1, 256, 512], [1, 2, 1024]])
def test_adjust_returns_when_cap_reaches_512(monkeypatch, sizes):
    _install_vllm_config(monkeypatch)
    model_config, compilation_config = _build_configs(sizes)

    platform_config.adjust_compilation_config_for_gcu(model_config, compilation_config)

    assert compilation_config.cudagraph_capture_sizes == sizes
    assert compilation_config.max_cudagraph_capture_size == max(sizes)


def test_adjust_keep_cap_disables_replay_and_warns(monkeypatch):
    _install_vllm_config(monkeypatch)
    monkeypatch.setenv(_ENV, "1")
    model_config, compilation_config = _build_configs([1, 2, 4, 8, 16, 32])

    with _captured_logger_records(platform_config.logger) as stream:
        platform_config.adjust_compilation_config_for_gcu(
            model_config, compilation_config
        )

    assert compilation_config.cudagraph_mode is CUDAGraphMode.NONE
    assert compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8, 16, 32]
    assert compilation_config.max_cudagraph_capture_size == 32
    assert "capture sizes are capped" in stream.getvalue()


def test_adjust_extends_capture_coverage_and_warns(monkeypatch):
    _install_vllm_config(monkeypatch)
    model_config, compilation_config = _build_configs([1, 2, 4, 8, 16, 32])

    with _captured_logger_records(platform_config.logger) as stream:
        platform_config.adjust_compilation_config_for_gcu(
            model_config, compilation_config
        )

    expected = sorted(
        set(platform_config._default_capture_sizes() + [1, 2, 4, 8, 16, 32])
    )
    assert compilation_config.cudagraph_capture_sizes == expected
    assert compilation_config.max_cudagraph_capture_size == expected[-1] == 512
    assert compilation_config.cudagraph_mode is CUDAGraphMode.PIECEWISE
    assert "extending capture coverage" in stream.getvalue()
