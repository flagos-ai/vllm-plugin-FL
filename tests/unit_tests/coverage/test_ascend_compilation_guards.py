# Copyright (c) 2026 BAAI. All rights reserved.

"""Guard contracts for the Ascend compilation patch entry point.

``_configure_ascend_compilation``
(vllm_fl/dispatch/backends/vendor/ascend/patches/compilation.py) shapes
the compilation config for ordinary Ascend FULL decode graphs. Its
validation paths are plain argument checks that need no NPU, but only the
option-dict validation and the success paths run in the existing suite.
The remaining guards are pinned here: the ``ASCEND_LAUNCH_BLOCKING``
environment conflict, graph modes outside NONE/FULL_DECODE_ONLY,
ubatching, compilation modes outside NONE/VLLM_COMPILE and the Inductor
backend rejection.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_SOURCE = (
    Path(__file__).parents[3]
    / "vllm_fl/dispatch/backends/vendor/ascend/patches/compilation.py"
)


def _fake_module(monkeypatch, name, **attributes):
    """Register a fake leaf module under its absolute import name."""
    module = ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    monkeypatch.setitem(sys.modules, name, module)
    parent_name, _, child = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None:
        monkeypatch.setattr(parent, child, module, raising=False)
    return module


@pytest.fixture
def configure(monkeypatch):
    """Load the compilation patch with stubbed vLLM config symbols."""
    graph_modes = SimpleNamespace(NONE="none", FULL_DECODE_ONLY="decode")
    compile_modes = SimpleNamespace(NONE="none", VLLM_COMPILE="vllm")
    _fake_module(
        monkeypatch,
        "vllm.config",
        CUDAGraphMode=graph_modes,
        CompilationMode=compile_modes,
    )
    _fake_module(monkeypatch, "vllm.envs", VLLM_USE_BREAKABLE_CUDAGRAPH=False)
    spec = importlib.util.spec_from_file_location("_ascend_compilation_guards", _SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._configure_ascend_compilation


def _vllm_config(
    *,
    cudagraph_mode="decode",
    compilation_mode="vllm",
    use_ubatching=False,
    backend=None,
):
    return SimpleNamespace(
        additional_config={"ascend_compilation_config": {}},
        use_v2_model_runner=False,
        model_config=SimpleNamespace(enforce_eager=False),
        parallel_config=SimpleNamespace(use_ubatching=use_ubatching),
        compilation_config=SimpleNamespace(
            mode=compilation_mode,
            cudagraph_mode=cudagraph_mode,
            backend=backend,
            pass_config=SimpleNamespace(),
        ),
    )


def test_launch_blocking_environment_rejects_graphs(configure, monkeypatch):
    monkeypatch.setenv("ASCEND_LAUNCH_BLOCKING", "1")
    config = _vllm_config()

    with pytest.raises(ValueError, match="ASCEND_LAUNCH_BLOCKING=1"):
        configure(config)

    # The guard fires before any compilation option is rewritten.
    compilation = config.compilation_config
    assert compilation.mode == "vllm"
    assert compilation.backend is None
    assert not hasattr(compilation, "use_inductor")


@pytest.mark.parametrize("cudagraph_mode", ["piecewise", "full_and_piecewise"])
def test_non_decode_graph_modes_rejected(configure, cudagraph_mode):
    config = _vllm_config(cudagraph_mode=cudagraph_mode)

    with pytest.raises(NotImplementedError, match="NONE or FULL_DECODE_ONLY"):
        configure(config)

    assert config.compilation_config.mode == "vllm"


def test_ubatching_rejected_for_full_decode_graphs(configure):
    config = _vllm_config(use_ubatching=True)

    with pytest.raises(NotImplementedError, match="do not support ubatching"):
        configure(config)

    assert config.compilation_config.mode == "vllm"


@pytest.mark.parametrize("compilation_mode", ["piecewise", "full"])
def test_unsupported_compilation_modes_rejected(configure, compilation_mode):
    config = _vllm_config(compilation_mode=compilation_mode)

    with pytest.raises(NotImplementedError, match="VLLM_COMPILE or NONE"):
        configure(config)

    assert config.compilation_config.backend is None


def test_inductor_backend_rejected(configure, monkeypatch):
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    config = _vllm_config(backend="inductor")

    with pytest.raises(ValueError, match="backend='eager'"):
        configure(config)

    # The rejection happens before the eager backend is installed.
    assert config.compilation_config.backend == "inductor"
    assert not hasattr(config.compilation_config, "use_inductor")
