# Copyright (c) 2026 BAAI. All rights reserved.

"""Unit tests for the T-Head Mamba cudagraph fallback."""

from types import SimpleNamespace

import pytest

from vllm.config.compilation import CompilationConfig, CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport


@pytest.fixture
def installed(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.thead.patches import compilation

    original = CompilationConfig.resolve_cudagraph_mode_and_sizes
    monkeypatch.setattr(compilation, "_STATE", {"installed": False})
    compilation.install_thead_compilation_patches()
    yield compilation
    CompilationConfig.resolve_cudagraph_mode_and_sizes = original
    compilation._STATE["installed"] = False


def _resolve(
    cfg,
    *,
    max_num_reqs=1024,
    num_blocks=816,
    is_profiling=False,
):
    return cfg.resolve_cudagraph_mode_and_sizes(
        AttentionCGSupport.ALWAYS,
        "DummyBackend",
        1,
        use_v2_model_runner=True,
        kv_cache_config=SimpleNamespace(has_mamba_layers=True, num_blocks=num_blocks),
        max_num_reqs=max_num_reqs,
        is_profiling=is_profiling,
        piecewise_capture_available=True,
    )


def test_mamba_full_graph_downgrades_to_piecewise(installed):
    cfg = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE)

    assert _resolve(cfg) == CUDAGraphMode.PIECEWISE
    assert cfg.cudagraph_mode == CUDAGraphMode.PIECEWISE


def test_mamba_full_without_piecewise_downgrades_to_none(installed):
    cfg = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL)

    assert _resolve(cfg) == CUDAGraphMode.NONE
    assert cfg.cudagraph_mode == CUDAGraphMode.NONE


def test_mamba_full_graph_kept_when_blocks_suffice(installed):
    cfg = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE)

    assert _resolve(cfg, max_num_reqs=512, num_blocks=816) == (
        CUDAGraphMode.FULL_AND_PIECEWISE
    )


def test_mamba_full_graph_kept_while_profiling(installed):
    cfg = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE)

    assert _resolve(cfg, is_profiling=True) == CUDAGraphMode.FULL_AND_PIECEWISE


def test_install_is_idempotent(installed):
    current = CompilationConfig.resolve_cudagraph_mode_and_sizes
    installed._STATE["installed"] = False
    installed.install_thead_compilation_patches()

    assert CompilationConfig.resolve_cudagraph_mode_and_sizes is current
