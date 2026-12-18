# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU graph-support hooks in ``vllm_fl.compilation.graph``.

The module is imported lazily (only when graph capture is requested), so the
lpu branch is exercised here without enabling graph mode anywhere.
"""

import sys
from importlib import import_module
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


@pytest.fixture
def fake_evas_launcher(monkeypatch):
    """Mock the EVAS Triton launcher so the hook probes run off LPU."""
    package = ModuleType("triton.backends.evas")
    package.__path__ = []
    launcher = ModuleType("triton.backends.evas.launcher")
    package.launcher = launcher
    monkeypatch.setitem(sys.modules, "triton.backends.evas", package)
    monkeypatch.setitem(sys.modules, "triton.backends.evas.launcher", launcher)
    return launcher


def test_module_imports_and_capture_stream_uses_device_stream(monkeypatch):
    graph_module = import_module("vllm_fl.compilation.graph")

    active_stream = object()
    device_fn = SimpleNamespace(current_stream=MagicMock(return_value=active_stream))
    stale_stream = MagicMock(return_value=object())
    monkeypatch.setattr(graph_module.current_platform, "device_type", "lpu")
    monkeypatch.setattr(graph_module.current_platform, "torch_device_fn", device_fn)
    monkeypatch.setattr(graph_module, "current_stream", stale_stream)

    assert graph_module._graph_capture_stream() is active_stream
    stale_stream.assert_not_called()


@pytest.mark.gpu
def test_graph_class_selects_lpugraph_on_lpu():
    if not hasattr(getattr(torch, "lpu", None), "LPUGraph"):
        pytest.skip("torch.lpu.LPUGraph is not available")
    graph_module = import_module("vllm_fl.compilation.graph")
    assert graph_module.Graph.graph is torch.lpu.LPUGraph


def test_clear_all_graphs_releases_pinned_modules_when_hook_exists(
    monkeypatch, fake_evas_launcher
):
    graph_module = import_module("vllm_fl.compilation.graph")
    evas_graph = import_module("vllm_fl.dispatch.backends.vendor.evas.graph")
    launcher = fake_evas_launcher

    called = []
    monkeypatch.setattr(
        launcher, "unpin_graph_modules", lambda: called.append(True), raising=False
    )

    wrapper = object.__new__(evas_graph.LPUGraphWrapper)
    wrapper.concrete_graph_entries = {}
    monkeypatch.setattr(graph_module.GraphWrapper, "_all_instances", [wrapper])
    graph_module.GraphWrapper.clear_all_graphs()
    assert called == [True]


def test_clear_all_graphs_tolerates_missing_unpin_hook(monkeypatch, fake_evas_launcher):
    graph_module = import_module("vllm_fl.compilation.graph")
    evas_graph = import_module("vllm_fl.dispatch.backends.vendor.evas.graph")
    launcher = fake_evas_launcher

    monkeypatch.delattr(launcher, "unpin_graph_modules", raising=False)

    wrapper = object.__new__(evas_graph.LPUGraphWrapper)
    wrapper.concrete_graph_entries = {}
    monkeypatch.setattr(graph_module.GraphWrapper, "_all_instances", [wrapper])
    graph_module.GraphWrapper.clear_all_graphs()  # must not raise
