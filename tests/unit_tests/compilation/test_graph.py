# Copyright (c) 2025 BAAI. All rights reserved.

"""
Tests for compilation graph module.
"""

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


class TestGraphOptions:
    """Test GraphOptions dataclass."""

    def test_default_values(self):
        from vllm_fl.compilation.graph import GraphOptions

        options = GraphOptions()

        assert options.debug_log_enable is True
        assert options.gc_disable is False
        assert options.weak_ref_output is True

    def test_custom_values(self):
        from vllm_fl.compilation.graph import GraphOptions

        options = GraphOptions(
            debug_log_enable=False,
            gc_disable=True,
            weak_ref_output=False,
        )

        assert options.debug_log_enable is False
        assert options.gc_disable is True
        assert options.weak_ref_output is False


class TestGraphEntry:
    """Test GraphEntry dataclass."""

    def test_default_values(self):
        from vllm_fl.compilation.graph import GraphEntry

        mock_batch_desc = MagicMock()

        entry = GraphEntry(batch_descriptor=mock_batch_desc)

        assert entry.batch_descriptor is mock_batch_desc
        assert entry.graph is None
        assert entry.output is None
        assert entry.input_addresses is None
        assert entry.input_tensors is None


class TestCopyGraphInputs:
    def test_copies_changed_addresses(self):
        from vllm_fl.compilation.graph import _copy_graph_inputs

        static = torch.zeros(4)
        runtime = torch.arange(4, dtype=static.dtype)

        _copy_graph_inputs([static], [runtime])

        torch.testing.assert_close(static, runtime)

    def test_rejects_metadata_changes(self):
        from vllm_fl.compilation.graph import _copy_graph_inputs

        with pytest.raises(RuntimeError, match="metadata changed"):
            _copy_graph_inputs([torch.zeros(4)], [torch.zeros(5)])


def test_shared_full_bucket(monkeypatch):
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import (
        BatchDescriptor,
        ForwardContext,
        get_forward_context,
        override_forward_context,
    )

    from vllm_fl.compilation import graph

    monkeypatch.setattr(graph, "Graph", SimpleNamespace(graph=lambda: MagicMock()))
    monkeypatch.setattr(graph, "validate_cudagraph_capturing_enabled", lambda: None)
    monkeypatch.setattr(graph, "set_graph_pool_id", lambda pool: None)
    monkeypatch.setattr(graph, "weak_ref_tensors", lambda value: value)
    monkeypatch.setattr(
        graph,
        "current_platform",
        SimpleNamespace(
            device_type="cuda",
            get_global_graph_pool=object,
            torch_device_fn=SimpleNamespace(
                graph=lambda *args, **kwargs: nullcontext()
            ),
        ),
    )
    descriptor = BatchDescriptor(num_tokens=2, num_reqs=2)
    uniform = replace(descriptor, uniform=True)
    native = object()
    prepare = MagicMock(return_value=native)
    packed = SimpleNamespace(prepare_uniform_decode=prepare, use_uniform_decode=False)
    separate = SimpleNamespace(prepare_uniform_decode=object, use_uniform_decode=False)
    other = object()
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={
            "first": packed,
            "second": packed,
            "third": separate,
            "other": other,
        },
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
        batch_descriptor=descriptor,
    )
    calls = []

    def forward():
        active = get_forward_context()
        assert active.moe_layer_index == 0
        active.moe_layer_index += 1
        assert active.attn_metadata["other"] is other
        assert active.attn_metadata["first"] is active.attn_metadata["second"]
        calls.append(active.batch_descriptor)
        return active.attn_metadata["first"]

    config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_copy_inputs=False)
    )
    wrapper = graph.GraphWrapper(forward, config, CUDAGraphMode.FULL)
    entry = graph.GraphEntry(descriptor)
    wrapper.graph_runtime = object()
    wrapper._capture_uniform_decode(entry, context, (), {})
    prepare.assert_not_called()
    wrapper.graph_runtime = None
    with override_forward_context(context):
        assert wrapper() is packed
        assert calls == [uniform, uniform, descriptor]
        assert wrapper() is packed
        decode = SimpleNamespace(use_uniform_decode=True)
        context.attn_metadata.update(first=decode, second=decode)
        with pytest.raises(RuntimeError, match="Inconsistent FULL decode"):
            wrapper()
        context.attn_metadata["third"] = decode
        assert wrapper() is native
    prepare.assert_called_once_with()
    entries = wrapper.concrete_graph_entries
    assert entries[descriptor].uniform_layers == ("first", "third")
    for entry in entries.values():
        entry.graph.replay.assert_called_once()
    wrapper.clear_graphs()
    assert not entries


class TestGraphWrapperInputCopy:
    @pytest.mark.parametrize(
        (
            "device_type",
            "tensor_parallel_size",
            "runtime_mode",
            "global_copy",
            "expected",
        ),
        [
            ("musa", 2, "PIECEWISE", False, True),
            ("musa", 1, "PIECEWISE", False, False),
            ("musa", 2, "FULL", False, False),
            ("cuda", 2, "PIECEWISE", False, False),
            ("cuda", 1, "FULL", True, True),
        ],
    )
    def test_musa_tp_piecewise_copies_segment_inputs(
        self,
        monkeypatch,
        device_type,
        tensor_parallel_size,
        runtime_mode,
        global_copy,
        expected,
    ):
        from vllm.config import CUDAGraphMode

        import vllm_fl.compilation.graph as graph_module

        monkeypatch.setattr(
            graph_module.current_platform,
            "device_type",
            device_type,
        )
        monkeypatch.setattr(
            graph_module.current_platform,
            "get_global_graph_pool",
            lambda: None,
        )
        config = MagicMock()
        config.compilation_config.cudagraph_copy_inputs = global_copy
        config.parallel_config.tensor_parallel_size = tensor_parallel_size

        wrapper = graph_module.GraphWrapper(
            MagicMock(),
            config,
            getattr(CUDAGraphMode, runtime_mode),
        )

        assert wrapper._copy_inputs is expected
