# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: compilation graph weak-ref recursion.

``vllm_fl/compilation/graph.py`` (160 missing statements) is mostly the
NPU/GCU weak-ref recursion helpers and the platform graph class
selection. The recursions are pure data-structure transformations and
run verbatim on CPU; only the device-type dispatch arms need doubles.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

graph_mod = pytest.importorskip("vllm_fl.compilation.graph")

import vllm_fl.compilation.graph as g


class TestWeakRefNpuTensorsStage4:
    def test_list_passthrough(self):
        result = g._weak_ref_npu_tensors([1, "a", 2.5])
        assert result == [1, "a", 2.5]

    def test_tuple_passthrough(self):
        result = g._weak_ref_npu_tensors((1, 2))
        assert result == (1, 2)
        assert isinstance(result, tuple)

    def test_dict_passthrough(self):
        result = g._weak_ref_npu_tensors({"a": 1})
        assert result == {"a": 1}

    def test_nested_structures(self):
        result = g._weak_ref_npu_tensors({"k": [1, (2, 3)]})
        assert result == {"k": [1, (2, 3)]}

    def test_cpu_tensor_returns_self(self):
        t = torch.ones(3)
        # _weak_ref_npu_tensor returns the value untouched on non-NPU
        assert g._weak_ref_npu_tensor(t) is t

    def test_intermediate_tensors_recursed(self):
        from vllm.sequence import IntermediateTensors

        it = IntermediateTensors({"a": torch.ones(2)})
        result = g._weak_ref_npu_tensors(it)
        assert isinstance(result, IntermediateTensors)
        assert set(result.tensors) == {"a"}


class TestWeakRefGcuTensorsStage4:
    def test_cpu_tensor_passthrough(self):
        t = torch.ones(3)
        assert g._weak_ref_gcu_tensor(t) is t

    def test_gcu_tensor_without_primitives_raises(self, monkeypatch):
        import types

        # a torch_gcu stub with none of the required _C constructors
        stub = types.ModuleType("torch_gcu")
        monkeypatch.setitem(sys.modules, "torch_gcu", stub)
        fake = Mock(spec=torch.Tensor)
        fake.device = NS(type="gcu")
        fake.untyped_storage = Mock(
            return_value=NS(nbytes=lambda: 8, data_ptr=lambda: 0x1234)
        )
        fake.shape = (2,)
        fake.stride = (1,)
        fake.dtype = torch.float32
        fake.is_conj = lambda: False
        fake.is_neg = lambda: False
        # neither torch._C nor the stub exposes constructors: probe raises
        with pytest.raises(RuntimeError, match="weak references require"):
            g._weak_ref_gcu_tensor(fake)

    def test_recursion_container_kinds(self):
        assert g._weak_ref_gcu_tensors([1, 2]) == [1, 2]
        assert g._weak_ref_gcu_tensors((1,)) == (1,)
        assert g._weak_ref_gcu_tensors({"x": 1}) == {"x": 1}

    def test_intermediate_tensors_recursed(self):
        from vllm.sequence import IntermediateTensors

        it = IntermediateTensors({"a": torch.ones(2)})
        result = g._weak_ref_gcu_tensors(it)
        assert isinstance(result, IntermediateTensors)


class TestGraphClassSelectionStage4:
    def test_current_platform_resolves_a_graph_class(self):
        # Graph.graph is selected from the host platform's device_type at
        # import time (cuda -> CUDAGraph, musa -> MUSAGraph, ...); assert it
        # resolved to a concrete graph class rather than hard-coding CUDA.
        assert isinstance(g.Graph.graph, type)
        assert g.Graph.graph.__name__.endswith("Graph")

    def test_reexport_alias_present(self):
        # CUDAGraphStat compatibility re-export exists
        assert hasattr(g, "CUDAGraphStat")
