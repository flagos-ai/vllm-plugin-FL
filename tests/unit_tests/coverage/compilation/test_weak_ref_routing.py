# Copyright (c) 2026 BAAI. All rights reserved.
"""weak_ref_tensors vendor routing and graph-class selection on CPU."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")
try:
    import vllm_fl.compilation.graph as graph_mod  # noqa: E402
except NotImplementedError:
    pytest.skip(
        "graph module requires an accelerator-shaped platform", allow_module_level=True
    )


def _platform(monkeypatch, device_type="cuda", vendor="nvidia"):
    stub = SimpleNamespace(device_type=device_type, vendor_name=vendor)
    monkeypatch.setattr(graph_mod, "current_platform", stub)
    return stub


class TestWeakRefTensorsRouting:
    def test_metax_routes_to_metax_weak_ref(self, monkeypatch):
        _platform(monkeypatch, "cuda", "metax")
        seen = []
        monkeypatch.setattr(
            graph_mod, "_weak_ref_metax_tensors", lambda v: seen.append(v) or "metax"
        )
        assert graph_mod.weak_ref_tensors("value") == "metax"
        assert seen == ["value"]

    def test_iluvatar_routes_to_vendor_weak_ref(self, monkeypatch):
        _platform(monkeypatch, "cuda", "iluvatar")
        fake = ModuleType("vllm_fl.dispatch.backends.vendor.iluvatar.graph")
        fake._weak_ref_iluvatar_tensors = lambda v: "iluvatar-weak"
        parents = [
            "vllm_fl.dispatch.backends.vendor.iluvatar.graph",
            "vllm_fl.dispatch.backends.vendor.iluvatar",
            "vllm_fl.dispatch.backends.vendor",
            "vllm_fl.dispatch.backends",
        ]
        saved = {n: sys.modules.get(n) for n in parents}
        for n in parents:
            sys.modules[n] = fake if n.endswith(".graph") else ModuleType(n)
        try:
            assert graph_mod.weak_ref_tensors("value") == "iluvatar-weak"
        finally:
            for n, mod in saved.items():
                if mod is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = mod

    def test_npu_routes_to_npu_weak_ref(self, monkeypatch):
        _platform(monkeypatch, "npu", "ascend")
        seen = []
        monkeypatch.setattr(
            graph_mod, "_weak_ref_npu_tensors", lambda v: seen.append(v) or "npu-weak"
        )
        assert graph_mod.weak_ref_tensors("value") == "npu-weak"

    def test_gcu_routes_to_gcu_weak_ref(self, monkeypatch):
        _platform(monkeypatch, "gcu", "enflame")
        seen = []
        monkeypatch.setattr(
            graph_mod, "_weak_ref_gcu_tensors", lambda v: seen.append(v) or "gcu-weak"
        )
        assert graph_mod.weak_ref_tensors("value") == "gcu-weak"

    def test_generic_platform_uses_upstream(self, monkeypatch):
        _platform(monkeypatch, "cuda", "nvidia")
        assert graph_mod.weak_ref_tensors(torch.zeros(2)) is not None

    def test_upstream_failure_returns_value(self, monkeypatch):
        _platform(monkeypatch, "cuda", "nvidia")

        def boom(value):
            raise ImportError("no weak refs here")

        import vllm.utils.torch_utils as tu

        monkeypatch.setattr(tu, "weak_ref_tensors", boom)
        # The except arm falls back to the raw value.
        sentinel = object()
        assert graph_mod.weak_ref_tensors(sentinel) is sentinel


class TestNpuWeakRefPrimitives:
    """The device gate (value.device.type == "npu") routes tensors; on CPU
    hosts plain tensors take the identity arm, and containers recurse."""

    def test_cpu_tensor_is_identity(self):
        t = torch.zeros(2)
        assert graph_mod._weak_ref_npu_tensor(t) is t

    def test_recursive_containers(self):
        inner = torch.zeros(1)
        out = graph_mod._weak_ref_npu_tensors({"k": [inner, (inner,), {"n": inner}]})
        assert isinstance(out, dict)
        assert out["k"][0] is inner
        assert isinstance(out["k"][1], tuple)

    def test_intermediate_tensors_passthrough(self):
        from vllm.sequence import IntermediateTensors

        it = IntermediateTensors({"a": torch.zeros(1)})
        out = graph_mod._weak_ref_npu_tensors(it)
        assert isinstance(out, IntermediateTensors)


class TestGraphClassSelection:
    def test_graph_class_is_concrete(self):
        assert isinstance(graph_mod.Graph.graph, type)

    def test_graph_stat_reexport(self):
        assert hasattr(graph_mod, "CUDAGraphStat")


class TestGcuWeakRefPrimitives:
    """The gcu device gate (value.device.type == "gcu") routes tensors; on
    CPU hosts the identity arm runs, and recursion is shared with npu."""

    def test_cpu_tensor_is_identity(self):
        t = torch.zeros(2)
        assert graph_mod._weak_ref_gcu_tensor(t) is t

    def test_recursive_containers(self):
        inner = torch.zeros(1)
        out = graph_mod._weak_ref_gcu_tensors([inner, (inner,), {"k": inner}])
        assert out[0] is inner and isinstance(out[1], tuple)
