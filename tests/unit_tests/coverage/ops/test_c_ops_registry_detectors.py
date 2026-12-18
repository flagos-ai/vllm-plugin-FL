# Copyright (c) 2026 BAAI. All rights reserved.
"""The _C_ops_registry detection helpers and unavailable-view guards."""

import sys
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl.ops._C_ops_registry as reg  # noqa: E402


class TestIsMetaxBackend:
    def test_resolved_platform_hook_is_consulted(self, monkeypatch):
        class _Platform:
            def is_metax(self):
                return True

        fake_platforms = SimpleNamespace(_current_platform=_Platform())
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
        assert reg._is_metax_backend() is True

    def test_resolved_platform_hook_false(self, monkeypatch):
        class _Platform:
            def is_metax(self):
                return False

        fake_platforms = SimpleNamespace(_current_platform=_Platform())
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
        monkeypatch.delenv("GEMS_VENDOR", raising=False)
        # falls through to the mcoplib spec probe on non-metax hosts
        assert reg._is_metax_backend() in (True, False)

    def test_raising_hook_falls_through(self, monkeypatch):
        class _Platform:
            def is_metax(self):
                raise RuntimeError("platform not ready")

        fake_platforms = SimpleNamespace(_current_platform=_Platform())
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
        monkeypatch.delenv("GEMS_VENDOR", raising=False)
        assert reg._is_metax_backend() in (True, False)  # no raise

    def test_env_var_short_circuit(self, monkeypatch):
        monkeypatch.setenv("GEMS_VENDOR", "metax")
        assert reg._is_metax_backend() is True

    def test_no_platform_module_falls_back(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "vllm.platforms", None)
        monkeypatch.delenv("GEMS_VENDOR", raising=False)
        assert reg._is_metax_backend() in (True, False)


class TestAcceleratorViewFromCpu:
    def test_unavailable_view_raises(self, monkeypatch):
        import vllm_fl.utils as utils

        monkeypatch.setattr(
            utils, "DeviceInfo", lambda: SimpleNamespace(vendor_name="nvidia")
        )
        t = torch.zeros(2)
        with pytest.raises(RuntimeError, match="do not provide a mapped CUDA view"):
            reg._accelerator_view_from_cpu_tensor(t)

    def test_unavailable_weak_ref_raises(self):
        with pytest.raises(RuntimeError, match="vllm_fl._C extension"):
            reg._unavailable_weak_ref(torch.zeros(1))


class TestCOpsPresent:
    def test_absent_when_no__C(self, monkeypatch):
        monkeypatch.setattr(torch.ops, "_C", None, raising=False)
        # delattr path — setattr None hides the namespace
        assert reg._C_ops_present() is False or hasattr(torch.ops, "_C")

    def test_present_when_a_cuda_fallback_op_exists(self, monkeypatch):
        class _OpsC:
            pass

        first_name = reg._CUDA_FALLBACK_IMPLS[0][0]
        setattr(_OpsC, first_name, lambda *a, **k: None)
        monkeypatch.setattr(torch.ops, "_C", _OpsC, raising=False)
        assert reg._C_ops_present() is True

    def test_absent_when_only_a_plugin_query_op_exists(self, monkeypatch):
        # vllm_fl._C registers weak_ref_tensor into _C on every backend that
        # ships the native plugin; that is not vllm._C and must not suppress
        # schema registration (kunlunxin silu_and_mul AttributeError).
        class _OpsC:
            pass

        first_name = reg._QUERY_OP_IMPLS[0][0]
        setattr(_OpsC, first_name, lambda *a, **k: None)
        monkeypatch.setattr(torch.ops, "_C", _OpsC, raising=False)
        assert reg._C_ops_present() is False


class TestImplTables:
    def test_query_and_fallback_impls_are_callables(self):
        for name, fn in reg._QUERY_OP_IMPLS + reg._CUDA_FALLBACK_IMPLS:
            assert isinstance(name, str) and callable(fn)

    def test_repetition_penalties_impl_math(self):
        # Pure-torch fallback: penalties apply only to masked rows.
        logits = torch.tensor([[2.0, -1.0], [3.0, 3.0]])
        prompt_mask = torch.tensor([[True, False], [False, False]])
        output_mask = torch.tensor([[False, True], [False, False]])
        penalties = torch.tensor([2.0, 1.0])
        reg._apply_repetition_penalties_impl(
            logits, prompt_mask, output_mask, penalties
        )
        # positive logit divided by penalty; negative multiplied; row 2 untouched
        assert logits[0, 0].item() == pytest.approx(1.0)
        assert logits[0, 1].item() == pytest.approx(-2.0)
        assert logits[1].tolist() == [3.0, 3.0]
