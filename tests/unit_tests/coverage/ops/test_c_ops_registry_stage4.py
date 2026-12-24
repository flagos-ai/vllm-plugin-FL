# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: _C_ops_registry fallbacks and probes.

The registry module's fallback implementations are pure torch math
(``_apply_repetition_penalties_impl``) and boolean probes
(``_is_metax_backend`` resolution chain, ``_C_ops_present``). All execute
verbatim on CPU.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

reg_mod = pytest.importorskip("vllm_fl.ops._C_ops_registry")

import vllm_fl.ops._C_ops_registry as reg


class TestApplyRepetitionPenaltiesStage4:
    def _run(self, logits, prompt_mask, output_mask, penalties):
        reg._apply_repetition_penalties_impl(
            logits, prompt_mask, output_mask, penalties
        )
        return logits

    def test_positive_logits_divided(self):
        # positive logits get 1/penalty; penalty 2.0 halves them
        logits = torch.tensor([[2.0, 4.0]])
        mask = torch.tensor([[True, False]])
        out = self._run(logits, mask, torch.zeros_like(mask), torch.tensor([2.0]))
        assert out[0, 0].item() == pytest.approx(1.0)
        assert out[0, 1].item() == pytest.approx(4.0)  # unmasked unchanged

    def test_negative_logits_multiplied(self):
        logits = torch.tensor([[-2.0]])
        mask = torch.tensor([[True]])
        out = self._run(logits, mask, torch.zeros_like(mask), torch.tensor([2.0]))
        assert out[0, 0].item() == pytest.approx(-4.0)

    def test_output_mask_also_penalizes(self):
        logits = torch.tensor([[6.0]])
        out = self._run(
            logits,
            torch.zeros_like(logits, dtype=torch.bool),
            torch.tensor([[True]]),
            torch.tensor([3.0]),
        )
        assert out[0, 0].item() == pytest.approx(2.0)

    def test_penalty_one_is_identity(self):
        logits = torch.tensor([[5.0, -5.0]])
        mask = torch.ones_like(logits, dtype=torch.bool)
        out = self._run(logits, mask, torch.zeros_like(mask), torch.tensor([1.0]))
        assert out[0].tolist() == [5.0, -5.0]

    def test_per_request_penalties_broadcast(self):
        logits = torch.tensor([[10.0, 10.0], [10.0, 10.0]])
        mask = torch.ones_like(logits, dtype=torch.bool)
        out = self._run(logits, mask, torch.zeros_like(mask), torch.tensor([1.0, 5.0]))
        assert out[0, 0].item() == pytest.approx(10.0)
        assert out[1, 0].item() == pytest.approx(2.0)


class TestUnavailableProbesStage4:
    def test_unavailable_cuda_view_raises(self):
        with pytest.raises(RuntimeError, match="empty builds"):
            reg._unavailable_cuda_view(torch.ones(2))

    def test_unavailable_weak_ref_raises(self):
        with pytest.raises(RuntimeError, match="weak references require"):
            reg._unavailable_weak_ref(torch.ones(2))


class TestIsMetaxBackendStage4:
    def test_gems_vendor_metax_env(self, monkeypatch):
        monkeypatch.setenv("GEMS_VENDOR", "metax")
        monkeypatch.setitem(sys.modules, "vllm.platforms", NS(_current_platform=None))
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        assert reg._is_metax_backend() is True

    def test_resolved_platform_hook(self, monkeypatch):
        # the resolved platform object's class carries the is_metax hook
        # (instance-method shape, matching vLLM's real Platform hooks)

        class FakePlatform:
            def is_metax(self):
                return True

        fake_module = NS(_current_platform=FakePlatform())
        saved = sys.modules.get("vllm.platforms")
        sys.modules["vllm.platforms"] = fake_module
        try:
            assert reg._is_metax_backend() is True
        finally:
            if saved is None:
                del sys.modules["vllm.platforms"]
            else:
                sys.modules["vllm.platforms"] = saved

    def test_none_conditions_false(self, monkeypatch):
        monkeypatch.setenv("GEMS_VENDOR", "kunlunxin")
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        assert reg._is_metax_backend() is False


class TestC_OpsPresentStage4:
    def test_returns_bool(self):
        result = reg._C_ops_present()
        assert isinstance(result, bool)


class TestQueryOpImplsTableStage4:
    def test_cutlass_probes_answer_false(self):
        for name, impl in reg._QUERY_OP_IMPLS:
            if name.startswith("cutlass"):
                assert impl(cap=90) is False

    def test_fallback_table_carries_repetition_penalties(self):
        names = [n for n, _ in reg._CUDA_FALLBACK_IMPLS]
        assert "apply_repetition_penalties_" in names
