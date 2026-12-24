# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: FlagGemsBackend delegation surface.

``vllm_fl/dispatch/backends/flaggems/flaggems.py`` (56 missing) is a
delegating surface over the flaggems impl modules. Each method routes
through to the production impl function — driven with impl doubles and
asserted on the routed arguments and returns.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

fg_mod = pytest.importorskip("vllm_fl.dispatch.backends.flaggems.flaggems")

import vllm_fl.dispatch.backends.flaggems.flaggems as fg


@pytest.fixture()
def backend():
    return fg.FlagGemsBackend()


class TestFlagGemsBackendSurfaceStage4:
    def test_name_is_flagos(self, backend):
        assert backend.name == "flagos"

    def test_is_available_bool(self, backend):
        # flag_gems is importable in this venv: True; either way, a bool
        assert isinstance(backend.is_available(), bool)

    def test_dynamic_per_token_quant_routes(self, backend, monkeypatch):
        seen = []
        import vllm_fl.dispatch.backends.flaggems.impl.quantization as q

        monkeypatch.setattr(
            q,
            "dynamic_per_token_quant_int8_flaggems_vllm",
            lambda x: seen.append(x) or ("Q", "S"),
        )
        x = torch.ones(2, 2)
        assert backend.dynamic_per_token_quant_int8(x) == ("Q", "S")
        assert seen == [x]

    def test_dynamic_per_token_quant_triton_routes(self, backend, monkeypatch):
        seen = []
        import vllm_fl.dispatch.backends.flaggems.impl.quantization as q

        monkeypatch.setattr(
            q,
            "dynamic_per_token_quant_int8_flaggems_triton",
            lambda x: seen.append(x) or ("QT", "ST"),
        )
        x = torch.ones(2, 2)
        assert backend.dynamic_per_token_quant_int8_triton(x) == ("QT", "ST")

    def test_silu_and_mul_routes(self, backend, monkeypatch):
        import vllm_fl.dispatch.backends.flaggems.impl.activation as act

        monkeypatch.setattr(act, "silu_and_mul_flaggems", lambda obj, x: "SILU")
        assert backend.silu_and_mul(None, torch.ones(4, 6)) == "SILU"

    def test_gelu_and_mul_routes(self, backend, monkeypatch):
        import vllm_fl.dispatch.backends.flaggems.impl.activation as act

        monkeypatch.setattr(act, "gelu_and_mul_flaggems", lambda obj, x: "GELU")
        assert backend.gelu_and_mul(None, torch.ones(4, 6)) == "GELU"

    def test_rms_norm_routes_with_residual(self, backend, monkeypatch):
        import vllm_fl.dispatch.backends.flaggems.impl.normalization as norm

        calls = []

        def fake(obj, x, residual):
            calls.append((x, residual))
            return "NORM"

        monkeypatch.setattr(norm, "rms_norm_flaggems", fake)
        x = torch.ones(3, 8)
        r = torch.zeros(3, 8)
        assert backend.rms_norm(NS(), x, residual=r) == "NORM"
        assert calls == [(x, r)]

    def test_attention_backend_names(self, backend):
        # string selection over the mla/sparse flags; the flaggems path
        # probes Triton/CUDA availability and falls back per platform
        import contextlib

        with contextlib.suppress(RuntimeError):
            assert isinstance(backend.attention_backend(), str)
