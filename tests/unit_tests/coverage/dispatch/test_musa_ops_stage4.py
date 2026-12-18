# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: musa ops fake-kernel contracts.

``vllm_fl/dispatch/backends/flaggems/impl/musa_ops.py`` (54 missing)
registers MUSA op fragments whose fake kernels are the CPU-executable
half: output allocation shapes, contiguity, in-place semantics and the
rotary dispatch on interleave flags.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

musa_mod = pytest.importorskip("vllm_fl.dispatch.backends.flaggems.impl.musa_ops")

import vllm_fl.dispatch.backends.flaggems.impl.musa_ops as mo


class TestFakeKernelsStage4:
    def test_rms_norm_fake_allocates_contiguous(self):
        x = torch.randn(2, 4).t()  # non-contiguous
        w = torch.ones(4)
        out = mo._rms_norm_fake(x, w, 1e-6)
        assert out.shape == x.shape
        assert out.is_contiguous()

    def test_fused_add_rms_norm_fake_is_noop(self):
        x = torch.randn(2, 4)
        before = x.clone()
        mo._fused_add_rms_norm_fake(x, torch.zeros_like(x), torch.ones(4), 1e-6)
        assert torch.equal(x, before)

    def test_silu_and_mul_fake_writes_shape(self):
        x = torch.randn(3, 8)
        out = torch.zeros(3, 4)
        mo._silu_and_mul_fake(out, x)
        assert out.shape == (3, 4)

    def test_rotary_embedding_fake_shape(self):
        q = torch.randn(4, 2, 8)
        k = torch.randn(4, 2, 8)
        cos = torch.randn(4, 4)
        sin = torch.randn(4, 4)
        pos = torch.arange(4)
        qe, ke = mo._rotary_embedding_fake(q, k, cos, sin, pos, False)
        assert qe.shape == q.shape
        assert ke.shape == k.shape

    def test_rotary_embedding_inplace_fake_is_noop(self):
        q = torch.randn(4, 2, 8)
        k = torch.randn(4, 2, 8)
        before_q, before_k = q.clone(), k.clone()
        cos = torch.randn(4, 4)
        sin = torch.randn(4, 4)
        pos = torch.arange(4)
        # the fake is an in-place no-op returning None
        assert mo._rotary_embedding_inplace_fake(q, k, cos, sin, pos, False) is None
        assert torch.equal(q, before_q)
        assert torch.equal(k, before_k)


class TestRealKernelsRouteStage4:
    def test_rms_norm_routes_to_flaggems(self, monkeypatch):
        import flag_gems.modules.normalization as norm_mod

        called = []
        monkeypatch.setattr(
            norm_mod,
            "gems_rms_forward",
            lambda x, residual, w, eps: called.append((x, residual, w, eps)) or "OUT",
        )
        x = torch.randn(2, 4)
        w = torch.ones(4)
        assert mo._rms_norm(x, w, 1e-5) == "OUT"
        assert called[0][0] is x

    def test_fused_add_routes_with_residual(self, monkeypatch):
        import flag_gems.modules.normalization as norm_mod

        called = []
        monkeypatch.setattr(
            norm_mod,
            "gems_rms_forward",
            lambda x, residual, w, eps: called.append(residual),
        )
        x = torch.randn(2, 4)
        r = torch.zeros_like(x)
        mo._fused_add_rms_norm(x, r, torch.ones(4), 1e-5)
        assert called == [r]


class TestLibraryRegistrationStage4:
    def test_musa_library_namespace_registered(self):
        # torch.library.Library("vllm_fl_musa") registration survives import
        assert mo._LIB is not None
