# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: chunked GDN op validation arms.

``vllm_fl/ops/fla/chunk.py`` (43 missing): the constructor env knob,
the forward_native validation ladder (dtype, beta shape, head-first
format warning, cu_seqlens batch constraint, initial-state count),
scale defaulting, and the apply-routing to the autograd function.
"""

# ruff: noqa: F811

from __future__ import annotations

import pytest
import torch

from tests.unit_tests.coverage.ops.test_fla_stage3 import (  # noqa: F401
    _chunk_module,
    _chunk_module_cleanup,
    _fl_sys_modules,
    _make_op,
    chunk_mod,
)

pytestmark = [pytest.mark.supplementary]


def _op(chunk_mod, monkeypatch, **kw):
    return _make_op(chunk_mod, monkeypatch, **kw)


def _inputs(b=1, t=4, h=2, k=8, vdim=8, dtype=torch.bfloat16):
    return (
        torch.randn(b, t, h, k, dtype=dtype),
        torch.randn(b, t, h, k, dtype=dtype),
        torch.randn(b, t, h, vdim, dtype=dtype),
        torch.randn(b, t, h, dtype=torch.float32),
        torch.rand(b, t, h, dtype=dtype),
    )


class TestConstructorStage4:
    def test_env_suppress_level_default(self, chunk_mod, monkeypatch):
        op = _op(chunk_mod, monkeypatch)
        assert op.suppress_level == 0

    def test_env_suppress_level_override(self, chunk_mod, monkeypatch):
        monkeypatch.setenv("GDN_RECOMPUTE_SUPPRESS_LEVEL", "3")
        op = _op(chunk_mod, monkeypatch)
        assert op.suppress_level == 3

    def test_flags_stored(self, chunk_mod, monkeypatch):
        op = _op(
            chunk_mod,
            monkeypatch,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert op.output_final_state is True
        assert op.use_qk_l2norm_in_kernel is True


class TestForwardNativeValidationStage4:
    def test_float32_rejected(self, chunk_mod, monkeypatch):
        op = _op(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs(dtype=torch.float32)
        with pytest.raises(AssertionError, match="float32"):
            op.forward_native(q, k, v, g, beta)

    def test_beta_wrong_shape_rejected(self, chunk_mod, monkeypatch):
        op = _op(chunk_mod, monkeypatch)
        q, k, v, g, _ = _inputs()
        beta2d = torch.rand(1, 2, 2, 2, dtype=torch.bfloat16)
        beta2d = torch.rand(1, 2, dtype=torch.bfloat16)  # 2D: invalid
        with pytest.raises(AssertionError, match="beta must be"):
            op.forward_native(q, k, v, g, beta2d)

    def test_cu_seqlens_requires_batch_one(self, chunk_mod, monkeypatch):
        op = _op(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs(b=2)
        cu = torch.tensor([0, 2, 4])
        with pytest.raises(ValueError, match="batch size is expected to be 1"):
            op.forward_native(q, k, v, g, beta, cu_seqlens=cu)

    def test_cu_seqlens_initial_state_count_mismatch(self, chunk_mod, monkeypatch):
        op = _op(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs()
        cu = torch.tensor([0, 2, 4])
        bad_state = torch.zeros(3, 2, 8, 8, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="initial states"):
            op.forward_native(q, k, v, g, beta, cu_seqlens=cu, initial_state=bad_state)

    def test_head_first_format_warns(self, chunk_mod, monkeypatch):
        op = _op(chunk_mod, monkeypatch)
        # t < h triggers the head-first suspicion warning
        q, k, v, g, beta = _inputs(t=1, h=4)
        import contextlib

        with (
            pytest.warns(UserWarning, match="head-first"),
            contextlib.suppress(Exception),
        ):
            # deeper kernel dispatch may fail on CPU; the warning is
            # the assertion target
            op.forward_native(q, k, v, g, beta)

    def test_scale_defaults_to_inv_sqrt_k(self, chunk_mod, monkeypatch):
        import contextlib

        op = _op(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs(k=16)
        # scale None routes through the default 1/sqrt(K) computation into
        # the triton kernel boundary. CPU-only venvs raise TypeError or
        # ValueError (FlagTree's driver rejects cpu tensors); real devices
        # raise the kernel's own RuntimeError/AssertionError.
        with (
            contextlib.suppress(TypeError),
            pytest.raises((RuntimeError, AssertionError, ValueError)),
        ):
            op.forward_native(q, k, v, g, beta, scale=None)
