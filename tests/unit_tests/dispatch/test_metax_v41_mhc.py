# SPDX-License-Identifier: Apache-2.0
"""Provider boundary regressions; native execution errors must remain visible."""

import sys
from types import ModuleType

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.metax.impl import v41_mhc as provider
from vllm_fl.models.deepseek_v41 import metax_tuning as tuning


@pytest.fixture
def operands(monkeypatch):
    monkeypatch.setattr(tuning, "USE_C550_DP2_64K_TUNING", True)
    monkeypatch.setattr(provider, "_residual_supported", lambda residual: True)
    n = 512
    return [
        torch.empty((n, 4, 5120), device="meta", dtype=torch.bfloat16),
        torch.empty((24, 20480), device="meta", dtype=torch.float32),
        torch.empty((3,), device="meta", dtype=torch.float32),
        torch.empty((24,), device="meta", dtype=torch.float32),
        torch.empty((n, 4), device="meta", dtype=torch.float32),
        torch.empty((5120,), device="meta", dtype=torch.bfloat16),
    ]


def test_first_layer_and_custom_projection_keep_public_semantics(monkeypatch, operands):
    root = ModuleType("flaggems_vllm")
    sentinel = object()
    calls = []
    root.mhc_pre_delayed = lambda *a, **kw: calls.append(kw) or sentinel
    monkeypatch.setitem(sys.modules, "flaggems_vllm", root)
    r, fn, scale, base, pre, norm = operands
    assert (
        provider.mhc_pre_delayed(
            r,
            fn,
            scale,
            base,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
            norm_weight=norm,
        )
        is sentinel
    )
    assert calls[-1]["pre_mix"] is None
    custom = r.view(512, -1)
    assert (
        provider.mhc_pre_delayed(
            r,
            fn,
            scale,
            base,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
            pre_mix=pre,
            x=custom,
            norm_weight=norm,
        )
        is sentinel
    )
    assert calls[-1]["x"] is custom and calls[-1]["pre_mix"] is pre


def test_native_returns_caller_owned_next_mix_without_error_fallback(
    monkeypatch, operands
):
    native = ModuleType("mcoplib.mhc")
    outputs = tuple(object() for _ in range(3))
    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        return outputs

    native.mhc_pre = run
    monkeypatch.setitem(sys.modules, "mcoplib.mhc", native)
    r, fn, scale, base, pre, norm = operands
    result = provider.mhc_pre_delayed(
        r,
        fn,
        scale,
        base,
        1e-20,
        1e-6,
        1e-6,
        2.0,
        20,
        pre_mix=pre,
        norm_weight=norm,
    )
    assert result[:3] == outputs
    assert calls[0]["pre_mix_in"] is pre
    assert calls[0]["pre_mix_out"] is result[3] and result[3] is not pre
    error = RuntimeError("native execution failed")

    def fail(*args, **kwargs):
        raise error

    native.mhc_pre = fail
    with pytest.raises(RuntimeError) as raised:
        provider.mhc_pre_delayed(
            r,
            fn,
            scale,
            base,
            1e-20,
            1e-6,
            1e-6,
            2.0,
            20,
            pre_mix=pre,
            norm_weight=norm,
        )
    assert raised.value is error


def test_mhc_shape_policy_preserves_small_decode_and_other_profiles(monkeypatch):
    monkeypatch.setattr(tuning, "USE_C550_DP2_64K_TUNING", True)
    assert not any(
        tuning.use_native_mhc_pre(n) for n in (0, 1, 64, 128, 256, 511, 8193)
    )
    assert all(tuning.use_native_mhc_pre(n) for n in (512, 535, 4096, 8192))
    assert all(tuning.use_native_mhc_post(n) for n in (1, 7, 64, 512, 8192))
    assert not tuning.use_native_mhc_post(0)
    monkeypatch.setattr(tuning, "USE_C550_DP2_64K_TUNING", False)
    assert not tuning.use_native_mhc_pre(8192)
    assert not tuning.use_native_mhc_post(64)


def test_small_carried_projection_is_explicit_and_first_layer_stays_strict(
    monkeypatch, operands
):
    root = ModuleType("flaggems_vllm")
    calls = []
    root.mhc_pre_delayed = lambda *a, **kw: calls.append(kw) or object()
    monkeypatch.setitem(sys.modules, "flaggems_vllm", root)
    r, fn, scale, base, pre, norm = operands
    r, pre = r[:64], pre[:64]
    provider.mhc_pre_delayed(
        r, fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20, pre_mix=pre, norm_weight=norm
    )
    assert calls[-1]["projection_precision"] == "tf32"
    for kwargs in ({}, {"pre_mix": pre, "x": r.view(64, -1)}):
        provider.mhc_pre_delayed(
            r, fn, scale, base, 1e-6, 1e-6, 1e-6, 2.0, 20, norm_weight=norm, **kwargs
        )
        assert "projection_precision" not in calls[-1]
