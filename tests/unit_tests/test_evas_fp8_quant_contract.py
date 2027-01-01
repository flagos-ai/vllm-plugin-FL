# Copyright (c) 2026 BAAI. All rights reserved.
"""Contract tests for LPU FP8 activation quantization and block-linear dispatch."""

from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.impl import fp8_block_linear as mod
from vllm_fl.dispatch.backends.vendor.evas.patches.fp8_quant import (
    _lpu_fp8_quantize,
    _redirect_group_quant,
    _scaled_fp8_quant_retired,
)


def test_scaled_fp8_quant_is_retired():
    with pytest.raises(NotImplementedError, match="scaled_fp8_quant is retired"):
        _scaled_fp8_quant_retired()


def test_w8a16_arm_is_scoped_to_the_moe_call_site():
    seen = []

    def orig(A, A_scale, per_act_token, block_shape=None):
        seen.append((A_scale, per_act_token, block_shape))
        return ("orig",)

    wrapped = _lpu_fp8_quantize(orig)
    A = torch.zeros(1, 2)
    # The MoE shape: float input, no scale, no per-token flag, no block.
    assert wrapped(A, None, False, None) == (A, None)
    assert seen == []
    # Block quantization delegates to the redirected Triton group quant.
    assert wrapped(A, None, False, [128, 128]) == ("orig",)
    assert seen == [(None, False, [128, 128])]
    # Non-block FP8 activation quantization is retired, not silently torch.
    with pytest.raises(NotImplementedError, match="non-block"):
        wrapped(A, None, True, None)
    with pytest.raises(NotImplementedError, match="non-block"):
        wrapped(A, torch.ones(1), False, None)


def test_group_quant_redirect_binds_the_shared_gems_op():
    """MoE and dense block-quant must resolve the same operator, without leaking."""
    from vllm.model_executor.layers.fused_moe import utils as fused_moe_utils

    from vllm_fl.dispatch.backends.vendor.evas.local.gems_ops import get_gems_op
    from vllm_fl.dispatch.backends.vendor.evas.patches._patch_utils import (
        undo_mark,
        undo_to,
    )

    orig_fp8_quantize = fused_moe_utils._fp8_quantize
    orig_group_quant = fused_moe_utils.per_token_group_quant_fp8
    mark = undo_mark()
    try:
        _redirect_group_quant()
        bound = fused_moe_utils.per_token_group_quant_fp8
        assert bound is get_gems_op("per_token_group_quant_fp8")
        assert fused_moe_utils._fp8_quantize is not orig_fp8_quantize
    finally:
        undo_to(mark)

    # Order regression: subsequent non-EVAS callers in the same process keep
    # the original vLLM bindings and must not inherit the EVAS marker.
    assert fused_moe_utils._fp8_quantize is orig_fp8_quantize
    assert fused_moe_utils.per_token_group_quant_fp8 is orig_group_quant
    assert not getattr(fused_moe_utils, "_lpu_group_quant_patched", False)


def test_block_quant_uses_evas_triton_only():
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="requires LPU tensors"):
        mod.quant_act_per_block(x, 128)
    with pytest.raises(TypeError, match="bfloat16"):
        mod.quant_act_per_block(x.float(), 128)
    with pytest.raises(ValueError, match="not divisible"):
        mod.quant_act_per_block(torch.ones(2, 129, dtype=torch.bfloat16), 128)
    with pytest.raises(ValueError, match="unit last-dim stride"):
        mod.quant_act_per_block(torch.ones(128, 4, dtype=torch.bfloat16).t(), 128)


def test_block_quant_returns_uint8_and_scales(monkeypatch):
    calls = []
    q = torch.zeros((2, 128), dtype=torch.float8_e4m3fn)
    scale = torch.ones((2, 1), dtype=torch.float32)

    def fake_op(x, block, eps):
        calls.append((tuple(x.shape), block, eps))
        return q, scale

    monkeypatch.setattr(mod, "_require_supported", lambda A, b, f: None)
    monkeypatch.setattr(mod, "_ACT_QUANT_OP", fake_op)
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    out_q, out_scale = mod.quant_act_per_block(x, 128)
    assert calls == [((2, 128), 128, 1e-10)]
    assert out_q.dtype == torch.uint8
    assert out_q.shape == x.shape
    assert out_scale.shape == (2, 1)


def test_act_quant_kernel_failure_propagates(monkeypatch):
    """A failing Evas quantizer must propagate, not fall back to torch."""

    def boom(x, block, eps):
        raise RuntimeError("kernel refused")

    monkeypatch.setattr(mod, "_require_supported", lambda A, b, f: None)
    monkeypatch.setattr(mod, "_ACT_QUANT_OP", boom)
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="kernel refused"):
        mod.quant_act_per_block(x, 128)


def _aligned_args():
    a = torch.zeros((2, 128), dtype=torch.uint8)
    b = torch.zeros((128, 128), dtype=torch.uint8)
    a_scale = torch.ones((2, 1), dtype=torch.float32)
    b_scale = torch.ones((1, 1), dtype=torch.float32)
    return a, b, a_scale, b_scale


def test_kernel_supported_accepts_aligned_128_blocks():
    a, b, a_scale, b_scale = _aligned_args()
    assert mod.kernel_supported(a, b, a_scale, b_scale, [128, 128])


def test_kernel_supported_rejects_unsupported_contracts():
    a, b, a_scale, b_scale = _aligned_args()
    assert not mod.kernel_supported(a, b, a_scale, b_scale, [64, 64])
    assert not mod.kernel_supported(a.t(), b, a_scale, b_scale, [128, 128])
    assert not mod.kernel_supported(a, b, a_scale, torch.ones((2, 2)), [128, 128])


def test_apply_block_scaled_mm_rejects_non_128_block():
    kernel = object.__new__(mod.EvasFp8BlockScaledMMLinearKernel)
    kernel.weight_group_shape = SimpleNamespace(row=64, col=64)
    kernel.config = SimpleNamespace(out_dtype=torch.bfloat16)
    a = torch.zeros((2, 128), dtype=torch.bfloat16)
    b = torch.zeros((128, 128), dtype=torch.uint8)
    a_scale = torch.ones((2, 2), dtype=torch.float32)
    b_scale = torch.ones((1, 1), dtype=torch.float32)
    with pytest.raises(NotImplementedError, match="requires 128x128"):
        kernel.apply_block_scaled_mm(a, b, a_scale, b_scale)


def test_apply_block_scaled_mm_rejects_kernel_unsupported(monkeypatch):
    kernel = object.__new__(mod.EvasFp8BlockScaledMMLinearKernel)
    kernel.weight_group_shape = SimpleNamespace(row=128, col=128)
    kernel.config = SimpleNamespace(out_dtype=torch.bfloat16)
    a = torch.zeros((2, 128), dtype=torch.bfloat16)
    b = torch.zeros((128, 128), dtype=torch.uint8)
    placeholder_as = torch.empty(1)
    b_scale = torch.ones((2, 2), dtype=torch.float32)
    q = torch.zeros((2, 128), dtype=torch.uint8)
    a_scale = torch.ones((2, 2), dtype=torch.float32)
    monkeypatch.setattr(
        mod, "quant_act_per_block", lambda x, block, fp8_max: (q, a_scale)
    )
    with pytest.raises(NotImplementedError) as exc:
        kernel.apply_block_scaled_mm(a, b, placeholder_as, b_scale)
    msg = str(exc.value)
    assert "a_scale=(2, 2)" in msg
    assert "As=" not in msg


def test_apply_block_scaled_mm_uses_triton_gemm_only(monkeypatch):
    kernel = object.__new__(mod.EvasFp8BlockScaledMMLinearKernel)
    kernel.weight_group_shape = SimpleNamespace(row=128, col=128)
    kernel.config = SimpleNamespace(out_dtype=torch.bfloat16)
    a = torch.zeros((2, 128), dtype=torch.bfloat16)
    b = torch.zeros((128, 128), dtype=torch.uint8)
    a_scale = torch.ones((2, 1), dtype=torch.float32)
    b_scale = torch.ones((1, 1), dtype=torch.float32)
    q = torch.zeros((2, 128), dtype=torch.uint8)
    scale = torch.ones((2, 1), dtype=torch.float32)
    quant_calls = []

    def fake_quant(x, block, fp8_max):
        quant_calls.append((tuple(x.shape), block, fp8_max))
        return q, scale

    sentinel = object()
    gemm_calls = {}

    def fake_get_gems_op(name):
        gemm_calls["name"] = name

        def fake_gemm(*args, **kwargs):
            gemm_calls["args"] = args
            gemm_calls["kwargs"] = kwargs
            return sentinel

        return fake_gemm

    monkeypatch.setattr(mod, "quant_act_per_block", fake_quant)
    monkeypatch.setattr(mod, "get_gems_op", fake_get_gems_op)
    out = kernel.apply_block_scaled_mm(a, b, a_scale, b_scale)
    assert out is sentinel
    assert quant_calls == [((2, 128), 128, 448.0)]
    assert gemm_calls["name"] == "w8a8_block_fp8_matmul"
    assert gemm_calls["kwargs"] == {"output_dtype": torch.bfloat16}
