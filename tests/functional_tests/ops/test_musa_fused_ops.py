# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Numerical and contract tests for the MUSA fused operator paths.

The reference values are computed with plain PyTorch math and never call the
implementation under test.  Requires a MUSA device.
"""

from __future__ import annotations

import types

import pytest
import torch

torch_musa = pytest.importorskip("torch_musa")

from vllm_fl.dispatch.backends.vendor.musa.impl.activation import (
    silu_and_mul_musa,
)
from vllm_fl.dispatch.backends.vendor.musa.impl.normalization import (
    rms_norm_musa,
)

pytestmark = [pytest.mark.gpu]

if not torch.musa.is_available():
    pytest.skip("fused operator tests require a MUSA device", allow_module_level=True)

DEVICE = "musa"
BF16, FP16 = torch.bfloat16, torch.float16


def _cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        actual.flatten().float(), expected.flatten().float(), dim=0
    ).item()


def _rms_norm_reference(x, weight, eps, residual=None):
    x_float = x.float()
    if residual is not None:
        x_float = x_float + residual.float()
        residual = x_float.to(x.dtype)
    variance = x_float.square().mean(dim=-1, keepdim=True)
    out = x_float * torch.rsqrt(variance + eps)
    if weight is not None:
        out = out * weight.float()
    out = out.to(x.dtype)
    if residual is not None:
        return out, residual
    return out


class _RMSNormStub:
    def __init__(self, hidden, dtype, eps=1e-6, has_weight=True, var_hidden=None):
        self.hidden_size = hidden
        self.variance_epsilon = eps
        self.variance_size_override = (
            None if var_hidden in (None, hidden) else var_hidden
        )
        self.has_weight = has_weight
        self.weight = (
            torch.ones(hidden, dtype=dtype, device=DEVICE) if has_weight else None
        )
        if has_weight:
            self.weight.uniform_(-1.5, 1.5)


@pytest.mark.parametrize("dtype", [BF16, FP16])
@pytest.mark.parametrize("shape", [(7, 512), (3, 5, 512)])
def test_rms_norm_matches_reference(dtype, shape):
    stub = _RMSNormStub(shape[-1], dtype)
    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    expected = _rms_norm_reference(x, stub.weight, stub.variance_epsilon)
    actual = rms_norm_musa(stub, x)
    assert actual.shape == x.shape
    assert actual.dtype == dtype
    assert _cosine(actual, expected) >= 0.99999


def test_rms_norm_weightless_matches_reference():
    stub = _RMSNormStub(256, BF16, has_weight=False)
    # Mirror upstream RMSNorm: a placeholder weight exists but must be skipped.
    stub.weight = torch.full((256,), 3.0, dtype=BF16, device=DEVICE)
    stub.pass_weight = False
    stub.pass_weight_add = False
    x = torch.randn(9, 256, dtype=BF16, device=DEVICE)
    expected = _rms_norm_reference(x, None, stub.variance_epsilon)
    assert _cosine(rms_norm_musa(stub, x), expected) >= 0.99999


def test_rms_norm_weightless_residual_skips_placeholder_weight():
    stub = _RMSNormStub(256, BF16, has_weight=False)
    stub.weight = torch.full((256,), 3.0, dtype=BF16, device=DEVICE)
    stub.pass_weight = False
    stub.pass_weight_add = False
    x = torch.randn(9, 256, dtype=BF16, device=DEVICE)
    residual = torch.randn(9, 256, dtype=BF16, device=DEVICE)
    expected_out, expected_residual = _rms_norm_reference(
        x, None, stub.variance_epsilon, residual
    )
    out, summed = rms_norm_musa(stub, x, residual)
    assert torch.equal(summed, expected_residual)
    assert _cosine(out, expected_out) >= 0.99999


def test_rms_norm_residual_returns_summed_residual():
    stub = _RMSNormStub(512, BF16)
    x = torch.randn(11, 512, dtype=BF16, device=DEVICE)
    residual = torch.randn(11, 512, dtype=BF16, device=DEVICE)
    expected_out, expected_residual = _rms_norm_reference(
        x, stub.weight, stub.variance_epsilon, residual
    )
    out, summed = rms_norm_musa(stub, x, residual)
    assert torch.equal(summed, expected_residual)
    assert _cosine(out, expected_out) >= 0.99999


def test_rms_norm_rejects_variance_override():
    stub = _RMSNormStub(512, BF16, var_hidden=384)
    x = torch.randn(4, 512, dtype=BF16, device=DEVICE)
    with pytest.raises(NotImplementedError):
        rms_norm_musa(stub, x)


def test_rms_norm_rejects_wrong_hidden_size():
    stub = _RMSNormStub(512, BF16)
    x = torch.randn(4, 256, dtype=BF16, device=DEVICE)
    with pytest.raises(ValueError):
        rms_norm_musa(stub, x)


@pytest.mark.parametrize("dtype", [BF16, FP16])
@pytest.mark.parametrize("shape", [(17, 1024), (2, 3, 1024)])
def test_silu_and_mul_matches_reference(dtype, shape):
    x = torch.randn(shape, dtype=dtype, device=DEVICE)
    half = shape[-1] // 2
    expected = torch.nn.functional.silu(x[..., :half].float()) * x[..., half:].float()
    actual = silu_and_mul_musa(None, x)
    assert actual.shape == (*shape[:-1], half)
    assert actual.dtype == dtype
    assert _cosine(actual, expected) >= 0.99999


def test_silu_and_mul_rejects_odd_split_dimension():
    x = torch.randn(4, 7, dtype=BF16, device=DEVICE)
    with pytest.raises(ValueError):
        silu_and_mul_musa(None, x)


def test_silu_and_mul_rejects_missing_device_kernel(monkeypatch):
    import vllm_fl.dispatch.backends.vendor.musa.impl.activation as impl

    fake_ops = types.SimpleNamespace(aten=types.SimpleNamespace())
    monkeypatch.setattr(impl.torch, "ops", fake_ops)
    x = torch.randn(4, 8, dtype=BF16, device=DEVICE)
    with pytest.raises(RuntimeError):
        impl.silu_and_mul_musa(None, x)
