# Copyright (c) 2026 BAAI. All rights reserved.

"""Numerical contracts for the Ascend RMSNorm vendor op.

``rms_norm_ascend`` (vllm_fl/dispatch/backends/vendor/ascend/impl/
normalization.py) backs both the no-residual ``npu_rms_norm`` path and
the residual write-back ``npu_add_rms_norm`` path registered for the
vendor ``rms_norm`` op. The unit suite never resolves that op, so neither
path runs today. Asserted here: output numerics against a float32
reference, the residual contract (the returned residual is the
accumulated sum the next layer consumes), overflow-safe accumulation,
and the ``AscendBackend.rms_norm`` seam forwarding to the same
implementation.
"""

import os
from types import SimpleNamespace

import pytest

# Platform gating follows the vendor-scoped contract pattern:
# tests/run.py exports the active CI platform as FL_TEST_PLATFORM, and
# this module's run scope is the Ascend platform recorded in
# tests/platforms/ascend.yaml (device 910c) with its CI entry in
# .github/workflows/ci.yml (test-ascend). On any other recorded platform
# the module is skipped by platform name instead of probing torch_npu,
# so on Ascend itself a missing torch_npu surfaces while importing the
# vendor backend - a hard failure, not a skip. An unset variable means
# a direct pytest run, in which case the production import runs
# normally.
_platform = os.environ.get("FL_TEST_PLATFORM")
if _platform and _platform != "ascend":
    pytest.skip(
        "Ascend-only contract test; run scope recorded in "
        "tests/platforms/ascend.yaml and .github/workflows/ci.yml "
        f"test-ascend (active platform: {_platform})",
        allow_module_level=True,
    )

import torch

from vllm_fl.dispatch.backends.vendor.ascend.ascend import AscendBackend
from vllm_fl.dispatch.backends.vendor.ascend.impl.normalization import (
    rms_norm_ascend,
)


def _layer(hidden_size, dtype, eps=1e-6):
    """Minimal stand-in for the RMSNorm layer fields the op reads.

    The weight lives on the NPU (the torch_npu ops take no CPU tensors);
    ``layer.weight.cpu()`` feeds the float32 reference with its exact
    host copy.
    """
    return SimpleNamespace(
        weight=torch.randn(hidden_size, dtype=dtype).npu(),
        variance_epsilon=eps,
    )


def _reference(x, weight, eps, residual=None):
    """Float32 reference of the vLLM RMSNorm layer contract."""
    x32 = x.float()
    expected_residual = None
    if residual is not None:
        x32 = x32 + residual.float()
        expected_residual = x32.to(x.dtype)
    variance = x32.square().mean(dim=-1, keepdim=True)
    output = x32 * torch.rsqrt(variance + eps) * weight.float()
    if expected_residual is not None:
        return output.to(x.dtype), expected_residual
    return output.to(x.dtype)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rms_norm_matches_float32_reference(dtype):
    torch.manual_seed(0)
    layer = _layer(64, dtype)
    x_cpu = torch.randn(8, 64, dtype=dtype)
    x = x_cpu.npu()

    out = rms_norm_ascend(layer, x)

    assert out.dtype == dtype
    assert out.shape == x.shape
    expected = _reference(x_cpu, layer.weight.cpu(), layer.variance_epsilon)
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_residual_write_back_returns_accumulated_sum(dtype):
    torch.manual_seed(0)
    layer = _layer(64, dtype)
    x_cpu = torch.randn(8, 64, dtype=dtype)
    residual_cpu = torch.randn(8, 64, dtype=dtype)
    x = x_cpu.npu()
    residual = residual_cpu.npu()

    out, new_residual = rms_norm_ascend(layer, x, residual)

    expected_out, expected_residual = _reference(
        x_cpu, layer.weight.cpu(), layer.variance_epsilon, residual_cpu
    )
    assert isinstance(out, torch.Tensor)
    assert isinstance(new_residual, torch.Tensor)
    assert out.dtype == dtype
    assert new_residual.dtype == dtype
    assert out.shape == x.shape
    assert new_residual.shape == residual.shape
    torch.testing.assert_close(out.cpu(), expected_out, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(
        new_residual.cpu(), expected_residual, rtol=1e-2, atol=1e-2
    )


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_constant_large_inputs_do_not_overflow(dtype):
    """Squaring the input in fp16 would overflow; accumulation must not."""
    torch.manual_seed(0)
    layer = _layer(32, dtype)
    layer.weight = torch.ones(32, dtype=dtype).npu()
    x_cpu = torch.full((4, 32), 300.0, dtype=dtype)
    x = x_cpu.npu()

    out = rms_norm_ascend(layer, x)

    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    # A unit weight leaves the normalized constant vector at ~1.
    torch.testing.assert_close(
        out.cpu(), torch.ones(4, 32, dtype=dtype), rtol=1e-2, atol=1e-2
    )


@pytest.mark.gpu
def test_backend_seam_routes_to_vendor_implementation():
    """The registered vendor seam must forward to the same numerics."""
    torch.manual_seed(0)
    backend = AscendBackend()
    layer = _layer(64, torch.bfloat16)
    x_cpu = torch.randn(4, 64, dtype=torch.bfloat16)
    residual_cpu = torch.randn(4, 64, dtype=torch.bfloat16)

    out = backend.rms_norm(layer, x_cpu.npu())

    assert isinstance(out, torch.Tensor)
    assert out.dtype == torch.bfloat16
    expected = _reference(x_cpu, layer.weight.cpu(), layer.variance_epsilon)
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-2, atol=1e-2)

    out, residual = backend.rms_norm(layer, x_cpu.npu(), residual_cpu.npu())

    expected_out, expected_residual = _reference(
        x_cpu, layer.weight.cpu(), layer.variance_epsilon, residual_cpu
    )
    assert isinstance(out, torch.Tensor)
    assert isinstance(residual, torch.Tensor)
    torch.testing.assert_close(out.cpu(), expected_out, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(residual.cpu(), expected_residual, rtol=1e-2, atol=1e-2)
