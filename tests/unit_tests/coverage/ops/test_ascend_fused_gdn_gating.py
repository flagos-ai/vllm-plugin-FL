# Copyright (c) 2026 BAAI. All rights reserved.

"""Numerical contracts for the Ascend fused GDN gating Triton wrapper.

``fused_gdn_gating_patch``
(vllm_fl/dispatch/backends/vendor/ascend/impl/fused_gdn_gating.py)
computes the GDN gates ``g = -exp(A_log) * softplus(a + dt_bias)`` and
``beta_output = sigmoid(b)`` through a Triton kernel on the NPU vector
cores, with two grid strategies: one program per batch row while the
batch fits in the vector-core count, and a row-blocked split otherwise.
Asserted here on a real NPU: both grid strategies against a float32
PyTorch reference (including the softplus threshold identity branch for
large arguments), and the declared output shapes/dtypes.
"""

import os

import pytest
import torch
import torch.nn.functional as F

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

from vllm_fl.dispatch.backends.vendor.ascend.impl.fused_gdn_gating import (
    fused_gdn_gating_patch,
)
from vllm_fl.dispatch.backends.vendor.ascend.impl.triton_utils import (
    init_device_properties_triton,
)


@pytest.fixture(autouse=True)
def _detect_vector_cores():
    """Resolve the device's vector-core count once for grid selection."""
    init_device_properties_triton()


def _reference(A_log, a, b, dt_bias):
    a32 = a.float()
    g = -A_log.float().exp() * F.softplus(a32 + dt_bias.float(), threshold=20)
    beta_output = b.float().sigmoid().to(b.dtype)
    # The kernel writes a leading sequence axis of size one.
    return g.unsqueeze(0), beta_output.unsqueeze(0)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_small_batch_matches_float_reference(dtype):
    generator = torch.Generator().manual_seed(13)
    batch, num_heads = 4, 16
    A_log = (torch.randn(num_heads, generator=generator) - 1.0).npu()
    a = (torch.randn(batch, num_heads, generator=generator) * 0.5).to(dtype).npu()
    b = (torch.randn(batch, num_heads, generator=generator) * 0.5).to(dtype).npu()
    dt_bias = (torch.randn(num_heads, generator=generator) * 0.1).npu()

    g, beta_output = fused_gdn_gating_patch(A_log, a, b, dt_bias)

    assert g.shape == (1, batch, num_heads)
    assert g.dtype == torch.float32
    assert beta_output.shape == (1, batch, num_heads)
    assert beta_output.dtype == dtype
    expected_g, expected_beta = _reference(A_log.cpu(), a.cpu(), b.cpu(), dt_bias.cpu())
    torch.testing.assert_close(g.cpu(), expected_g, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(beta_output.cpu(), expected_beta, rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
def test_large_batch_splits_rows_across_vector_cores():
    from vllm_fl.dispatch.backends.vendor.ascend.impl.triton_utils import (
        get_vectorcore_num,
    )

    generator = torch.Generator().manual_seed(19)
    num_cores = get_vectorcore_num()
    # With 128 heads, BF16 uses 64 rows per tile. Cross both the core-count
    # threshold and the first tile boundary so multiple programs process rows.
    batch, num_heads = num_cores + 64, 128
    A_log = (torch.randn(num_heads, generator=generator) - 1.0).npu()
    a = (
        (torch.randn(batch, num_heads, generator=generator) * 0.5)
        .to(torch.bfloat16)
        .npu()
    )
    b = (
        (torch.randn(batch, num_heads, generator=generator) * 0.5)
        .to(torch.bfloat16)
        .npu()
    )
    dt_bias = (torch.randn(num_heads, generator=generator) * 0.1).npu()

    g, beta_output = fused_gdn_gating_patch(A_log, a, b, dt_bias)

    assert g.shape == (1, batch, num_heads)
    expected_g, expected_beta = _reference(A_log.cpu(), a.cpu(), b.cpu(), dt_bias.cpu())
    torch.testing.assert_close(g.cpu(), expected_g, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(beta_output.cpu(), expected_beta, rtol=1e-3, atol=1e-3)


@pytest.mark.gpu
def test_softplus_threshold_identity_branch_for_large_arguments():
    """Arguments past the softplus threshold must pass through as-is."""
    batch, num_heads = 2, 8
    A_log = torch.zeros(num_heads, device="npu")
    # a + dt_bias > threshold=20: softplus(x) === x on both sides.
    a = torch.zeros(batch, num_heads, dtype=torch.bfloat16, device="npu")
    dt_bias = torch.full((num_heads,), 25.0, device="npu")
    b = torch.full((batch, num_heads), -3.0, dtype=torch.bfloat16, device="npu")

    g, beta_output = fused_gdn_gating_patch(A_log, a, b, dt_bias)

    expected_g = -torch.ones(1, batch, num_heads) * 25.0
    torch.testing.assert_close(g.cpu(), expected_g, rtol=1e-3, atol=1e-3)
    expected_beta = torch.sigmoid(torch.full((1, batch, num_heads), -3.0))
    torch.testing.assert_close(
        beta_output.cpu().float(), expected_beta, rtol=1e-3, atol=1e-3
    )
