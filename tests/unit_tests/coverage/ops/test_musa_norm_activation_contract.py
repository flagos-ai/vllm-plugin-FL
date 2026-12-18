# Copyright (c) 2026 BAAI. All rights reserved.

"""RMS-norm and SiLU-and-mul contracts on real MUSA S5000 tensors.

The ``MusaBackend`` forwarding wrappers ``rms_norm`` and ``silu_and_mul``
(``vllm_fl/dispatch/backends/vendor/musa/musa.py``) and the vendor
implementations they lazily import — ``rms_norm_musa``
(``vendor/musa/impl/normalization.py``) and ``silu_and_mul_musa``
(``vendor/musa/impl/activation.py``) — had no direct tests at the coverage
baseline: both impl modules sat at zero coverage (never imported) and the
two wrapper branches never ran. This module drives the normal backend
entry points with every tensor resident on ``musa`` and checks every
value against oracles derived independently of the implementation —
plain Python ``math`` doubles, never torch ops:

* ``rms_norm`` without residual returns a plain tensor equal to
  ``w * s / sqrt(mean(s^2) + eps)``, including the hand-derived anchor row
  ``[1, 2, 2, 4]`` with weight ``[1, 1, 1, 2]`` and ``eps = 0`` →
  ``[0.4, 0.8, 0.8, 3.2]``;
* ``rms_norm`` with residual returns the ``(output, residual)`` pair.
  The fixtures are dyadic (halves and quarters), so the fp32 device sum
  ``x + residual`` is exact and the returned residual is compared
  bitwise; the output must follow the same oracle applied to the summed
  rows, and neither input tensor may be mutated;
* a non-zero ``variance_epsilon`` must reach the variance: a zero row
  with ``eps = 0.75`` must produce zeros, never the ``NaN`` that a bare
  ``rsqrt(0) * 0`` would give with ``eps = 0``;
* ``silu_and_mul`` must split the trailing ``2 * d`` width, gate the
  first half through ``silu(x) = x / (1 + exp(-x))`` — computed with
  ``math.exp`` in Python doubles, independently of ``F.silu`` — and
  multiply by the second half.

There is deliberately no CPU fallback. The module is skipped on other
platforms' CI jobs and on ad-hoc machines without ``torch_musa`` or a
MUSA device, but the MUSA CI job itself fails hard — never skips green —
when the extension or the device is missing: the same
``FL_TEST_PLATFORM`` gate as
``tests/unit_tests/coverage/ops/test_musa_mla_cache_writeback.py``.
Results are read back to the host only for the value comparison — the
``.cpu()``-readback convention of the other device-resident coverage
contracts.

Vendor scope: MUSA-only increment under ``tests/unit_tests/coverage/``.
flagos-ai/vllm-plugin-FL#809 tracks the multi-platform vendor coverage and
the symmetric non-applicable-vendor rule; #799 tracks the shared scope.
"""

import math
import os
from types import SimpleNamespace

import pytest
import torch

# Vendor-scope gate, following
# tests/unit_tests/coverage/ops/test_musa_mla_cache_writeback.py: every
# vendor CI job runs the whole ``tests/unit_tests`` tree on hardware
# without a MUSA runtime, so non-MUSA platforms must skip this module
# before its vendor import. The MUSA CI job itself is gated hard: with
# FL_TEST_PLATFORM=musa a missing torch_musa or an unavailable device is
# a collection failure, not a skip, so a broken MUSA environment can
# never pass green. An unset FL_TEST_PLATFORM means a direct pytest run,
# and the torch_musa probes below then skip ad-hoc runs on machines
# without the MUSA extension instead of erroring.
_test_platform = os.environ.get("FL_TEST_PLATFORM")
if _test_platform and _test_platform != "musa":
    pytest.skip("MUSA-specific unit tests only run on MUSA", allow_module_level=True)

if _test_platform == "musa":
    import torch_musa  # noqa: F401

    if not torch.musa.is_available():
        raise RuntimeError(
            "FL_TEST_PLATFORM=musa but torch_musa reports no available MUSA device"
        )
else:
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("No MUSA device available", allow_module_level=True)

from vllm_fl.dispatch.backends.vendor.musa import MusaBackend


def _python_rms_norm(rows, weight, epsilon):
    """Oracle in plain Python doubles: ``w[j] * v[j] / sqrt(mean(v^2) + eps)``."""
    expected = []
    for row in rows:
        mean_square = sum(v * v for v in row) / len(row)
        scale = 1.0 / math.sqrt(mean_square + epsilon)
        expected.append([w * v * scale for v, w in zip(row, weight)])
    return expected


def _python_silu_and_mul(rows):
    """Oracle in plain Python doubles: ``x1 / (1 + exp(-x1)) * x2`` per pair."""
    expected = []
    for row in rows:
        half = len(row) // 2
        expected.append(
            [row[j] / (1.0 + math.exp(-row[j])) * row[j + half] for j in range(half)]
        )
    return expected


def _assert_close_to_oracle(actual, expected_rows):
    """Read a device tensor back and compare with the Python-double oracle."""
    torch.testing.assert_close(
        actual.cpu(),
        torch.tensor(expected_rows, dtype=torch.float32).reshape(actual.shape),
        rtol=1e-5,
        atol=1e-6,
    )


def test_musa_backend_identity():
    backend = MusaBackend()

    assert backend.name == "musa"
    assert backend.vendor == "musa"


@pytest.mark.gpu
def test_rms_norm_without_residual_matches_python_oracle():
    rows = [
        [1.0, 2.0, 2.0, 4.0],
        [-2.0, 1.0, 0.5, -0.25],
        [4.0, 1.0, 1.0, 2.0],
        [0.5, -0.5, 1.25, -3.0],
        [3.0, 3.0, 3.0, 3.0],
        [-0.25, -0.5, -1.0, -2.0],
    ]
    weight = [1.0, 1.0, 1.0, 2.0]
    device = torch.device("musa")
    # 3D layout: the variance must reduce over the last dimension only.
    x = torch.tensor(rows, dtype=torch.float32, device=device).reshape(2, 3, 4)
    obj = SimpleNamespace(
        weight=torch.tensor(weight, dtype=torch.float32, device=device),
        variance_epsilon=0.0,
    )
    for tensor in (x, obj.weight):
        assert tensor.device.type == "musa"

    out = MusaBackend().rms_norm(obj, x)

    # No residual: a plain tensor, never a pair.
    assert isinstance(out, torch.Tensor)
    assert out.device.type == "musa"
    assert out.dtype == torch.float32
    assert out.shape == x.shape
    _assert_close_to_oracle(out, _python_rms_norm(rows, weight, 0.0))
    # Hand-derived anchor row: mean square 25/4 = 6.25, rsqrt = 0.4.
    torch.testing.assert_close(
        out[0, 0].cpu(),
        torch.tensor([0.4, 0.8, 0.8, 3.2]),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.gpu
def test_rms_norm_with_residual_returns_sum_and_normalized():
    rows = [
        [1.0, 2.0, 2.0, 4.0],
        [-1.5, 0.25, 2.5, -0.75],
    ]
    residual_rows = [
        [0.5, 0.25, -0.5, 0.0],
        [0.5, -0.25, -0.5, 0.75],
    ]
    # Hand-summed dyadic rows: the fp32 device addition is exact, so the
    # returned residual can be checked bitwise.
    summed = [
        [1.5, 2.25, 1.5, 4.0],
        [-1.0, 0.0, 2.0, 0.0],
    ]
    weight = [1.0, 1.0, 1.0, 2.0]
    device = torch.device("musa")
    x = torch.tensor(rows, dtype=torch.float32, device=device)
    residual = torch.tensor(residual_rows, dtype=torch.float32, device=device)
    obj = SimpleNamespace(
        weight=torch.tensor(weight, dtype=torch.float32, device=device),
        variance_epsilon=0.0,
    )
    for tensor in (x, residual, obj.weight):
        assert tensor.device.type == "musa"

    result = MusaBackend().rms_norm(obj, x, residual)

    assert isinstance(result, tuple)
    assert len(result) == 2
    output, new_residual = result
    assert output.device.type == "musa"
    assert new_residual.device.type == "musa"
    assert output.dtype == torch.float32
    assert output.shape == x.shape
    assert new_residual.shape == x.shape
    assert torch.equal(new_residual.cpu(), torch.tensor(summed))
    _assert_close_to_oracle(output, _python_rms_norm(summed, weight, 0.0))
    # The sum must be out-of-place: neither caller tensor may change.
    assert torch.equal(x.cpu(), torch.tensor(rows))
    assert torch.equal(residual.cpu(), torch.tensor(residual_rows))


@pytest.mark.gpu
def test_rms_norm_epsilon_guards_zero_variance():
    rows = [
        [3.0, 4.0],
        [0.0, 0.0],
    ]
    weight = [2.0, 0.5]
    epsilon = 0.75
    device = torch.device("musa")
    x = torch.tensor(rows, dtype=torch.float32, device=device)
    obj = SimpleNamespace(
        weight=torch.tensor(weight, dtype=torch.float32, device=device),
        variance_epsilon=epsilon,
    )
    assert x.device.type == "musa"

    out = MusaBackend().rms_norm(obj, x)

    assert out.device.type == "musa"
    assert out.dtype == torch.float32
    _assert_close_to_oracle(out, _python_rms_norm(rows, weight, epsilon))
    # Zero row with eps > 0 must stay exactly zero — rsqrt(eps) is finite,
    # so no NaN may leak from a zero variance.
    assert torch.equal(out[1].cpu(), torch.zeros(2))


@pytest.mark.gpu
def test_silu_and_mul_matches_python_sigmoid_oracle():
    rows = [
        [2.0, -1.0, 0.5, 1.0, 2.0, -0.5],
        [-3.0, 0.25, 1.5, -0.5, 0.125, 4.0],
        [0.0, 6.0, -2.5, 3.0, 0.0, -1.25],
        [1.0, 1.0, 1.0, -1.0, 0.5, 2.0],
        [-0.5, 0.75, -4.0, 0.25, -2.0, 0.0],
        [5.0, -2.25, 0.125, 1.5, -0.75, 3.5],
    ]
    device = torch.device("musa")
    # 3D layout: the split is over the trailing 2*d width, here d = 3.
    x = torch.tensor(rows, dtype=torch.float32, device=device).reshape(2, 3, 6)
    assert x.device.type == "musa"

    out = MusaBackend().silu_and_mul(None, x)

    assert out.device.type == "musa"
    assert out.dtype == torch.float32
    assert out.shape == (2, 3, 3)
    _assert_close_to_oracle(out, _python_silu_and_mul(rows))
    # Hand-derived anchor pair: silu(2.0) = 2 / (1 + e^-2) = 1.7615941...
    torch.testing.assert_close(
        out[0, 0, 0].cpu(),
        torch.tensor(1.7615941559557646),
        rtol=1e-5,
        atol=1e-6,
    )
