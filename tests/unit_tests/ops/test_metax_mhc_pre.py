# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA"
)


@pytest.fixture(scope="module", autouse=True)
def select_launch():
    from vllm_fl.dispatch.backends.vendor.metax.kernel_tuning import (
        configure_mhc_pre_tuning,
    )

    configure_mhc_pre_tuning(dict(BLOCK_H=1024, num_warps=4, num_stages=2))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 31, 64, 128, 2048])
def test_fp32_projection_and_norm_changed_graph(n):
    from vllm.model_executor.kernels.mhc.torch import mhc_pre_torch
    from vllm.model_executor.layers.mhc import _apply_mhc_norm

    from vllm_fl.dispatch.backends.vendor.metax.patches.mhc import MacaMHCPreOp

    op = object.__new__(MacaMHCPreOp)
    from vllm_fl.dispatch import resolve_op

    op._fgv_pre_enabled = True
    op._projection = resolve_op("mhc_fp32_projection")
    op._from_projection = resolve_op("mhc_pre_from_projection")
    residual = torch.randn(n, 4, 4096, device="cuda", dtype=torch.bfloat16) * 0.25
    fn = torch.randn(24, 16384, device="cuda") * 0.002
    scale = torch.ones(3, device="cuda")
    base = torch.randn(24, device="cuda") * 0.1
    weight = torch.randn(4096, device="cuda", dtype=torch.bfloat16) * 0.1 + 1
    args = (fn, scale, base, 1e-5, 1e-6, 1e-6, 2.0, 20)
    op.forward_oot(residual, *args, norm_weight=weight, norm_eps=1e-5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = op.forward_oot(residual, *args, norm_weight=weight, norm_eps=1e-5)
    for _ in range(2):
        residual.copy_(torch.randn_like(residual) * 0.25)
        fn.copy_(torch.randn_like(fn) * 0.002)
        old = fn.clone()
        if n <= 4:
            reference_rows = []
            for row in residual.split(1):
                post, comb, value = mhc_pre_torch(row, *args)
                reference_rows.append(
                    (post, comb, _apply_mhc_norm(value, weight, 1e-5))
                )
            expected = tuple(torch.cat(part, dim=0) for part in zip(*reference_rows))
        else:
            post, comb, value = mhc_pre_torch(residual, *args)
            expected = (post, comb, _apply_mhc_norm(value, weight, 1e-5))
        for a in outputs:
            a.fill_(float("nan"))
        graph.replay()
        for a, b in zip(outputs, expected):
            torch.testing.assert_close(
                a,
                b,
                rtol=2e-5 if a.dtype == torch.float32 else 0.012,
                atol=2e-6 if a.dtype == torch.float32 else 0.012,
            )
        torch.testing.assert_close(fn, old, rtol=0, atol=0)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_disabled_tiny_pre_stays_native(monkeypatch, n):
    import flaggems_vllm

    from vllm_fl.dispatch.backends.vendor.metax.patches.mhc import MacaMHCPreOp

    def forbidden(*a, **k):
        raise AssertionError("Disabled tiny pre must keep the native path")

    monkeypatch.setattr(flaggems_vllm, "mhc_pre_from_projection", forbidden)
    op = object.__new__(MacaMHCPreOp)
    op._fgv_pre_enabled = False
    residual = torch.randn(n, 4, 4096, device="cuda", dtype=torch.bfloat16)
    args = (
        torch.randn(24, 16384, device="cuda") * 0.002,
        torch.ones(3, device="cuda"),
        torch.zeros(24, device="cuda"),
        1e-5,
        1e-6,
        1e-6,
        2.0,
        20,
    )
    actual = op.forward_oot(residual, *args)
    from vllm.model_executor.kernels.mhc.torch import mhc_pre_torch

    pieces = [mhc_pre_torch(row, *args, 1) for row in residual.split(1)]
    expected = tuple(torch.cat(part, dim=0) for part in zip(*pieces))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def _fp64_pre_reference(residual, fn, scale, base):
    x, fn, scale, base = (v.cpu().double() for v in (residual, fn, scale, base))
    flat = x.flatten(1)
    mix = (flat @ fn.t()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-5)
    pre = torch.sigmoid(mix[:, :4] * scale[0] + base[:4]) + 1e-6
    post = 2 * torch.sigmoid(mix[:, 4:8] * scale[1] + base[4:8])
    logits = (mix[:, 8:] * scale[2] + base[8:]).reshape(-1, 4, 4)
    comb = torch.softmax(logits, -1) + 1e-6
    comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    for _ in range(19):
        comb = comb / (comb.sum(-1, keepdim=True) + 1e-6)
        comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
    value = (pre[:, :, None] * x).sum(1).bfloat16()
    return post[:, :, None].float(), comb.float(), value


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_tiny_pre_independent_fp64_and_single_row_projection(monkeypatch, n):
    import flaggems_vllm

    from vllm_fl.dispatch.backends.vendor.metax.patches.mhc import MacaMHCPreOp

    torch.manual_seed(431 + n)
    residual = (torch.randn(n, 4, 4096, device="cuda") * 0.25).bfloat16()
    fn = torch.randn(24, 16384, device="cuda") * 0.002
    scale = torch.tensor([1.2, 0.8, 1.1], device="cuda")
    base = torch.randn(24, device="cuda") * 0.1
    expected = _fp64_pre_reference(residual, fn, scale, base)
    original = flaggems_vllm.mhc_pre_from_projection
    calls = []

    def observed(rows, projection, *args):
        assert rows.shape[0] == 1
        torch.testing.assert_close(
            projection, rows.flatten(1).float() @ fn.t(), rtol=0, atol=0
        )
        calls.append(1)
        return original(rows, projection, *args)

    op = object.__new__(MacaMHCPreOp)
    from vllm_fl.dispatch import resolve_op

    op._fgv_pre_enabled = True
    op._projection = resolve_op("mhc_fp32_projection")
    op._from_projection = observed
    actual = op.forward_oot(residual, fn, scale, base, 1e-5, 1e-6, 1e-6, 2.0, 20)
    assert len(calls) == n
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value.cpu(), reference)
