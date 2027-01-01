# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Public FGV post reuse with native FP32 mHC pre semantics retained."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA"
)


@pytest.fixture(scope="module", autouse=True)
def selected_launch_config():
    from vllm_fl.dispatch.backends.vendor.metax.kernel_tuning import (
        configure_mhc_post_tuning,
    )
    from vllm_fl.dispatch.config import get_effective_config

    choice = get_effective_config().get("kernel_launch_configs", {}).get("mhc_post")
    if choice and choice.get("enabled", False):
        configure_mhc_post_tuning(choice)


def _inputs(n):
    x = torch.randn(n, 4096, device="cuda", dtype=torch.bfloat16) * 0.25
    residual = torch.randn(n, 4, 4096, device="cuda", dtype=torch.bfloat16) * 0.25
    post = torch.rand(n, 4, 1, device="cuda") * 2
    comb = torch.randn(n, 4, 4, device="cuda").softmax(-1)
    return x, residual, post, comb


def _reference(x, residual, post, comb):
    x, residual, post, comb = (v.cpu().double() for v in (x, residual, post, comb))
    return (comb.transpose(1, 2) @ residual + post * x[:, None]).bfloat16()


def _op(enabled):
    from vllm_fl.dispatch.backends.vendor.metax.patches.mhc import MacaMHCPostOp

    op = object.__new__(MacaMHCPostOp)
    from vllm_fl.dispatch import resolve_op

    op._fgv_post_enabled = enabled
    if enabled:
        op._post = resolve_op("mhc_post")
    return op


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 16, 31, 64, 128, 256, 2048])
def test_post_fp32_accumulation_and_changed_graph(n):
    from vllm.model_executor.kernels.mhc.torch import mhc_post_torch

    op = _op(True)
    inputs = _inputs(n)
    initial = op.forward_oot(*inputs)
    torch.testing.assert_close(initial.cpu(), _reference(*inputs), rtol=0.01, atol=0.02)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = op.forward_oot(*inputs)
    for _ in range(2):
        for target, source in zip(inputs, _inputs(n)):
            target.copy_(source)
        expected = _reference(*inputs)
        native = mhc_post_torch(*inputs)
        result.fill_(torch.nan)
        graph.replay()
        torch.testing.assert_close(result.cpu(), expected, rtol=0.01, atol=0.02)
        torch.testing.assert_close(result, native, rtol=0.01, atol=0.02)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_disabled_small_batches_keep_native_post(monkeypatch, n):
    import flaggems_vllm

    from vllm.model_executor.kernels.mhc.torch import mhc_post_torch

    def forbidden(*args, **kwargs):
        raise AssertionError("Disabled small post must keep the native path")

    monkeypatch.setattr(flaggems_vllm, "mhc_post", forbidden)
    inputs = _inputs(n)
    actual = _op(False).forward_oot(*inputs)
    torch.testing.assert_close(actual, mhc_post_torch(*inputs), rtol=0, atol=0)


def test_post_execution_failure_is_not_retried(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax.patches import mhc

    def failed(*args, **kwargs):
        raise RuntimeError("injected post execution failure")

    def forbidden(*args, **kwargs):
        raise AssertionError("Native post must not retry an executing kernel")

    op = _op(True)
    op._post = failed
    monkeypatch.setattr(mhc, "mhc_post_torch", forbidden)
    with pytest.raises(RuntimeError, match="injected post execution"):
        op.forward_oot(*_inputs(16))


def test_mhc_post_tuning_rejects_invalid_tiles():
    from vllm_fl.dispatch.backends.vendor.metax.kernel_tuning import (
        configure_mhc_post_tuning,
    )

    for tile in (0, 96, 16384):
        with pytest.raises(ValueError, match="power of two"):
            configure_mhc_post_tuning(dict(BLOCK_H=tile, num_warps=4, num_stages=1))


def test_post_registration_failure_rolls_back_all_three_ops(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax.patches import mhc

    registry = {}
    monkeypatch.setattr(mhc, "op_registry_oot", registry)
    for base in (mhc.MHCPreOp, mhc.MHCFusedPostPreOp):
        monkeypatch.setattr(
            base,
            "register_oot",
            lambda impl, name=base.__name__: registry.update({name: impl}),
        )

    def failed(impl):
        raise RuntimeError("injected post registration failure")

    monkeypatch.setattr(mhc.MHCPostOp, "register_oot", failed)
    with pytest.raises(RuntimeError, match="injected post registration"):
        mhc._register_mhc()
    assert registry == {}


def test_post_registration_conflict_is_checked_before_mutation(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax.patches import mhc

    existing = object()
    registry = {"MHCPostOp": existing}
    monkeypatch.setattr(mhc, "op_registry_oot", registry)

    def forbidden(impl):
        raise AssertionError("Preflight must finish before any registration")

    monkeypatch.setattr(mhc.MHCPreOp, "register_oot", forbidden)
    with pytest.raises(RuntimeError, match="Conflicting OOT registration"):
        mhc._register_mhc()
    assert registry == {"MHCPostOp": existing}
