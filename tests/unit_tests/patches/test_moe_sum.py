from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_fl.patches import moe_sum


def test_moe_sum_patch_routes_nonempty_and_guards_empty(monkeypatch):
    calls = []
    ops = ModuleType("fake_vllm_custom_ops")
    ops.moe_sum = lambda input, output: calls.append(("original", input, output))

    monkeypatch.setattr(
        moe_sum, "use_flaggems_op", lambda op_name: op_name == "moe_sum"
    )
    monkeypatch.setattr(
        moe_sum,
        "_dispatch_moe_sum",
        lambda input, output: calls.append(("dispatch", input, output)),
    )

    assert moe_sum.patch_vllm_moe_sum(ops) is True
    assert moe_sum.patch_vllm_moe_sum(ops) is False

    nonempty_input = torch.empty(1, 3, 8)
    nonempty_output = torch.empty(1, 8)
    ops.moe_sum(nonempty_input, nonempty_output)
    ops.moe_sum(torch.empty(0, 3, 8), nonempty_output)

    assert calls == [("dispatch", nonempty_input, nonempty_output)]
    assert ops.moe_sum._vllm_fl_original is not ops.moe_sum


@pytest.mark.parametrize("in_stride,out_stride", [(2, 1), (1, 2)])
def test_moe_sum_patch_uses_stride_safe_fallback(monkeypatch, in_stride, out_stride):
    ops = ModuleType("fake_vllm_custom_ops")
    ops.moe_sum = lambda input, output: None

    monkeypatch.setattr(moe_sum, "use_flaggems_op", lambda op_name: True)
    monkeypatch.setattr(
        moe_sum,
        "_dispatch_moe_sum",
        lambda input, output: pytest.fail(
            "strided tensors should use the Torch fallback"
        ),
    )

    assert moe_sum.patch_vllm_moe_sum(ops) is True
    inp = torch.arange(24 * in_stride).float().reshape(1, 3, -1)[..., ::in_stride]
    storage = torch.full((1, 8 * out_stride), -1.0)
    expected = storage.clone()
    expected[..., ::out_stride] = inp.sum(1)
    ops.moe_sum(inp, storage[..., ::out_stride])
    torch.testing.assert_close(storage, expected)


def test_moe_sum_patch_respects_flaggems_disable(monkeypatch):
    ops = ModuleType("fake_vllm_custom_ops")
    original = lambda input, output: None
    ops.moe_sum = original

    monkeypatch.setattr(moe_sum, "use_flaggems_op", lambda op_name: False)

    assert moe_sum.patch_vllm_moe_sum(ops) is False
    assert ops.moe_sum is original


def test_upstream_moe_sum_entrypoint_uses_worker_adapter(monkeypatch):
    import vllm._custom_ops as ops

    calls = []

    def dispatch(input, output):
        calls.append("dispatch")
        output.copy_(input.sum(dim=1))

    monkeypatch.setattr(ops, "moe_sum", lambda input, output: None)
    monkeypatch.setattr(moe_sum, "use_flaggems_op", lambda op_name: True)
    monkeypatch.setattr(moe_sum, "_dispatch_moe_sum", dispatch)

    assert moe_sum.patch_vllm_moe_sum() is True
    input = torch.ones(2, 3, 4)
    output = torch.empty(2, 4)
    ops.moe_sum(input, output)

    assert calls == ["dispatch"]
    torch.testing.assert_close(output, torch.full((2, 4), 3.0))


@pytest.mark.parametrize("backend", ["aiter", "flag_gems", "flaggems_vllm"])
def test_strided_moe_sum_preserves_output_storage(monkeypatch, backend):
    import sys

    from vllm_fl.dispatch.backends.flaggems.impl import fused_moe
    from vllm_fl.dispatch.backends.vendor.hygon.impl.fused_moe import moe_sum_hygon

    inp = torch.randn(4, 6, 32)[::2, 1::2, 1::2]
    storage = torch.full((4, 32), -1000.0)
    out = storage[::2, 1::2]
    expected = storage.clone()
    expected[::2, 1::2] = inp.sum(1)
    calls = []

    def kernel(x, y):
        calls.append(backend)
        if backend == "flaggems_vllm":
            assert x is inp and y is out
        else:
            assert x.is_contiguous() and y.is_contiguous()
        y.copy_(x.sum(1))

    package = SimpleNamespace(moe_sum=kernel)
    if backend == "aiter":
        monkeypatch.setitem(
            sys.modules,
            "aiter.ops.triton.fused_moe",
            SimpleNamespace(triton_moe_sum=kernel),
        )
        op = moe_sum_hygon
    else:
        monkeypatch.setenv(
            "VLLM_FL_USE_FLAGGEMS_VLLM", "1" if backend == "flaggems_vllm" else "0"
        )
        monkeypatch.setitem(sys.modules, backend, package)
        op = fused_moe.moe_sum_flaggems

    op(inp, out)
    op(inp[:0], out[:0])
    assert calls == [backend]
    torch.testing.assert_close(storage, expected)


@pytest.mark.parametrize("backend", ["flagos", "vendor:hygon", "reference"])
def test_wna16_moe_sum_dispatch_on_hygon(backend):
    import os

    from vllm.platforms import current_platform

    from vllm_fl.dispatch import SelectionPolicy, policy_context
    from vllm_fl.quantization.wna16.moe_experts import _moe_sum

    if getattr(current_platform, "vendor_name", None) != "hygon":
        pytest.skip("requires Hygon hardware")
    if backend == "vendor:hygon" and os.getenv("VLLM_ROCM_USE_AITER") != "1":
        pytest.skip("requires the AITER backend")
    policy = SelectionPolicy.from_dict(strict=True, per_op_order={"moe_sum": [backend]})
    with policy_context(policy):
        for in_stride, out_stride in [(1, 1), (2, 1), (1, 2), (2, 2)]:
            inp = (
                torch.randint(
                    -128, 128, (7, 8, 256 * in_stride), device="cuda"
                ).bfloat16()
                / 16
            )
            inp = inp[..., ::in_stride]
            storage = inp.new_full((7, 256 * out_stride), -1000)
            out = storage[..., ::out_stride]
            expected = storage.clone()
            expected[..., ::out_stride] = inp.float().sum(1).to(out.dtype)
            _moe_sum(inp, out)
            torch.testing.assert_close(storage, expected, atol=0, rtol=0)
            _moe_sum(inp[:0], out[:0])
