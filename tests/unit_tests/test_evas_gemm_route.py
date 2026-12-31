# Copyright (c) 2026 BAAI. All rights reserved.
"""Pin the EVAS ``torch.mm`` / ``torch.bmm`` routing and ``out=`` contract.

``patches/gemm.py`` routes LPU ``torch.mm`` / ``torch.bmm`` through
``flag_gems.mm`` / ``flag_gems.bmm``; calls with ``out=`` delegate to
``flag_gems.mm_out`` / ``flag_gems.bmm_out`` so the EVAS out-tensor contract
(empty/wrong-shape resize, non-contiguous staging, alias safety, overlap
rejection, dtype/device validation) is shared with FlagGems instead of a
local ``out.copy_``.  The import-failure fallback keeps the staged
resize-before-copy behavior.
"""

import importlib.util

import pytest
import torch


def _require_lpu():
    from tests.utils.device_utils import get_backend, is_accelerator_available

    if get_backend() != "evas" or not is_accelerator_available():
        pytest.skip("requires an LPU device")


def _require_out_contract():
    try:
        spec = importlib.util.find_spec(
            "flag_gems.runtime.backend._evas.utils.out_tensor"
        )
    except (ImportError, ModuleNotFoundError, ValueError):
        spec = None
    if spec is None:
        pytest.skip("requires the FlagGems EVAS out-tensor contract")


def _fake_lpu(monkeypatch, gemm):
    monkeypatch.setattr(gemm, "_on_lpu", lambda *tensors: True)
    monkeypatch.setattr(
        torch._C,
        "_is_torch_function_mode_enabled",
        lambda: False,
        raising=False,
    )


def test_mm_out_delegates_to_flag_gems_mm_out(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    _fake_lpu(monkeypatch, gemm)
    calls = []

    def fake_mm_out(a, b, *, out):
        calls.append((tuple(a.shape), tuple(b.shape), out))
        out.resize_(a.shape[0], b.shape[1])
        out.fill_(3.0)
        return out

    monkeypatch.setattr(gemm, "_FG_MM_OUT", fake_mm_out)
    monkeypatch.setattr(
        gemm, "_FG_MM", lambda a, b: pytest.fail("mm must not run when out is set")
    )
    out = torch.empty(0)
    a = torch.ones(2, 3)
    b = torch.ones(3, 4)
    ret = gemm._einsum_mm(a, b, out=out)
    assert ret is out
    assert out.shape == (2, 4)
    assert torch.equal(out, torch.full((2, 4), 3.0))
    assert calls == [((2, 3), (3, 4), out)]


def test_bmm_out_delegates_to_flag_gems_bmm_out(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    _fake_lpu(monkeypatch, gemm)
    calls = []

    def fake_bmm_out(a, b, out):
        calls.append((tuple(a.shape), tuple(b.shape), out))
        out.resize_(a.shape[0], a.shape[1], b.shape[2])
        out.fill_(4.0)
        return out

    monkeypatch.setattr(gemm, "_FG_BMM_OUT", fake_bmm_out)
    monkeypatch.setattr(
        gemm, "_FG_BMM", lambda a, b: pytest.fail("bmm must not run when out is set")
    )
    monkeypatch.setattr(
        gemm,
        "_use_triton_bmm",
        lambda *_: pytest.fail("out path must not gate on _use_triton_bmm"),
    )
    out = torch.empty(0)
    a = torch.ones(2, 3, 4)
    b = torch.ones(2, 4, 5)
    ret = gemm._einsum_bmm(a, b, out=out)
    assert ret is out
    assert out.shape == (2, 3, 5)
    assert calls == [((2, 3, 4), (2, 4, 5), out)]


def test_mm_out_dtype_fp32_casts_operands_before_mm_out(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    _fake_lpu(monkeypatch, gemm)
    seen = []

    def fake_mm_out(a, b, *, out):
        seen.append((a.dtype, b.dtype))
        out.resize_(1, 1)
        out.fill_(1.0)
        return out

    monkeypatch.setattr(gemm, "_FG_MM_OUT", fake_mm_out)
    a = torch.ones(1, 2, dtype=torch.bfloat16)
    b = torch.ones(2, 1, dtype=torch.bfloat16)
    out = torch.empty(0, dtype=torch.float32)
    ret = gemm._einsum_mm(a, b, out=out, out_dtype=torch.float32)
    assert ret is out
    assert seen == [(torch.float32, torch.float32)]


def test_mm_out_fallback_resizes_and_copies(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    _fake_lpu(monkeypatch, gemm)
    monkeypatch.setattr(gemm, "_FG_MM_OUT", False)
    monkeypatch.setattr(gemm, "_FG_MM", False)
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    b = torch.eye(3, dtype=torch.float32)
    ref = a @ b

    out = torch.empty(0)
    assert gemm._einsum_mm(a, b, out=out) is out
    assert out.shape == (2, 3)
    assert torch.equal(out, ref)

    wrong = torch.full((2, 2), -1.0)
    assert gemm._einsum_mm(a, b, out=wrong) is wrong
    assert wrong.shape == (2, 3)
    assert torch.equal(wrong, ref)


def test_bmm_out_fallback_resizes_and_copies(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    _fake_lpu(monkeypatch, gemm)
    monkeypatch.setattr(gemm, "_FG_BMM_OUT", False)
    monkeypatch.setattr(gemm, "_FG_BMM", False)
    a = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    b = torch.arange(40, dtype=torch.float32).reshape(2, 4, 5)
    ref = torch.bmm(a, b)

    out = torch.empty(0)
    assert gemm._einsum_bmm(a, b, out=out) is out
    assert out.shape == (2, 3, 5)
    torch.testing.assert_close(out, ref)

    wrong = torch.empty(1, 2, 5)
    assert gemm._einsum_bmm(a, b, out=wrong) is wrong
    assert wrong.shape == (2, 3, 5)
    torch.testing.assert_close(wrong, ref)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_evas_mm_bmm_out_dense_same_shape(dtype):
    _require_lpu()
    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(41)
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)

    a_cpu = torch.randn(4, 6, dtype=dtype)
    b_cpu = torch.randn(6, 5, dtype=dtype)
    ref = torch.mm(a_cpu.float(), b_cpu.float()).to(dtype)
    a = a_cpu.to(dev)
    b = b_cpu.to(dev)
    out = torch.empty((4, 5), dtype=dtype, device=dev)
    assert gemm._einsum_mm(a, b, out=out) is out
    torch.testing.assert_close(out.cpu(), ref, rtol=rtol, atol=atol)

    a3_cpu = torch.randn(2, 3, 4, dtype=dtype)
    b3_cpu = torch.randn(2, 4, 5, dtype=dtype)
    ref3 = torch.bmm(a3_cpu.float(), b3_cpu.float()).to(dtype)
    a3 = a3_cpu.to(dev)
    b3 = b3_cpu.to(dev)
    out3 = torch.empty((2, 3, 5), dtype=dtype, device=dev)
    assert gemm._einsum_bmm(a3, b3, out=out3) is out3
    torch.testing.assert_close(out3.cpu(), ref3, rtol=rtol, atol=atol)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_evas_mm_out_unified_contract(dtype):
    _require_lpu()
    _require_out_contract()
    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(31)
    a_cpu = torch.randn(4, 6, dtype=dtype)
    b_cpu = torch.randn(6, 5, dtype=dtype)
    ref = torch.mm(a_cpu.float(), b_cpu.float()).to(dtype)
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    a = a_cpu.to(dev)
    b = b_cpu.to(dev)

    out_empty = torch.empty(0, dtype=dtype, device=dev)
    assert gemm._einsum_mm(a, b, out=out_empty) is out_empty
    assert out_empty.shape == (4, 5)
    torch.testing.assert_close(out_empty.cpu(), ref, rtol=rtol, atol=atol)

    for bad_shape in ((2, 2), (1, 5), (4, 1), (2, 4, 5)):
        out_wrong = torch.full(bad_shape, -3.0, dtype=dtype, device=dev)
        assert gemm._einsum_mm(a, b, out=out_wrong) is out_wrong
        assert out_wrong.shape == (4, 5)
        torch.testing.assert_close(out_wrong.cpu(), ref, rtol=rtol, atol=atol)

    out_t = torch.empty((5, 4), dtype=dtype, device=dev).t()
    assert gemm._einsum_mm(a, b, out=out_t) is out_t
    assert out_t.stride() == (1, 4)
    torch.testing.assert_close(out_t.cpu(), ref, rtol=rtol, atol=atol)

    canvas = torch.full((8, 10), -9.0, dtype=dtype, device=dev)
    out_slice = canvas[::2, ::2]
    assert gemm._einsum_mm(a, b, out=out_slice) is out_slice
    assert out_slice.stride() == (20, 2)
    torch.testing.assert_close(out_slice.cpu(), ref, rtol=rtol, atol=atol)
    assert torch.equal(canvas[1::2].cpu(), torch.full((4, 10), -9.0, dtype=dtype))

    wrong_dtype = torch.float32 if dtype == torch.bfloat16 else torch.bfloat16
    out_bad_dtype = torch.empty((2, 2), dtype=wrong_dtype, device=dev)
    with pytest.raises(RuntimeError):
        gemm._einsum_mm(a, b, out=out_bad_dtype)
    assert out_bad_dtype.shape == (2, 2)

    out_cpu = torch.empty((2, 2), dtype=dtype)
    with pytest.raises(RuntimeError):
        gemm._einsum_mm(a, b, out=out_cpu)
    assert out_cpu.shape == (2, 2)

    out_overlap = torch.zeros((1, 5), dtype=dtype, device=dev).expand(4, 5)
    with pytest.raises(RuntimeError, match="single memory location"):
        gemm._einsum_mm(a, b, out=out_overlap)

    a_alias = a.clone()
    assert gemm._einsum_mm(a_alias, b, out=a_alias) is a_alias
    assert a_alias.shape == (4, 5)
    torch.testing.assert_close(a_alias.cpu(), ref, rtol=rtol, atol=atol)

    b_alias = b.clone()
    assert gemm._einsum_mm(a, b_alias, out=b_alias) is b_alias
    assert b_alias.shape == (4, 5)
    torch.testing.assert_close(b_alias.cpu(), ref, rtol=rtol, atol=atol)

    sq_cpu = torch.randn(4, 4, dtype=dtype)
    sq_ref = torch.mm(sq_cpu.float(), sq_cpu.float()).to(dtype)
    sq = sq_cpu.to(dev)
    assert gemm._einsum_mm(sq, sq, out=sq) is sq
    torch.testing.assert_close(sq.cpu(), sq_ref, rtol=rtol, atol=atol)

    out_k0 = torch.full((4, 5), 7.0, dtype=dtype, device=dev)
    a_k0 = torch.empty((4, 0), dtype=dtype, device=dev)
    b_k0 = torch.empty((0, 5), dtype=dtype, device=dev)
    assert gemm._einsum_mm(a_k0, b_k0, out=out_k0) is out_k0
    assert torch.equal(out_k0.cpu(), torch.zeros((4, 5), dtype=dtype))

    out_m0 = torch.empty((2, 2), dtype=dtype, device=dev)
    a_m0 = torch.empty((0, 6), dtype=dtype, device=dev)
    assert gemm._einsum_mm(a_m0, b, out=out_m0) is out_m0
    assert out_m0.shape == (0, 5)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_evas_bmm_out_unified_contract(dtype):
    _require_lpu()
    _require_out_contract()
    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(37)
    batch, m, k, n = 4, 3, 6, 5
    a_cpu = torch.randn((batch, m, k), dtype=dtype)
    b_cpu = torch.randn((batch, k, n), dtype=dtype)
    ref = torch.bmm(a_cpu.float(), b_cpu.float()).to(dtype)
    rtol, atol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    a = a_cpu.to(dev)
    b = b_cpu.to(dev)

    out_empty = torch.empty(0, dtype=dtype, device=dev)
    assert gemm._einsum_bmm(a, b, out=out_empty) is out_empty
    assert out_empty.shape == (batch, m, n)
    torch.testing.assert_close(out_empty.cpu(), ref, rtol=rtol, atol=atol)

    for bad_shape in ((1, m, n), (batch, 1, n), (2, 2)):
        out_wrong = torch.full(bad_shape, -2.0, dtype=dtype, device=dev)
        assert gemm._einsum_bmm(a, b, out=out_wrong) is out_wrong
        assert out_wrong.shape == (batch, m, n)
        torch.testing.assert_close(out_wrong.cpu(), ref, rtol=rtol, atol=atol)

    out_mla = torch.empty((m, batch, n), dtype=dtype, device=dev).transpose(0, 1)
    assert gemm._einsum_bmm(a, b, out=out_mla) is out_mla
    assert out_mla.stride() == (n, batch * n, 1)
    torch.testing.assert_close(out_mla.cpu(), ref, rtol=rtol, atol=atol)

    out_t12 = torch.empty((batch, n, m), dtype=dtype, device=dev).transpose(1, 2)
    assert gemm._einsum_bmm(a, b, out=out_t12) is out_t12
    assert out_t12.stride() == (n * m, 1, m)
    torch.testing.assert_close(out_t12.cpu(), ref, rtol=rtol, atol=atol)

    canvas = torch.full((batch * 2, m * 2, n * 2), -5.0, dtype=dtype, device=dev)
    out_slice = canvas[::2, ::2, ::2]
    assert gemm._einsum_bmm(a, b, out=out_slice) is out_slice
    torch.testing.assert_close(out_slice.cpu(), ref, rtol=rtol, atol=atol)
    assert torch.equal(
        canvas[1::2].cpu(), torch.full((batch, m * 2, n * 2), -5.0, dtype=dtype)
    )

    wrong_dtype = torch.float32 if dtype == torch.bfloat16 else torch.bfloat16
    out_bad_dtype = torch.empty((1, 2, 2), dtype=wrong_dtype, device=dev)
    with pytest.raises(RuntimeError):
        gemm._einsum_bmm(a, b, out=out_bad_dtype)
    assert out_bad_dtype.shape == (1, 2, 2)

    out_cpu = torch.empty((1, 2, 2), dtype=dtype)
    with pytest.raises(RuntimeError):
        gemm._einsum_bmm(a, b, out=out_cpu)
    assert out_cpu.shape == (1, 2, 2)

    out_overlap = torch.zeros((1, m, n), dtype=dtype, device=dev).expand(batch, m, n)
    with pytest.raises(RuntimeError, match="single memory location"):
        gemm._einsum_bmm(a, b, out=out_overlap)

    a_alias = a.clone()
    assert gemm._einsum_bmm(a_alias, b, out=a_alias) is a_alias
    assert a_alias.shape == (batch, m, n)
    torch.testing.assert_close(a_alias.cpu(), ref, rtol=rtol, atol=atol)

    b_alias = b.clone()
    assert gemm._einsum_bmm(a, b_alias, out=b_alias) is b_alias
    assert b_alias.shape == (batch, m, n)
    torch.testing.assert_close(b_alias.cpu(), ref, rtol=rtol, atol=atol)

    sq_cpu = torch.randn((batch, 4, 4), dtype=dtype)
    sq_ref = torch.bmm(sq_cpu.float(), sq_cpu.float()).to(dtype)
    sq = sq_cpu.to(dev)
    assert gemm._einsum_bmm(sq, sq, out=sq) is sq
    torch.testing.assert_close(sq.cpu(), sq_ref, rtol=rtol, atol=atol)

    out_k0 = torch.full((batch, m, n), 7.0, dtype=dtype, device=dev)
    a_k0 = torch.empty((batch, m, 0), dtype=dtype, device=dev)
    b_k0 = torch.empty((batch, 0, n), dtype=dtype, device=dev)
    assert gemm._einsum_bmm(a_k0, b_k0, out=out_k0) is out_k0
    assert torch.equal(out_k0.cpu(), torch.zeros((batch, m, n), dtype=dtype))

    out_b0 = torch.empty((2, 2, 2), dtype=dtype, device=dev)
    a_b0 = torch.empty((0, m, k), dtype=dtype, device=dev)
    b_b0 = torch.empty((0, k, n), dtype=dtype, device=dev)
    assert gemm._einsum_bmm(a_b0, b_b0, out=out_b0) is out_b0
    assert out_b0.shape == (0, m, n)


@pytest.mark.gpu
def test_evas_mm_out_dtype_fp32_contract():
    _require_lpu()
    _require_out_contract()
    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    dev = torch.zeros(1, device="lpu").device
    a = torch.tensor([[1.0, 2.0**-8]], dtype=torch.bfloat16).to(dev)
    b = torch.tensor([[1.0], [1.0]], dtype=torch.bfloat16).to(dev)

    out = torch.empty(0, dtype=torch.float32, device=dev)
    assert gemm._einsum_mm(a, b, out=out, out_dtype=torch.float32) is out
    assert out.shape == (1, 1)
    assert out.cpu().item() == 1.00390625

    out_wrong = torch.empty((2, 2), dtype=torch.float32, device=dev)
    assert gemm._einsum_mm(a, b, out=out_wrong, out_dtype=torch.float32) is out_wrong
    assert out_wrong.shape == (1, 1)
    assert out_wrong.cpu().item() == 1.00390625

    out_bad_dtype = torch.empty((2, 2), dtype=torch.bfloat16, device=dev)
    with pytest.raises(RuntimeError):
        gemm._einsum_mm(a, b, out=out_bad_dtype, out_dtype=torch.float32)
    assert out_bad_dtype.shape == (2, 2)
