# Copyright (c) 2026 BAAI. All rights reserved.
"""Pin the FlagGems routing of ``torch.sum`` on EVAS and its numeric contract.

Native ``torch_lpu`` ``sum(dim=0)`` silently corrupts its output when the
inner stride exceeds ``2**21`` elements: the P1-5 shape ``(4, 4096, 1152)``
yields NaN in bf16 (77.6 percent of elements wrong) and a 88.7 percent fp32
mismatch, while ``K == 2**21`` and smaller stay exact. The EVAS blacklist
keeps all four ``torch.sum`` selectors enabled in FlagGems.

The routed numerical cases use the shipped blacklist directly, independent
of environment overrides. The native negative control detects a silent
fallback on the affected shape.

Boolean reduces: FlagGems promotes them to an int64 output whose scalar store
the EVAS compiler rejects (``PassManager::run failed``; first hit was the
graph-arm engine init through ``warmup_kernels`` -> sampler). The guard in
``patches/sum_dtype_guard.py`` accumulates in int32 and casts back, so the
tests below install it first and pin the torch-visible semantics: int64 output,
exact counts, and an untouched float path.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import yaml

_GAP = (
    Path(__file__).resolve().parents[2]
    / "vllm_fl"
    / "dispatch"
    / "config"
    / "evas.yaml"
)
_SUM_OPS = ("sum", "sum_dim", "sum_out", "sum_dim_out")


def _require_lpu():
    from tests.utils.device_utils import get_backend, is_accelerator_available

    if get_backend() != "evas" or not is_accelerator_available():
        pytest.skip("requires an LPU device")


@pytest.fixture(scope="module", autouse=True)
def _sum_dtype_guard():
    """Install the bool-sum guard once; the runtime worker installs it too."""
    from vllm_fl.dispatch.backends.vendor.evas.patches.sum_dtype_guard import (
        install_evas_sum_dtype_guard,
    )

    if not install_evas_sum_dtype_guard():
        pytest.skip("flag_gems is unavailable for the bool-sum guard")
    # Idempotent: a second call must not re-wrap the wrappers.
    assert install_evas_sum_dtype_guard()


def _require_flag_gems_use_gems():
    flag_gems = pytest.importorskip("flag_gems")
    if not hasattr(flag_gems, "use_gems"):
        pytest.skip("installed flag_gems lacks use_gems")
    return flag_gems


def _yaml_blacklist() -> list[str]:
    return yaml.safe_load(_GAP.read_text(encoding="utf-8"))["flagos_blacklist"]


def test_evas_default_policy_keeps_all_sum_overloads_enabled(monkeypatch):
    from vllm_fl.utils import get_flag_gems_whitelist_blacklist, use_flaggems_op

    monkeypatch.setenv("VLLM_FL_PLATFORM", "evas")
    monkeypatch.setenv("USE_FLAGGEMS", "1")
    monkeypatch.delenv("VLLM_FL_FLAGOS_WHITELIST", raising=False)
    monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST", raising=False)
    monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", raising=False)

    with patch("vllm.platforms.current_platform", SimpleNamespace(vendor_name="evas")):
        whitelist, blacklist = get_flag_gems_whitelist_blacklist()
        assert whitelist is None
        assert blacklist == _yaml_blacklist()
        assert all(use_flaggems_op(op) for op in _SUM_OPS)


def _bad_fraction(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (got.cpu().float() - ref.float()).abs()
    rel = diff / ref.float().abs().clamp_min(1e-3)
    return (rel > 1e-2).float().mean().item()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((4, 4096, 1152), torch.bfloat16),  # the P1-5 shape, K = 4.72M
        ((4, 4096, 1152), torch.float32),
        ((8, 2048, 2048), torch.bfloat16),  # K = 4.19M, MoE-like rows
        ((4, 2048, 1024), torch.bfloat16),  # K == 2**21 boundary, must stay exact
    ],
    ids=["p15-bf16", "p15-fp32", "moe-big-bf16", "boundary-2p21"],
)
def test_flaggems_sum_dim0_is_exact(shape, dtype):
    _require_lpu()
    flag_gems = _require_flag_gems_use_gems()

    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(7)
    x_cpu = torch.randn(*shape, dtype=dtype)
    ref = x_cpu.sum(dim=0)
    x = x_cpu.to(dev)
    with flag_gems.use_gems(exclude=_yaml_blacklist()):
        got = x.sum(dim=0)
    assert got.dtype == ref.dtype
    rtol, atol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    torch.testing.assert_close(got.cpu().float(), ref.float(), rtol=rtol, atol=atol)
    assert _bad_fraction(got, ref) == 0.0


@pytest.mark.gpu
def test_native_sum_dim0_corruption_negative_control():
    """Without the routing, the same reduce must be visibly broken.

    This is the positive control for the test above: if a runtime change ever
    made the native reduce correct, this test fails loudly instead of leaving
    the routing test green for the wrong reason.
    """
    _require_lpu()
    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(7)
    x_cpu = torch.randn(4, 4096, 1152, dtype=torch.bfloat16)
    ref = x_cpu.sum(dim=0)
    native = x_cpu.to(dev).sum(dim=0)
    assert _bad_fraction(native, ref) > 0.5


@pytest.mark.gpu
def test_native_sum_dim0_exact_at_boundary():
    """K == 2**21 is the exactness boundary and must not regress silently."""
    _require_lpu()
    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(7)
    x_cpu = torch.randn(4, 2048, 1024, dtype=torch.bfloat16)
    ref = x_cpu.sum(dim=0)
    native = x_cpu.to(dev).sum(dim=0)
    assert _bad_fraction(native, ref) == 0.0


@pytest.mark.gpu
def test_bool_sum_routed_to_flaggems_keeps_int64_semantics():
    """A guarded bool reduce must still look like torch: int64, exact counts.

    Without the guard the routed kernel asks for an int64 output and the EVAS
    compiler rejects the scalar store, which is what killed the graph-arm
    engine init through the sampler warmup.
    """
    _require_lpu()
    flag_gems = _require_flag_gems_use_gems()

    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(11)
    m_cpu = torch.rand(4, 1000) > 0.5
    ref_dim = m_cpu.sum(dim=-1)
    ref_all = m_cpu.sum()

    m = m_cpu.to(dev)
    with flag_gems.use_gems(exclude=_yaml_blacklist()):
        got_dim = m.sum(dim=-1)
        got_all = m.sum()
        out = torch.empty(4, dtype=torch.int64, device=dev)
        torch.sum(m, dim=-1, out=out)

    for got in (got_dim, got_all, out):
        assert got.dtype == torch.int64
    assert torch.equal(got_dim.cpu(), ref_dim)
    assert torch.equal(got_all.cpu(), ref_all)
    assert torch.equal(out.cpu(), ref_dim)


@pytest.mark.gpu
def test_bool_sum_explicit_dtype_passes_through():
    """An explicit dtype is the caller's business; the guard must not rewrite it."""
    _require_lpu()
    flag_gems = _require_flag_gems_use_gems()

    dev = torch.zeros(1, device="lpu").device
    torch.manual_seed(13)
    m = torch.rand(16, 64, device=dev) > 0.5
    with flag_gems.use_gems(exclude=_yaml_blacklist()):
        got = m.sum(dim=-1, dtype=torch.int32)
    assert got.dtype == torch.int32
    assert torch.equal(got.cpu().to(torch.int64), m.cpu().sum(dim=-1))


@pytest.mark.gpu
def test_bool_sum_out_resizes_empty_and_wrong_shaped_out():
    """Bool out= variants must keep the FlagGems out shape/resize contract."""
    _require_lpu()
    flag_gems = _require_flag_gems_use_gems()

    dev = torch.zeros(1, device="lpu").device
    m_cpu = torch.tensor([[True, True, False], [True, True, True]], dtype=torch.bool)
    expected = [2, 3]
    m = m_cpu.to(dev)

    out_empty = torch.empty(0, dtype=torch.int64, device=dev)
    ret = flag_gems.sum_dim_out(m, -1, out=out_empty)
    assert ret is out_empty
    assert out_empty.shape == (2,)
    assert out_empty.cpu().tolist() == expected

    out_wrong = torch.full((2, 2), -1, dtype=torch.int64, device=dev)
    ret = flag_gems.sum_dim_out(m, -1, out=out_wrong)
    assert ret is out_wrong
    assert out_wrong.shape == (2,)
    assert out_wrong.cpu().tolist() == expected

    out_scalar = torch.full((2, 2), -1, dtype=torch.int64, device=dev)
    ret = flag_gems.sum_out(m, out=out_scalar)
    assert ret is out_scalar
    assert out_scalar.shape == ()
    assert out_scalar.cpu().item() == 5

    base = torch.full((5,), -7, dtype=torch.int64, device=dev)
    out_nc = base[::2][:2]
    ret = flag_gems.sum_dim_out(m, -1, out=out_nc)
    assert ret is out_nc
    assert out_nc.stride() == (2,)
    assert out_nc.cpu().tolist() == expected
    assert base.cpu().tolist() == [2, -7, 3, -7, -7]
