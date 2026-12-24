# Copyright (c) 2026 BAAI. All rights reserved.
"""Non-dense view contracts for EVAS cat/tril without a framework guard.

FlagGems EVAS concatenation and triangular kernels accept offset, strided and
broadcast views on LPU directly. These cases pin the routing and results that
used to be protected by the framework dense-input guard.
"""

from pathlib import Path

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


def _require_lpu():
    from tests.utils.device_utils import get_backend, is_accelerator_available

    if get_backend() != "evas" or not is_accelerator_available():
        pytest.skip("requires an LPU device")


def _require_flag_gems_use_gems():
    flag_gems = pytest.importorskip("flag_gems")
    if not hasattr(flag_gems, "use_gems"):
        pytest.skip("installed flag_gems lacks use_gems")
    return flag_gems


def _yaml_blacklist() -> list[str]:
    return yaml.safe_load(_GAP.read_text(encoding="utf-8"))["flagos_blacklist"]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.bool, torch.uint8]
)
def test_cat_handles_non_dense_views(dtype):
    _require_lpu()
    flag_gems = _require_flag_gems_use_gems()
    dev = torch.zeros(1, device="lpu").device

    base_cpu = torch.arange(24).reshape(6, 4).to(dtype)
    if dtype == torch.bool:
        base_cpu = (base_cpu % 2) == 0
    elif dtype == torch.uint8:
        base_cpu = (base_cpu % 16).to(torch.uint8)
    base = base_cpu.to(dev)
    off = base[1:4]
    transposed = base[:4].t()
    expanded = base[:1].expand(3, 4)

    with flag_gems.use_gems(exclude=_yaml_blacklist()):
        got_off = torch.cat([off, off], 0)
        got_transposed = torch.cat([transposed, transposed], 1)
        got_expanded = torch.cat([expanded, expanded], 0)
        got_stack = torch.stack([expanded, expanded], 0)

    assert torch.equal(got_off.cpu(), torch.cat([base_cpu[1:4]] * 2, 0))
    assert torch.equal(got_transposed.cpu(), torch.cat([base_cpu[:4].t()] * 2, 1))
    assert torch.equal(
        got_expanded.cpu(), torch.cat([base_cpu[:1].expand(3, 4)] * 2, 0)
    )
    assert torch.equal(got_stack.cpu(), torch.stack([base_cpu[:1].expand(3, 4)] * 2, 0))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.bool, torch.uint8]
)
def test_tril_handles_non_dense_views(dtype):
    _require_lpu()
    flag_gems = _require_flag_gems_use_gems()
    dev = torch.zeros(1, device="lpu").device

    base_cpu = torch.arange(16).reshape(4, 4).to(dtype)
    if dtype == torch.bool:
        base_cpu = (base_cpu % 3) == 0
    elif dtype == torch.uint8:
        base_cpu = (base_cpu % 16).to(torch.uint8)
    q = base_cpu[:-1].to(dev)

    with flag_gems.use_gems(exclude=_yaml_blacklist()):
        got_offset = torch.tril(q)
        got_transposed = torch.tril(q.t())
        ip_cpu = base_cpu.mul(1) if dtype != torch.bool else base_cpu.clone()
        ip = ip_cpu.to(dev)
        target = ip[1:4]
        ret = target.tril_()

    assert ret is target
    assert torch.equal(got_offset.cpu(), torch.tril(base_cpu[:-1]))
    assert torch.equal(got_transposed.cpu(), torch.tril(base_cpu[:-1].t()))
    assert torch.equal(ip.cpu()[1:4], torch.tril(ip_cpu[1:4]))
    assert torch.equal(ip.cpu()[0], ip_cpu[0])


@pytest.mark.gpu
def test_cat_and_tril_out_write_non_dense_views():
    _require_lpu()
    flag_gems = _require_flag_gems_use_gems()
    dev = torch.zeros(1, device="lpu").device

    base_cpu = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    base = base_cpu.to(dev)
    q_cpu = base_cpu[1:5]
    q = base[1:5]

    with flag_gems.use_gems(exclude=_yaml_blacklist()):
        out_base = torch.full((6, 4), -1.0, device=dev)
        out_view = out_base[1:5]
        ret = torch.tril(q, out=out_view)
        cat_base = torch.full((8, 4), -1.0, device=dev)
        cat_view = cat_base[2:6]
        cat_ret = torch.cat([q[:2], q[:2]], 0, out=cat_view)

    assert ret is out_view
    assert torch.equal(out_view.cpu(), torch.tril(q_cpu))
    assert torch.all(out_base[0].cpu() == -1.0)
    assert torch.all(out_base[5].cpu() == -1.0)
    assert cat_ret is cat_view
    assert torch.equal(cat_view.cpu(), torch.cat([q_cpu[:2]] * 2, 0))
    assert torch.all(cat_base[:2].cpu() == -1.0)
    assert torch.all(cat_base[6:].cpu() == -1.0)
