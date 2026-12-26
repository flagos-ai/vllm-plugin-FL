# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU-mocked contract tests for the EVAS flashevo XCCL collective patch."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches import (
    _patch_utils,
    flashevo_ccl as mod,
)


@pytest.fixture(autouse=True)
def _restore_module_state(monkeypatch):
    monkeypatch.setattr(
        mod.torch,
        "lpu",
        SimpleNamespace(
            current_device=lambda: 0,
            is_current_stream_capturing=lambda: False,
        ),
        raising=False,
    )
    monkeypatch.setattr(mod, "_FLASHEVO_CCL_PATCHED", False)
    monkeypatch.setattr(mod, "_FLASH_EVO_DIST_INITIALIZED", False)
    monkeypatch.setattr(mod, "_FLASH_EVO_DIST_GROUP", None)
    monkeypatch.setattr(mod, "_FLASH_EVO_CLEANUP_REGISTERED", False)


def _fake_comm(
    device_type="lpu", flagcx_disabled=True, rank=0, world=4, global_world=4
):
    return SimpleNamespace(
        device=SimpleNamespace(type=device_type) if device_type else None,
        pyflagcx_comm=(
            SimpleNamespace(disabled=flagcx_disabled)
            if flagcx_disabled is not None
            else None
        ),
        rank=rank,
        rank_in_group=rank,
        world_size=world,
        global_rank=0,
        global_world_size=global_world,
        ranks=list(range(world)),
        device_group="fake-group",
    )


@pytest.fixture
def fake_fe(monkeypatch):
    """Fake flash_evo module with an in-memory record of collective calls."""
    calls = []

    def dist_all_reduce(send, recv, op):
        calls.append(("all_reduce", tuple(send.shape), send.dtype, op))
        recv.copy_(send * 4)

    def dist_all_gather(out, inp):
        calls.append(("all_gather", tuple(out.shape), tuple(inp.shape)))
        # Fill die-major out with value = row index so permutation is observable.
        out.copy_(
            torch.arange(out.shape[0], dtype=out.dtype).reshape(
                out.shape[0], *out.shape[1:]
            )
        )

    fe = SimpleNamespace(
        dist_all_reduce=dist_all_reduce,
        dist_all_gather=dist_all_gather,
        LIB=SimpleNamespace(
            set_stream=lambda s: None,
            vllm_fusedop_init=lambda d: calls.append(("init_dev", d)),
            dist_init_process_group=lambda r, w, s: calls.append(("init_pg", r, w)),
            dist_destroy_process_group=lambda: calls.append(("destroy_pg",)),
        ),
        _calls=calls,
    )
    monkeypatch.setattr(mod, "_flash_evo_dist", lambda: fe)
    monkeypatch.setattr(mod, "_set_flash_evo_stream", lambda f: None)
    monkeypatch.setattr(mod, "_after_collective", lambda: None)
    monkeypatch.setattr(mod, "_ensure_row_split", lambda t: t)
    return fe


def test_patch_install_idempotent_and_rollback(monkeypatch):
    orig_ar = lambda self, x: ("orig_ar", x)

    class FakeCommunicatorFL:
        all_reduce = orig_ar
        reduce_scatter = lambda self, x: x
        reduce_scatterv = lambda self, x: x
        all_gather = lambda self, x: x
        all_gatherv = lambda self, x: x
        destroy = lambda self: "orig_destroy"

    fake_pkg = types.ModuleType("vllm_fl.distributed.communicator")
    fake_pkg.CommunicatorFL = FakeCommunicatorFL
    monkeypatch.setitem(sys.modules, "vllm_fl.distributed.communicator", fake_pkg)

    mark = _patch_utils.undo_mark()
    try:
        assert mod.patch_flashevo_ccl() is True
        assert FakeCommunicatorFL.all_reduce is not orig_ar
        # Second install is a no-op and does not stack wrappers.
        wrapped = FakeCommunicatorFL.all_reduce
        assert mod.patch_flashevo_ccl() is False
        assert FakeCommunicatorFL.all_reduce is wrapped
    finally:
        _patch_utils.undo_to(mark)

    assert FakeCommunicatorFL.all_reduce is orig_ar
    assert FakeCommunicatorFL().destroy() == "orig_destroy"
    assert mod.is_patched(FakeCommunicatorFL, mod._PATCH_FLAG) is False


def test_wrapped_passthrough_for_non_lpu_or_working_flagcx(fake_fe):
    orig = lambda self, x: ("orig", x)
    wrapped = mod._wrap(orig, mod._lpu_all_reduce)
    t = torch.ones(4, 8)
    for comm in (
        _fake_comm(device_type="cpu"),
        _fake_comm(flagcx_disabled=None),
        _fake_comm(flagcx_disabled=False),
    ):
        assert wrapped(comm, t) == ("orig", t)
    assert fake_fe._calls == []


def test_missing_flash_evo_falls_back_without_error(monkeypatch):
    monkeypatch.setattr(mod, "_flash_evo_dist", lambda: None)
    reduced = []

    def fake_all_reduce(out, group=None):
        reduced.append(group)
        out.add_(1.0)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    comm = _fake_comm()
    x = torch.ones(2, 4)
    out = mod._lpu_all_reduce(comm, x)
    assert torch.equal(out, torch.full((2, 4), 2.0))
    assert torch.equal(x, torch.ones(2, 4))  # input not mutated
    assert reduced == ["fake-group"]


def test_flash_evo_for_skips_non_activation_and_rejects_subgroup(fake_fe):
    assert mod._flash_evo_for(_fake_comm(), torch.tensor([1, 2, 3])) is None
    assert mod._flash_evo_for(_fake_comm(), torch.ones(8)) is None
    with pytest.raises(RuntimeError, match="subgroup"):
        mod._flash_evo_for(_fake_comm(world=2, global_world=4), torch.ones(4, 8))
    assert fake_fe._calls == []


def test_dist_init_failure_disables_gracefully(monkeypatch):
    def boom(dev):
        raise RuntimeError("no fabric")

    fe = SimpleNamespace(LIB=SimpleNamespace(vllm_fusedop_init=boom))
    monkeypatch.setattr(mod, "_flash_evo_dist", lambda: fe)
    monkeypatch.setattr(
        mod.torch, "lpu", SimpleNamespace(current_device=lambda: 0), raising=False
    )
    assert mod._ensure_flash_evo_dist(0, 4) is False
    assert mod._FLASH_EVO_DIST_INITIALIZED is False


def test_dist_mismatched_group_rejected(monkeypatch):
    monkeypatch.setattr(mod, "_FLASH_EVO_DIST_INITIALIZED", True)
    monkeypatch.setattr(mod, "_FLASH_EVO_DIST_GROUP", (0, 4))
    with pytest.raises(RuntimeError, match="already initialized"):
        mod._ensure_flash_evo_dist(1, 8)


def test_all_reduce_odd_rows_padded_trimmed_and_dtype_preserved(fake_fe):
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.bfloat16)
    orig = x.clone()
    out = mod._fe_all_reduce_sum(fake_fe, x)
    # Odd row padded to 4 rows (mirrored last row) before dist_all_reduce.
    assert fake_fe._calls[0][0] == "all_reduce"
    assert fake_fe._calls[0][1] == (4, 2)
    # bf16 widened to fp32 for xccl and cast back afterwards.
    assert fake_fe._calls[0][2] == torch.float32
    assert out.dtype == torch.bfloat16
    assert out.shape == (3, 2)
    assert torch.equal(out, orig * 4)
    assert torch.equal(x, orig)


def test_dd_all_gather_odd_rows_returns_rank_major_shape(fake_fe, monkeypatch):
    fake_torch_lpu = SimpleNamespace(
        empty_with_format=lambda shape, dtype, device, split_dim: torch.zeros(
            shape, dtype=dtype
        )
    )
    monkeypatch.setitem(sys.modules, "torch_lpu", fake_torch_lpu)
    x = torch.zeros((3, 4), dtype=torch.bfloat16)

    def gather(out, inp):
        # orig_rows=3 -> padded 6 rows per rank, so out_dd is (18, 4) and bsh=3.
        ws, bsh = 3, 3
        for r in range(ws):
            out[r * bsh : (r + 1) * bsh].fill_(float(r))
            out[ws * bsh + r * bsh : ws * bsh + (r + 1) * bsh].fill_(99.0)

    fake_fe.dist_all_gather = gather
    out = mod._dd_all_gather_rowsplit(x, 3, 0, 3)
    # Each rank block after die-major -> rank-major is [die0 rows, die1 mirror rows];
    # odd trimming keeps only the first orig_rows=3 rows of each rank block.
    assert out.shape == (9, 4)
    assert torch.all(out[0:3] == 0.0)
    assert torch.all(out[3:6] == 1.0)
    assert torch.all(out[6:9] == 2.0)
