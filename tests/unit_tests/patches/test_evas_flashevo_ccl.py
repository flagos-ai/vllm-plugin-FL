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
            synchronize=lambda: None,
        ),
        raising=False,
    )
    monkeypatch.setattr(mod, "_FLASHEVO_CCL_PATCHED", False)
    monkeypatch.setattr(mod, "_FLASH_EVO_DIST_INITIALIZED", False)
    monkeypatch.setattr(mod, "_FLASH_EVO_DIST_GROUP", None)
    monkeypatch.setattr(mod, "_FLASH_EVO_CLEANUP_REGISTERED", False)
    monkeypatch.setattr(mod, "_FLASH_EVO_DIST_FAILED", False)
    monkeypatch.setattr(mod, "_FLASH_EVO_PRECHECK_GROUP", None)
    monkeypatch.setattr(mod, "_FLASH_EVO_STREAM_OVERRIDDEN", set())
    monkeypatch.setattr(
        mod,
        "_gather_group_capability",
        lambda status, world_size: [status] * world_size,
    )


def _mark_row_split(t):
    t.split_dim = lambda: 0
    return t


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
            dist_init_process_group=lambda r, w, s: calls.append(("init_pg", r, w)),
            dist_destroy_process_group=lambda: calls.append(("destroy_pg",)),
        ),
        _calls=calls,
    )
    monkeypatch.setattr(mod, "_flash_evo_dist", lambda: fe)
    monkeypatch.setattr(mod, "_prepare_fe_stream", lambda f: None)
    monkeypatch.setattr(mod, "_after_collective", lambda: None)
    monkeypatch.setattr(mod, "_ensure_row_split", _mark_row_split)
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


def test_precheck_declined_by_one_rank_skips_init_and_falls_back(monkeypatch):
    init_calls = []
    fe = SimpleNamespace(
        dist_all_reduce=lambda *a: None,
        dist_all_gather=lambda *a: None,
        LIB=SimpleNamespace(
            set_stream=lambda s: None,
            dist_init_process_group=lambda r, w, s: init_calls.append(("pg", r, w)),
        ),
    )
    monkeypatch.setattr(mod, "_flash_evo_dist", lambda: fe)
    monkeypatch.setattr(
        mod,
        "_gather_group_capability",
        lambda status, ws: (
            [(True, "ok"), (False, "fabric missing")] + [(True, "ok")] * (ws - 2)
        ),
    )
    assert mod._ensure_flash_evo_dist(0, 4) is False
    assert init_calls == []
    assert mod._FLASH_EVO_DIST_INITIALIZED is False


def test_dist_init_failure_aborts_after_cleanup_and_latches(monkeypatch):
    calls = []

    def boom_pg(rank, ws, addr):
        calls.append(("init_pg", rank))
        raise RuntimeError("xccl fabric timeout")

    fe = SimpleNamespace(
        dist_all_reduce=lambda *a: None,
        dist_all_gather=lambda *a: None,
        LIB=SimpleNamespace(
            set_stream=lambda s: None,
            dist_init_process_group=boom_pg,
            dist_destroy_process_group=lambda: calls.append(("destroy_pg",)),
        ),
    )
    monkeypatch.setattr(mod, "_flash_evo_dist", lambda: fe)
    monkeypatch.setattr(
        mod.torch,
        "lpu",
        SimpleNamespace(current_device=lambda: 0, synchronize=lambda: None),
        raising=False,
    )
    with pytest.raises(RuntimeError, match="aborting group"):
        mod._ensure_flash_evo_dist(0, 4)
    assert mod._FLASH_EVO_DIST_INITIALIZED is False
    assert mod._FLASH_EVO_DIST_FAILED is True
    assert ("destroy_pg",) in calls
    init_count = sum(1 for c in calls if c[0] == "init_pg")
    # Latched failure refuses re-init and never falls back.
    with pytest.raises(RuntimeError, match="previously failed"):
        mod._ensure_flash_evo_dist(0, 4)
    assert sum(1 for c in calls if c[0] == "init_pg") == init_count


def test_peer_init_failure_aborts_local_success_before_any_collective(
    monkeypatch, fake_fe
):
    votes = iter(
        [
            [(True, "ok")] * 4,
            [(True, "ok"), (False, "peer xccl timeout"), (True, "ok"), (True, "ok")],
        ]
    )
    monkeypatch.setattr(mod, "_gather_group_capability", lambda status, ws: next(votes))
    with pytest.raises(RuntimeError, match="aborting group"):
        mod._ensure_flash_evo_dist(0, 4)
    kinds = [c[0] for c in fake_fe._calls]
    assert "init_pg" in kinds
    assert "destroy_pg" in kinds
    assert "all_reduce" not in kinds and "all_gather" not in kinds
    assert mod._FLASH_EVO_DIST_INITIALIZED is False
    assert mod._FLASH_EVO_DIST_FAILED is True
    with pytest.raises(RuntimeError, match="previously failed"):
        mod._ensure_flash_evo_dist(0, 4)


def test_commit_vote_transport_error_fails_closed_and_cleans_up(monkeypatch, fake_fe):
    calls = iter([[(True, "ok")] * 4, TimeoutError("gloo vote timeout")])

    def fake_gather(status, ws):
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(mod, "_gather_group_capability", fake_gather)
    with pytest.raises(RuntimeError, match="aborting group") as excinfo:
        mod._ensure_flash_evo_dist(0, 4)
    assert isinstance(excinfo.value.__cause__, TimeoutError)
    assert ("destroy_pg",) in fake_fe._calls
    assert mod._FLASH_EVO_DIST_INITIALIZED is False
    assert mod._FLASH_EVO_DIST_FAILED is True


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


def _two_rank_sum(t):
    # Simulate summing rank-0 and rank-1 payloads across the communicator group.
    return t + t * 10.0


@pytest.mark.parametrize("use_fe", [True, False])
@pytest.mark.parametrize("dim", [0, 1, 2, -1])
def test_reduce_scatter_dim_last_matches_reference(monkeypatch, use_fe, dim):
    # Rank-1 input is 10x rank-0; expected rank r slice after reduction is sum slice.
    x0 = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4, 6)
    x1 = x0 * 10.0
    ws = 2
    for rank in range(ws):
        comm = _fake_comm(rank=rank, world=ws, global_world=ws)
        comm.rank_in_group = rank
        if use_fe:
            monkeypatch.setattr(mod, "_flash_evo_for", lambda c, t: object())
            monkeypatch.setattr(
                mod, "_fe_all_reduce_sum", lambda fe, t: _two_rank_sum(t)
            )
        else:
            monkeypatch.setattr(mod, "_flash_evo_for", lambda c, t: None)
            monkeypatch.setattr(
                torch.distributed,
                "all_reduce",
                lambda out, group=None: out.mul_(11.0),
            )
        out = mod._lpu_reduce_scatter(comm, x0.clone(), dim=dim)
        d = dim % x0.dim()
        full = x0 + x1
        moved = full.movedim(d, 0)
        chunk = moved.shape[0] // ws
        expected = moved[rank * chunk : (rank + 1) * chunk].movedim(0, d)
        assert out.shape == expected.shape
        assert torch.equal(out, expected)


@pytest.mark.parametrize("use_fe", [True, False])
def test_reduce_scatterv_nonuniform_sizes_last_dim(monkeypatch, use_fe):
    x0 = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4, 6)
    sizes = [2, 4]
    for rank in range(2):
        comm = _fake_comm(rank=rank, world=2, global_world=2)
        comm.rank_in_group = rank
        if use_fe:
            monkeypatch.setattr(mod, "_flash_evo_for", lambda c, t: object())
            monkeypatch.setattr(
                mod, "_fe_all_reduce_sum", lambda fe, t: _two_rank_sum(t)
            )
        else:
            monkeypatch.setattr(mod, "_flash_evo_for", lambda c, t: None)
            monkeypatch.setattr(
                torch.distributed,
                "all_reduce",
                lambda out, group=None: out.mul_(11.0),
            )
        out = mod._lpu_reduce_scatterv(comm, x0.clone(), dim=-1, sizes=sizes)
        expected = (
            (x0 + x0 * 10.0)
            .movedim(2, 0)[sum(sizes[:rank]) : sum(sizes[: rank + 1])]
            .movedim(0, 2)
        )
        assert out.shape == expected.shape
        assert torch.equal(out, expected)


def test_fallback_refuses_row_split_layout(monkeypatch):
    monkeypatch.setattr(mod, "_flash_evo_for", lambda c, t: None)
    monkeypatch.setattr(mod, "_dd_is_row_split", lambda t: True)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda *a, **k: pytest.fail("zccl called")
    )
    with pytest.raises(RuntimeError, match="unverified layout"):
        mod._lpu_all_reduce(_fake_comm(), torch.ones(4, 8))


def test_non_activation_1d_int_tensor_still_uses_torch_distributed(monkeypatch):
    # Non-activation tensors are not routed to flashevo even when it is healthy;
    # fallback safety guard must not block their normal zccl path.
    monkeypatch.setattr(mod, "_flash_evo_for", lambda c, t: None)
    reduced = []

    def fake_all_reduce(out, group=None):
        reduced.append((tuple(out.shape), out.dtype))
        out.add_(1)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    inp = torch.tensor([3, 4], dtype=torch.int64)
    out = mod._lpu_all_reduce(_fake_comm(), inp)
    assert out.tolist() == [4, 5]
    assert inp.tolist() == [3, 4]
    assert reduced == [((2,), torch.int64)]


def test_precheck_rejects_non_default_world_size(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    with pytest.raises(RuntimeError, match="default-group size"):
        mod._precheck_control_group(4)


def test_empty_tensor_fallback_keeps_torch_distributed(monkeypatch):
    monkeypatch.setattr(mod, "_flash_evo_for", lambda c, t: None)
    called = []
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda out, group=None: called.append(out.shape),
    )
    out = mod._lpu_all_reduce(_fake_comm(), torch.empty(0, 4))
    assert out.shape == (0, 4)
    assert called == [torch.Size([0, 4])]


def _make_real_stream_fe(streams, inits):
    return SimpleNamespace(
        dist_all_reduce=lambda out, inp, op: out.copy_(inp * 4),
        dist_all_gather=lambda *a: None,
        LIB=SimpleNamespace(
            set_stream=lambda st: streams.append(st),
            dist_init_process_group=lambda r, w, s: inits.append(("pg", r, w)),
            dist_destroy_process_group=lambda: inits.append(("destroy",)),
        ),
    )


def test_init_and_eager_collective_never_touch_fusedop_init_or_gstream(monkeypatch):
    streams, inits, syncs = [], [], []
    fe = _make_real_stream_fe(streams, inits)
    fe.LIB.vllm_fusedop_init = lambda d: (_ for _ in ()).throw(
        AssertionError("vllm_fusedop_init must not be called for CCL")
    )
    monkeypatch.setattr(mod, "_flash_evo_dist", lambda: fe)
    monkeypatch.setattr(mod, "_ensure_row_split", _mark_row_split)
    monkeypatch.setattr(
        mod.torch,
        "lpu",
        SimpleNamespace(
            current_device=lambda: 0,
            is_current_stream_capturing=lambda: False,
            synchronize=lambda: syncs.append(1),
        ),
        raising=False,
    )
    assert mod._ensure_flash_evo_dist(0, 4) is True
    assert inits == [("pg", 0, 4)]
    assert streams == []
    out = mod._fe_all_reduce_sum(fe, torch.ones(4, 4))
    assert torch.allclose(out, torch.full((4, 4), 4.0))
    assert streams == [], "eager collective must leave default g_stream untouched"
    assert len(syncs) == 1, "eager collective must torch.lpu.synchronize() once"


def test_dtype_conversion_precedes_row_split_and_layout_guard_blocks_bad_layout(
    fake_fe, monkeypatch
):
    order = []
    real_dt = mod._to_flashevo_dtype
    real_rs = mod._ensure_row_split

    def traced_dt(t):
        order.append("dtype")
        return real_dt(t)

    def traced_rs(t):
        order.append("row_split")
        return real_rs(t)

    monkeypatch.setattr(mod, "_to_flashevo_dtype", traced_dt)
    monkeypatch.setattr(mod, "_ensure_row_split", traced_rs)
    mod._fe_all_reduce_sum(fake_fe, torch.ones(4, 4, dtype=torch.bfloat16))
    assert order == ["dtype", "row_split"]

    monkeypatch.setattr(mod, "_ensure_row_split", lambda t: t)
    fake_fe._calls.clear()
    with pytest.raises(RuntimeError, match="contiguous row-split"):
        mod._fe_all_reduce_sum(fake_fe, torch.ones(4, 4))
    assert fake_fe._calls == []


def test_lpugraph_capture_uses_capture_stream_and_restores_default_for_eager(
    monkeypatch,
):
    streams, inits, syncs = [], [], []
    fe = _make_real_stream_fe(streams, inits)
    state = {"cap": True}
    monkeypatch.setattr(mod, "_flash_evo_dist", lambda: fe)
    monkeypatch.setattr(mod, "_ensure_row_split", _mark_row_split)
    monkeypatch.setattr(
        mod.torch,
        "lpu",
        SimpleNamespace(
            is_current_stream_capturing=lambda: state["cap"],
            current_stream=lambda: SimpleNamespace(lpu_stream=4242),
            synchronize=lambda: syncs.append(1),
        ),
        raising=False,
    )
    mod._fe_all_reduce_sum(fe, torch.ones(4, 4))
    assert streams == [4242]
    assert syncs == [], "never synchronize device during graph capture"
    assert mod._FLASH_EVO_STREAM_OVERRIDDEN

    state["cap"] = False
    mod._fe_all_reduce_sum(fe, torch.ones(4, 4))
    assert streams == [4242, 0]
    assert syncs == [1]
    assert not mod._FLASH_EVO_STREAM_OVERRIDDEN
