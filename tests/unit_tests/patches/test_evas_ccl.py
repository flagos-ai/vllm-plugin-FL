# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU-mocked contract tests for the EVAS libxccl ctypes XCCL collective patch."""

from __future__ import annotations

import ctypes
import datetime
import queue
import sys
import time
import types
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
from pytest import MonkeyPatch

from vllm_fl.dispatch.backends.vendor.evas.patches import (
    _patch_utils,
    ccl as mod,
)


@pytest.fixture(autouse=True)
def _restore_module_state(monkeypatch):
    monkeypatch.setattr(
        mod.torch,
        "lpu",
        SimpleNamespace(
            current_device=lambda: 0,
            is_current_stream_capturing=lambda: False,
            current_stream=lambda: SimpleNamespace(lpu_stream=0),
            synchronize=lambda: None,
        ),
        raising=False,
    )
    monkeypatch.setattr(mod, "_XCCL_CCL_PATCHED", False)
    monkeypatch.setattr(mod, "_XCCL_DIST_INITIALIZED", False)
    monkeypatch.setattr(mod, "_XCCL_DIST_GROUP", None)
    monkeypatch.setattr(mod, "_XCCL_CLEANUP_REGISTERED", False)
    monkeypatch.setattr(mod, "_XCCL_DIST_FAILED", False)
    monkeypatch.setattr(mod, "_XCCL_PRECHECK_GROUP", None)
    monkeypatch.setattr(mod, "_XCCL_COMM", 0)
    monkeypatch.setattr(mod, "_XCCL_LAST_FLUSH_ALGO", None)
    monkeypatch.setattr(mod, "_XCCL_LIB_CACHE", (None, "not loaded"))
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dist, "new_group", lambda **kwargs: "fake-gloo-group")
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *a, **k: None)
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


class _FakeXcclLib:
    """Fake XcclLibrary recording calls; collective behavior is patched per test."""

    def __init__(self):
        self._calls = []
        self.lib = SimpleNamespace(
            path="/fake/libxccl.so.0",
            get_unique_id=self.get_unique_id,
            init_rank=self.init_rank,
            comm_destroy=self.comm_destroy,
            flush_cache=self.flush_cache,
            all_reduce_inplace=self.all_reduce_inplace,
            all_gather=self.all_gather,
        )

    def get_unique_id(self):
        self._calls.append(("get_uid",))
        return bytes((i * 7 + 3) % 256 for i in range(128))

    def init_rank(self, nranks, uid_bytes, rank):
        self._calls.append(("init_pg", rank, nranks, len(uid_bytes)))
        return 0, 4242

    def comm_destroy(self, comm):
        self._calls.append(("destroy_pg", comm))
        return 0

    def flush_cache(self, stream_ptr, prev_algo):
        self._calls.append(("flush", stream_ptr, prev_algo))
        return 0

    def all_reduce_inplace(self, comm, ptrs, cnt, dtype, stream_ptr):
        self._calls.append(("ar", tuple(ptrs), cnt, dtype, stream_ptr, comm))
        return 0

    def all_gather(self, comm, in_ptrs, out_ptrs, cnt, dtype, stream_ptr):
        self._calls.append(("ag", cnt, dtype, stream_ptr, comm))
        return 0


@pytest.fixture
def fake_fe(monkeypatch):
    """Fake XcclLibrary plus CPU stand-ins for layout/pointer helpers."""
    fake = _FakeXcclLib()
    monkeypatch.setattr(mod, "_xccl_lib", lambda: (fake.lib, "ok"))
    monkeypatch.setattr(
        mod,
        "_dd_die_ptrs",
        lambda t: ((id(t), id(t) + 1), (t, t)),
    )
    monkeypatch.setattr(mod, "_ensure_row_split", _mark_row_split)
    monkeypatch.setattr(mod, "_XCCL_DIST_INITIALIZED", True)
    monkeypatch.setattr(mod, "_XCCL_COMM", 4242)
    return fake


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
        assert mod.patch_ccl() is True
        assert FakeCommunicatorFL.all_reduce is not orig_ar
        wrapped = FakeCommunicatorFL.all_reduce
        assert mod.patch_ccl() is False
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


def test_noncontiguous_rowsplit_is_made_contiguous(monkeypatch):
    def fake_clone_split(t, split_dim):
        return _mark_row_split(t.clone())

    monkeypatch.setattr(
        torch.ops.lpu, "clone_with_split_dim", fake_clone_split, raising=False
    )
    monkeypatch.setattr(mod, "_run_all_reduce_inplace", lambda t: None)
    src = torch.arange(4 * 16, dtype=torch.float32).reshape(4, 16)[:, ::2]
    expected = src.contiguous()
    assert not src.is_contiguous()
    _mark_row_split(src)
    out = mod._xccl_all_reduce_sum(src)
    assert torch.equal(out, expected)


def test_row_split_int64_declines_xccl_and_refuses_zccl(monkeypatch):
    monkeypatch.setattr(
        mod, "_ensure_xccl_dist", lambda *a: pytest.fail("int64 must not enter XCCL")
    )
    t = _mark_row_split(torch.ones(4, 8, dtype=torch.int64))
    comm = _fake_comm()
    assert mod._use_xccl(comm, t) is False
    with pytest.raises(RuntimeError, match="refusing torch.distributed"):
        mod._lpu_all_reduce(comm, t)


def test_tp1_world_size_one_never_enters_xccl(monkeypatch):
    monkeypatch.setattr(
        mod, "_ensure_xccl_dist", lambda *a, **k: pytest.fail("TP1 must not init XCCL")
    )
    monkeypatch.setattr(
        mod, "_xccl_lib", lambda: pytest.fail("TP1 must not load libxccl")
    )
    t = torch.ones(4, 8)
    wrapped = mod._wrap(lambda self, x: ("orig", x), mod._lpu_all_reduce)
    assert wrapped(_fake_comm(world=1, global_world=1), t) == ("orig", t)
    assert mod._use_xccl(_fake_comm(world=1, global_world=1), t) is False
    assert mod._local_xccl_precheck(0, 1)[0] is False


def test_missing_libxccl_falls_back_without_error(monkeypatch):
    monkeypatch.setattr(mod, "_xccl_lib", lambda: (None, "libxccl missing"))
    reduced = []

    def fake_all_reduce(out, group=None):
        reduced.append(group)
        out.add_(1.0)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    comm = _fake_comm()
    x = torch.ones(2, 4)
    out = mod._lpu_all_reduce(comm, x)
    assert torch.equal(out, torch.full((2, 4), 2.0))
    assert torch.equal(x, torch.ones(2, 4))
    assert reduced == ["fake-group"]


def test_missing_libxccl_still_runs_group_precheck(monkeypatch):
    monkeypatch.setattr(mod, "_xccl_lib", lambda: (None, "libxccl missing"))
    seen = []

    def fake_gather(status, world_size):
        seen.append((status, world_size))
        return [status] * world_size

    monkeypatch.setattr(mod, "_gather_group_capability", fake_gather)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda out, group=None: out.add_(1.0)
    )
    out = mod._lpu_all_reduce(_fake_comm(), torch.ones(2, 4))
    assert torch.equal(out, torch.full((2, 4), 2.0))
    assert len(seen) == 1
    assert seen[0][0][0] is False
    assert "libxccl" in seen[0][0][1]


def test_use_xccl_skips_non_activation_and_rejects_subgroup(fake_fe):
    assert mod._use_xccl(_fake_comm(), torch.tensor([1, 2, 3])) is False
    assert mod._use_xccl(_fake_comm(), torch.ones(8)) is False
    with pytest.raises(RuntimeError, match="subgroup"):
        mod._use_xccl(_fake_comm(world=2, global_world=4), torch.ones(4, 8))
    assert fake_fe._calls == []


def _missing_lib_mp_worker(
    rank, world_size, missing_rank, init_method, row_split, result_queue
):
    import torch.distributed as dist

    from vllm_fl.dispatch.backends.vendor.evas.patches import ccl as worker_mod

    init_calls = []
    patcher = MonkeyPatch()
    try:
        dist.init_process_group(
            backend="gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=5),
        )
        patcher.setattr(
            worker_mod.torch,
            "lpu",
            SimpleNamespace(
                current_device=lambda: 0,
                is_current_stream_capturing=lambda: False,
                synchronize=lambda: None,
            ),
            raising=False,
        )
        fake = _FakeXcclLib()

        def fake_init(r, w, u):
            init_calls.append(r)
            return (0, 99)

        fake.lib.init_rank = fake_init
        patcher.setattr(
            worker_mod,
            "_xccl_lib",
            (lambda: (None, "libxccl not loadable"))
            if rank == missing_rank
            else (lambda: (fake.lib, "ok")),
        )
        comm = SimpleNamespace(
            rank=rank,
            rank_in_group=rank,
            world_size=world_size,
            global_rank=rank,
            global_world_size=world_size,
            device_group=None,
        )
        x = torch.ones((4, 8), dtype=torch.float32) * float(rank + 1)
        if row_split:
            x.split_dim = lambda: 0
        try:
            out = worker_mod._lpu_all_reduce(comm, x)
            result_queue.put(
                {
                    "rank": rank,
                    "status": "ok",
                    "mean": float(out.mean().item()),
                    "init_calls": len(init_calls),
                }
            )
        except Exception as exc:  # noqa: BLE001 - report rank outcome to parent
            result_queue.put(
                {
                    "rank": rank,
                    "status": type(exc).__name__,
                    "error": str(exc),
                    "init_calls": len(init_calls),
                }
            )
    except Exception as exc:  # noqa: BLE001 - report setup failure to parent
        result_queue.put(
            {
                "rank": rank,
                "status": "setup_error",
                "error": str(exc),
                "init_calls": len(init_calls),
            }
        )
    finally:
        patcher.undo()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("row_split", [False, True])
def test_single_rank_missing_libxccl_multiprocess_collective(tmp_path, row_split):
    world_size = 2
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    init_method = f"file://{tmp_path / 'dist_init'}"
    procs = [
        ctx.Process(
            target=_missing_lib_mp_worker,
            args=(rank, world_size, 0, init_method, row_split, result_queue),
        )
        for rank in range(world_size)
    ]
    results = []
    try:
        for p in procs:
            p.start()
        deadline = time.monotonic() + 20.0
        for _ in range(world_size):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                pytest.fail(f"ranks timed out before reporting: {results}")
            try:
                results.append(result_queue.get(timeout=remaining))
            except queue.Empty:
                pytest.fail(f"ranks timed out before reporting: {results}")
    finally:
        for p in procs:
            p.join(timeout=5.0)
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5.0)
        result_queue.close()
        result_queue.join_thread()

    assert len(results) == world_size
    for r in results:
        assert r["init_calls"] == 0, (
            f"XCCL init attempted during precheck decline: {results}"
        )
    if not row_split:
        for r in results:
            assert r["status"] == "ok", results
            assert r["mean"] == pytest.approx(3.0)
    else:
        for r in results:
            assert r["status"] == "RuntimeError", results
            assert "refusing torch.distributed" in r["error"]


def test_precheck_declined_by_one_rank_skips_init_and_falls_back(monkeypatch):
    fake = _FakeXcclLib()
    monkeypatch.setattr(mod, "_xccl_lib", lambda: (fake.lib, "ok"))
    monkeypatch.setattr(
        mod,
        "_gather_group_capability",
        lambda status, ws: (
            [(True, "ok"), (False, "fabric missing")] + [(True, "ok")] * (ws - 2)
        ),
    )
    assert mod._ensure_xccl_dist(0, 4) is False
    assert fake._calls == []
    assert mod._XCCL_DIST_INITIALIZED is False


def test_dist_init_failure_aborts_after_cleanup_and_latches(monkeypatch):
    monkeypatch.setattr(
        mod.torch,
        "lpu",
        SimpleNamespace(current_device=lambda: 0, synchronize=lambda: None),
        raising=False,
    )
    fake = _FakeXcclLib()

    def bad_init_rank(nranks, uid_bytes, rank):
        fake._calls.append(("init_pg", rank))
        return 5, 0  # non-zero xccl rc

    fake.lib.init_rank = bad_init_rank
    monkeypatch.setattr(mod, "_xccl_lib", lambda: (fake.lib, "ok"))
    with pytest.raises(RuntimeError, match="aborting group"):
        mod._ensure_xccl_dist(0, 4)
    assert mod._XCCL_DIST_INITIALIZED is False
    assert mod._XCCL_DIST_FAILED is True
    init_count = sum(1 for c in fake._calls if c[0] == "init_pg")
    with pytest.raises(RuntimeError, match="previously failed"):
        mod._ensure_xccl_dist(0, 4)
    assert sum(1 for c in fake._calls if c[0] == "init_pg") == init_count


def test_peer_init_failure_aborts_local_success_before_any_collective(
    monkeypatch, fake_fe
):
    monkeypatch.setattr(mod, "_XCCL_DIST_INITIALIZED", False)
    monkeypatch.setattr(mod, "_XCCL_COMM", 0)
    votes = iter(
        [
            [(True, "ok")] * 4,
            [(True, "ok"), (False, "peer xccl timeout"), (True, "ok"), (True, "ok")],
        ]
    )
    monkeypatch.setattr(mod, "_gather_group_capability", lambda status, ws: next(votes))
    with pytest.raises(RuntimeError, match="aborting group"):
        mod._ensure_xccl_dist(0, 4)
    kinds = [c[0] for c in fake_fe._calls]
    assert "init_pg" in kinds
    assert "destroy_pg" in kinds
    assert "ar" not in kinds and "ag" not in kinds
    assert mod._XCCL_DIST_INITIALIZED is False
    assert mod._XCCL_DIST_FAILED is True
    with pytest.raises(RuntimeError, match="previously failed"):
        mod._ensure_xccl_dist(0, 4)


def test_commit_vote_transport_error_fails_closed_and_cleans_up(monkeypatch, fake_fe):
    monkeypatch.setattr(mod, "_XCCL_DIST_INITIALIZED", False)
    monkeypatch.setattr(mod, "_XCCL_COMM", 0)
    calls = iter([[(True, "ok")] * 4, TimeoutError("gloo vote timeout")])

    def fake_gather(status, ws):
        item = next(calls)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(mod, "_gather_group_capability", fake_gather)
    with pytest.raises(RuntimeError, match="aborting group") as excinfo:
        mod._ensure_xccl_dist(0, 4)
    assert isinstance(excinfo.value.__cause__, TimeoutError)
    assert ("destroy_pg", 4242) in fake_fe._calls or any(
        c[0] == "destroy_pg" for c in fake_fe._calls
    )
    assert mod._XCCL_DIST_INITIALIZED is False
    assert mod._XCCL_DIST_FAILED is True


def test_dist_mismatched_group_rejected(monkeypatch):
    monkeypatch.setattr(mod, "_XCCL_DIST_INITIALIZED", True)
    monkeypatch.setattr(mod, "_XCCL_DIST_GROUP", (0, 4))
    with pytest.raises(RuntimeError, match="already initialized"):
        mod._ensure_xccl_dist(1, 8)


def test_all_reduce_odd_rows_padded_trimmed_and_dtype_preserved(fake_fe, monkeypatch):
    seen = []

    def fake_ar(t):
        seen.append((tuple(t.shape), t.dtype))
        t.mul_(4.0)

    monkeypatch.setattr(mod, "_run_all_reduce_inplace", fake_ar)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.bfloat16)
    orig = x.clone()
    out = mod._xccl_all_reduce_sum(x)
    assert seen == [((4, 2), torch.float32)]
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

    def gather(out_dd, t):
        ws, bsh = 3, 3
        for r in range(ws):
            out_dd[r * bsh : (r + 1) * bsh].fill_(float(r))
            out_dd[ws * bsh + r * bsh : ws * bsh + (r + 1) * bsh].fill_(99.0)

    monkeypatch.setattr(mod, "_run_all_gather", gather)
    x = torch.zeros((3, 4), dtype=torch.bfloat16)
    out = mod._dd_all_gather_rowsplit(x, 3, 0, 3)
    assert out.shape == (9, 4)
    assert torch.all(out[0:3] == 0.0)
    assert torch.all(out[3:6] == 1.0)
    assert torch.all(out[6:9] == 2.0)


def _two_rank_sum(t):
    return t + t * 10.0


@pytest.mark.parametrize("use_xccl", [True, False])
@pytest.mark.parametrize("dim", [0, 1, 2, -1])
def test_reduce_scatter_dim_last_matches_reference(monkeypatch, use_xccl, dim):
    x0 = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4, 6)
    ws = 2
    for rank in range(ws):
        comm = _fake_comm(rank=rank, world=ws, global_world=ws)
        comm.rank_in_group = rank
        if use_xccl:
            monkeypatch.setattr(mod, "_use_xccl", lambda c, t: True)
            monkeypatch.setattr(mod, "_xccl_all_reduce_sum", _two_rank_sum)
        else:
            monkeypatch.setattr(mod, "_use_xccl", lambda c, t: False)
            monkeypatch.setattr(
                torch.distributed,
                "all_reduce",
                lambda out, group=None: out.mul_(11.0),
            )
        out = mod._lpu_reduce_scatter(comm, x0.clone(), dim=dim)
        d = dim % x0.dim()
        full = x0 + x0 * 10.0
        moved = full.movedim(d, 0)
        chunk = moved.shape[0] // ws
        expected = moved[rank * chunk : (rank + 1) * chunk].movedim(0, d)
        assert out.shape == expected.shape
        assert torch.equal(out, expected)


@pytest.mark.parametrize("use_xccl", [True, False])
@pytest.mark.parametrize("dim,sizes", [(2, [2, 4]), (-1, [2, 4]), (1, [1, 3])])
def test_reduce_scatterv_nonuniform_sizes_dim(monkeypatch, use_xccl, dim, sizes):
    x0 = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4, 6)
    for rank in range(2):
        comm = _fake_comm(rank=rank, world=2, global_world=2)
        comm.rank_in_group = rank
        if use_xccl:
            monkeypatch.setattr(mod, "_use_xccl", lambda c, t: True)
            monkeypatch.setattr(mod, "_xccl_all_reduce_sum", _two_rank_sum)
        else:
            monkeypatch.setattr(mod, "_use_xccl", lambda c, t: False)
            monkeypatch.setattr(
                torch.distributed,
                "all_reduce",
                lambda out, group=None: out.mul_(11.0),
            )
        out = mod._lpu_reduce_scatterv(comm, x0.clone(), dim=dim, sizes=sizes)
        d = dim % x0.dim()
        full = (x0 + x0 * 10.0).movedim(d, 0)
        offset = sum(sizes[:rank])
        expected = full[offset : offset + sizes[rank]].movedim(0, d).contiguous()
        assert out.shape == expected.shape
        assert torch.equal(out, expected)


def test_fallback_refuses_row_split_layout(monkeypatch):
    monkeypatch.setattr(mod, "_use_xccl", lambda c, t: False)
    monkeypatch.setattr(mod, "_dd_is_row_split", lambda t: True)
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda *a, **k: pytest.fail("zccl called")
    )
    with pytest.raises(RuntimeError, match="unverified layout"):
        mod._lpu_all_reduce(_fake_comm(), torch.ones(4, 8))


def test_non_activation_1d_int_tensor_still_uses_torch_distributed(monkeypatch):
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

    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    with pytest.raises(RuntimeError, match="default-group size"):
        mod._precheck_control_group(4)


def test_empty_tensor_fallback_keeps_torch_distributed(monkeypatch):
    called = []
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda out, group=None: called.append(out.shape),
    )
    out = mod._lpu_all_reduce(_fake_comm(), torch.empty(0, 4))
    assert out.shape == (0, 4)
    assert called == [torch.Size([0, 4])]


def test_init_and_eager_collective_uses_current_stream_and_syncs(monkeypatch):
    calls = []
    lib = SimpleNamespace(
        path="/fake/libxccl.so.0",
        get_version=lambda: "commit=fake\n",
        get_unique_id=lambda: bytes(range(128)),
        init_rank=lambda nranks, u, r: (
            calls.append(("init", nranks, r, len(u))) or (0, 777)
        ),
        comm_destroy=lambda c: calls.append(("destroy", c)),
        all_reduce_inplace=lambda comm, ptrs, cnt, dt, sp: (
            calls.append(("ar", comm, ptrs, cnt, dt, sp)) or 0
        ),
        flush_cache=lambda sp, a: calls.append(("flush", sp, a)),
    )
    monkeypatch.setattr(mod, "_xccl_lib", lambda: (lib, "ok"))
    monkeypatch.setattr(mod, "_ensure_row_split", _mark_row_split)
    monkeypatch.setattr(mod, "_dd_die_ptrs", lambda t: ((10, 20), (t, t)))
    syncs = []
    monkeypatch.setattr(
        mod.torch,
        "lpu",
        SimpleNamespace(
            current_device=lambda: 0,
            is_current_stream_capturing=lambda: False,
            current_stream=lambda: SimpleNamespace(lpu_stream=555),
            synchronize=lambda: syncs.append(1),
        ),
        raising=False,
    )
    assert mod._ensure_xccl_dist(0, 4) is True
    assert ("init", 4, 0, 128) in calls
    assert mod._XCCL_COMM == 777
    out = mod._xccl_all_reduce_sum(torch.ones(4, 4))
    assert torch.allclose(out, torch.ones(4, 4))
    ar_calls = [c for c in calls if c[0] == "ar"]
    assert len(ar_calls) == 1
    assert ar_calls[0][5] == 555, "AR must launch on torch current stream pointer"
    assert len(syncs) == 1, "eager collective must torch.lpu.synchronize() once"


def test_dtype_conversion_precedes_row_split_and_layout_guard_blocks_bad_layout(
    monkeypatch,
):
    order = []
    real_dt = mod._to_xccl_dtype
    real_rs = _mark_row_split

    def traced_dt(t):
        order.append("dtype")
        return real_dt(t)

    def traced_rs(t):
        order.append("row_split")
        return real_rs(t)

    monkeypatch.setattr(mod, "_to_xccl_dtype", traced_dt)
    monkeypatch.setattr(mod, "_ensure_row_split", traced_rs)
    ar_calls = []
    monkeypatch.setattr(
        mod, "_run_all_reduce_inplace", lambda t: ar_calls.append(t.shape)
    )
    mod._xccl_all_reduce_sum(torch.ones(4, 4, dtype=torch.bfloat16))
    assert order == ["dtype", "row_split"]

    monkeypatch.setattr(mod, "_ensure_row_split", lambda t: t)
    ar_calls.clear()
    with pytest.raises(RuntimeError, match="contiguous row-split"):
        mod._xccl_all_reduce_sum(torch.ones(4, 4))
    assert ar_calls == []


def test_lpugraph_capture_passes_capture_stream_without_host_sync(monkeypatch):
    calls = []
    lib = SimpleNamespace(
        all_reduce_inplace=lambda comm, ptrs, cnt, dt, sp: (
            calls.append(("ar", sp)) or 0
        ),
        flush_cache=lambda sp, a: calls.append(("flush", sp, a)),
    )
    monkeypatch.setattr(mod, "_xccl_lib", lambda: (lib, "ok"))
    monkeypatch.setattr(mod, "_ensure_row_split", _mark_row_split)
    monkeypatch.setattr(mod, "_dd_die_ptrs", lambda t: ((10, 20), (t, t)))
    monkeypatch.setattr(mod, "_XCCL_DIST_INITIALIZED", True)
    monkeypatch.setattr(mod, "_XCCL_COMM", 777)
    state = {"cap": True}
    syncs = []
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
    mod._xccl_all_reduce_sum(torch.ones(4, 4))
    assert ("ar", 4242) in calls
    assert syncs == [], "never synchronize host device during graph capture"

    state["cap"] = False
    monkeypatch.setattr(
        mod.torch.lpu, "current_stream", lambda: SimpleNamespace(lpu_stream=0)
    )
    mod._xccl_all_reduce_sum(torch.ones(4, 4))
    assert calls[-1] == ("ar", 0)
    assert syncs == [1]


def test_algo_switch_flushes_previous_algo_and_same_algo_does_not(monkeypatch):
    events = []
    lib = SimpleNamespace(
        all_reduce_inplace=lambda *a: events.append("ar") or 0,
        all_gather=lambda *a: events.append("ag") or 0,
        flush_cache=lambda sp, prev: events.append(("flush", prev)) or 0,
    )
    monkeypatch.setattr(mod, "_xccl_lib", lambda: (lib, "ok"))
    monkeypatch.setattr(mod, "_dd_die_ptrs", lambda t: ((1, 2), (t, t)))
    monkeypatch.setattr(mod, "_XCCL_DIST_INITIALIZED", True)
    monkeypatch.setattr(mod, "_XCCL_COMM", 99)
    monkeypatch.setattr(mod, "_XCCL_LAST_FLUSH_ALGO", None)

    mod._run_all_reduce_inplace(torch.ones(4, 4))
    mod._run_all_reduce_inplace(torch.ones(4, 4))
    assert events == ["ar", "ar"], f"no flush needed for consecutive AR: {events}"

    out = torch.zeros((8, 4))
    out = _mark_row_split(out)
    mod._run_all_gather(out, _mark_row_split(torch.ones(2, 4)))
    assert events[2:4] == [("flush", mod.FLUSH_ALGO_ALL_REDUCE), "ag"]

    mod._run_all_reduce_inplace(torch.ones(4, 4))
    assert events[4:6] == [("flush", mod.FLUSH_ALGO_ALL_GATHER), "ar"]


# ---- Pure ctypes binding layer tests (patches/ccl.py) ----


class _FakeCDLLHandle:
    """Mimics CDLL exposing callable symbols by mangled name."""

    def __init__(self):
        self.symbols = {}
        self.calls = []

        def rec(name):
            def fn(*args):
                self.calls.append((name, args))
                return 0

            return fn

        for name in (
            mod._M_UID,
            mod._M_INIT,
            mod._M_AR,
            mod._M_AG,
            mod._M_DES,
            mod._M_FLUSH,
        ):
            fn = rec(name)
            self.symbols[name] = fn

    def __getattr__(self, item):
        if item in self.symbols:
            return self.symbols[item]
        raise AttributeError(item)


def test_xccl_library_binding_abi_and_unique_id_null_bytes():
    h = _FakeCDLLHandle()
    # Put an embedded NUL in uniqueId payload so c_char truncation would break
    payload = bytes([0, 65, 0, 66]) + bytes(range(124))

    def fake_uid(ptr):
        h.calls.append(("uid", ptr))
        uid_obj = ctypes.cast(ptr, ctypes.POINTER(mod.XcclUniqueId)).contents
        uid_obj.internal[:] = payload
        return 0

    def fake_init(comm_pp, nranks, uid_val, rank, is_deep_ep, local_ranks, model_cfg):
        h.calls.append(
            ("init", nranks, uid_val, rank, is_deep_ep, local_ranks, model_cfg)
        )
        ctypes.cast(
            comm_pp, ctypes.POINTER(ctypes.c_void_p)
        ).contents.value = 0xDEADBEEF
        return 0

    captured_ar = {}

    def fake_ar(sb_ptr, rb_ptr, count, dtype, op, comm, stream):
        sb = ctypes.cast(sb_ptr, ctypes.POINTER(mod.XcclDataBuffer)).contents
        captured_ar.update(
            {
                "sb_ptr0": sb.dataBuff[0],
                "sb_ptr1": sb.dataBuff[1],
                "cnt0": sb.dataCount[0],
                "cnt1": sb.dataCount[1],
                "count": count,
                "dtype": dtype,
                "op": op,
                "stream": stream,
            }
        )
        return 0

    h.symbols[mod._M_UID] = fake_uid
    h.symbols[mod._M_INIT] = fake_init
    h.symbols[mod._M_AR] = fake_ar

    lib = mod.XcclLibrary(h, "/fake/libxccl.so.0")
    got_uid = lib.get_unique_id()
    assert len(got_uid) == 128 and got_uid == payload

    rc, comm = lib.init_rank(4, payload, 2)
    assert rc == 0 and comm == 0xDEADBEEF
    init_args = [c for c in h.calls if c[0] == "init"][0][1:]
    assert init_args[0] == 4 and init_args[2] == 2
    assert isinstance(init_args[1], mod.XcclUniqueId)
    assert bytes(init_args[1].internal) == payload
    assert tuple(init_args[3:]) == (False, 0, None)

    rc_ar = lib.all_reduce_inplace(comm, (0x1000, 0x2000), 64, 0, 1234)
    assert rc_ar == 0
    assert captured_ar["sb_ptr0"] == 0x1000 and captured_ar["sb_ptr1"] == 0x2000
    assert (captured_ar["cnt0"], captured_ar["cnt1"]) == (64, 64)
    assert captured_ar["count"] == 128 and captured_ar["dtype"] == 0
    assert captured_ar["stream"].value == 1234
    assert lib.comm_destroy(0) == 0

    h.symbols["_Z14xcclGetVersionv"] = lambda: b"commit=8a21e854\n"
    lib2 = mod.XcclLibrary(h, "/fake/libxccl.so")
    assert "commit=8a21e854" in lib2.get_version()


def test_find_libxccl_prefers_already_mapped_path(monkeypatch):
    import io

    real_open = open
    maps_txt = (
        "7f000000-7f001000 r-xp 00000000 08:01 1 /opt/real/libxccl.so.0\n"
        "7f001000-7f002000 r--p 00000000 08:01 1 /opt/other/libtvm_ffi.so\n"
    )
    monkeypatch.setattr(mod.os.path, "exists", lambda p: p == "/proc/self/maps")
    monkeypatch.setattr(
        "builtins.open",
        lambda p, *a, **k: (
            io.StringIO(maps_txt) if p == "/proc/self/maps" else real_open(p, *a, **k)
        ),
    )
    assert mod.find_libxccl() == "/opt/real/libxccl.so.0"


def test_find_libxccl_rejects_multiple_mapped_images(monkeypatch):
    import io

    real_open = open
    maps_txt = (
        "7f000000-7f001000 r-xp 00000000 08:01 1 /opt/a/libxccl.so.0\n"
        "7f001000-7f002000 r--p 00000000 08:01 1 /opt/b/libxccl.so\n"
        "7f002000-7f003000 r--p 00000000 08:01 1 /opt/a/libxccl.so.0\n"
    )
    monkeypatch.setattr(mod.os.path, "exists", lambda p: p == "/proc/self/maps")
    monkeypatch.setattr(
        "builtins.open",
        lambda p, *a, **k: (
            io.StringIO(maps_txt) if p == "/proc/self/maps" else real_open(p, *a, **k)
        ),
    )
    with pytest.raises(RuntimeError, match="multiple libxccl images"):
        mod.find_libxccl()
