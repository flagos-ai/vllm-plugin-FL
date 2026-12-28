# Copyright (c) 2026 BAAI. All rights reserved.
"""Route LPU tensor-parallel collectives through flashevo XCCL.

EVAS runs without FlagCX (``FLAGCX_PATH`` unset), so ``PyFlagcxCommunicator``
is disabled and ``CommunicatorFL`` falls back to ``torch.distributed`` with the
``zccl`` backend.  On LPU that path mishandles row-split double-die tensors
(all-gather returns NaN; single-row all-reduce is wrong and can wedge).
flashevo's XCCL ops consume row-split double-die tensors directly, so route LPU
TP collectives through them when FlagCX is disabled.  Non-LPU devices and
working FlagCX communicators keep the upstream implementation.

Group capability is agreed unanimously over a gloo control group before any
XCCL init.  Once XCCL init is attempted, any failure cleans up and aborts the
job; fallback to torch.distributed is restricted to layouts zccl handles safely.
"""

from __future__ import annotations

import atexit
import contextlib
import functools

import torch

from vllm.logger import init_logger

from ._patch_utils import bind_attribute, is_patched, mark_patched

logger = init_logger(__name__)

_PATCH_FLAG = "_fl_lpu_flashevo_ccl_patched"
_FLASHEVO_CCL_PATCHED = False
_FLASH_EVO_DIST_INITIALIZED = False
_FLASH_EVO_DIST_GROUP: tuple[int, int] | None = None
_FLASH_EVO_CLEANUP_REGISTERED = False
_FLASH_EVO_DIST_FAILED = False
_FLASH_EVO_PRECHECK_GROUP = None
_FLASH_EVO_STREAM_OVERRIDDEN: set = set()


def _flash_evo_dist():
    try:
        import flash_evo

        return flash_evo
    except ImportError:
        return None


def _prepare_fe_stream(fe) -> None:
    """Keep default g_stream in eager; bind capture stream only inside LPUGraph capture.

    flashevo's C++ collectives launch on global g_stream (default nullptr), not
    the current torch stream. Official CCL smoke keeps default g_stream and calls
    torch.lpu.synchronize() after every collective.
    """
    if torch.lpu.is_current_stream_capturing():
        fe.LIB.set_stream(torch.lpu.current_stream().lpu_stream)
        _FLASH_EVO_STREAM_OVERRIDDEN.add(1)
    elif _FLASH_EVO_STREAM_OVERRIDDEN:
        fe.LIB.set_stream(0)
        _FLASH_EVO_STREAM_OVERRIDDEN.clear()


def _after_collective() -> None:
    if not torch.lpu.is_current_stream_capturing():
        torch.lpu.synchronize()


def _precheck_control_group(world_size: int):
    """Return a cached gloo CPU group for pre-init capability exchange."""
    global _FLASH_EVO_PRECHECK_GROUP
    if _FLASH_EVO_PRECHECK_GROUP is None:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            return None
        if dist.get_world_size() != world_size:
            raise RuntimeError(
                f"flashevo XCCL precheck requires default-group size {world_size}, "
                f"but torch.distributed world_size is {dist.get_world_size()}"
            )
        _FLASH_EVO_PRECHECK_GROUP = dist.new_group(
            ranks=list(range(world_size)), backend="gloo"
        )
    return _FLASH_EVO_PRECHECK_GROUP


def _gather_group_capability(local_status: tuple[bool, str], world_size: int) -> list:
    """Exchange pre-init readiness over gloo so all ranks take one decision."""
    statuses: list[tuple[bool, str]] = [None] * world_size  # type: ignore[list-item]
    group = _precheck_control_group(world_size)
    if group is None:
        raise RuntimeError(
            "torch.distributed is not initialized; cannot agree flashevo XCCL "
            "capability across ranks"
        )
    torch.distributed.all_gather_object(statuses, local_status, group=group)
    return statuses


def _local_xccl_precheck(fe, rank: int, world_size: int) -> tuple[bool, str]:
    if fe is None:
        return False, "flash_evo is not importable"
    for attr in ("dist_all_reduce", "dist_all_gather"):
        if not callable(getattr(fe, attr, None)):
            return False, f"flash_evo.{attr} is unavailable"
    lib = getattr(fe, "LIB", None)
    for attr in ("set_stream", "dist_init_process_group"):
        if not callable(getattr(lib, attr, None)):
            return False, f"flash_evo.LIB.{attr} is unavailable"
    if world_size < 1 or rank < 0 or rank >= world_size:
        return False, f"invalid rank/world_size ({rank}, {world_size})"
    try:
        torch.lpu.current_device()
    except Exception as exc:  # noqa: BLE001 -- precheck must report, not throw
        return False, f"torch.lpu.current_device failed: {exc}"
    return True, "ok"


def _fallback_layout_safe(tensor: torch.Tensor) -> bool:
    """Reject row-split double-die tensors on zccl.

    Non-activation tensors (1D integers, empty tensors, non-floating dtypes)
    never route to flashevo and keep using torch.distributed as before.
    """
    return not _dd_is_row_split(tensor)


def _require_fallback_safe(tensor: torch.Tensor, op_name: str) -> None:
    if not _fallback_layout_safe(tensor):
        raise RuntimeError(
            f"flashevo XCCL unavailable for {op_name}; refusing torch.distributed "
            "fallback on an unverified layout "
            f"(shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
            f"split_dim={getattr(tensor, 'split_dim', lambda: -1)()})"
        )


def _ensure_flash_evo_dist(rank: int, world_size: int) -> bool:
    """Initialize flashevo XCCL once after pre-vote and post-init group vote.

    Returns False only on a unanimous pre-init capability decline.  Any local or
    peer failure after XCCL init starts cleans up and raises on every rank.
    """
    global _FLASH_EVO_DIST_FAILED
    if _FLASH_EVO_DIST_FAILED:
        raise RuntimeError(
            "flashevo XCCL dist init previously failed on this rank; "
            "refusing to reinitialize or silently fall back"
        )
    if _FLASH_EVO_DIST_INITIALIZED:
        if (rank, world_size) != _FLASH_EVO_DIST_GROUP:
            raise RuntimeError(
                "flash_evo xccl is already initialized for "
                f"{_FLASH_EVO_DIST_GROUP}; cannot also serve "
                f"(rank={rank}, world_size={world_size})"
            )
        return True

    fe = _flash_evo_dist()
    statuses = _gather_group_capability(
        _local_xccl_precheck(fe, rank, world_size), world_size
    )
    if len(statuses) != world_size or not all(ok for ok, _ in statuses):
        logger.warning(
            "flashevo XCCL precheck declined on group (rank=%d, statuses=%s)",
            rank,
            statuses,
        )
        return False

    init_error = None
    try:
        fe.LIB.dist_init_process_group(rank, world_size, "")
    except Exception as exc:  # noqa: BLE001 -- report to group vote before raising
        init_error = exc

    try:
        results = _gather_group_capability(
            (init_error is None, str(init_error) if init_error else ""), world_size
        )
        group_ok = len(results) == world_size and all(ok for ok, _ in results)
    except Exception as vote_exc:  # noqa: BLE001 -- fail closed if vote cannot agree
        init_error = init_error or vote_exc
        group_ok = False

    if init_error is not None or not group_ok:
        globals()["_FLASH_EVO_DIST_FAILED"] = True
        with contextlib.suppress(Exception):
            fe.LIB.dist_destroy_process_group()
        with contextlib.suppress(Exception):
            torch.lpu.synchronize()
        logger.error(
            "flashevo XCCL dist init failed on group (rank=%d, world_size=%d): %s",
            rank,
            world_size,
            init_error,
        )
        raise RuntimeError(
            f"flashevo XCCL dist init failed on group at rank {rank}/{world_size}; "
            "cleaned up and aborting group"
        ) from init_error
    globals()["_FLASH_EVO_DIST_INITIALIZED"] = True
    globals()["_FLASH_EVO_DIST_GROUP"] = (rank, world_size)
    logger.info(
        "LPU: flashevo XCCL dist initialized (rank=%d, world_size=%d)",
        rank,
        world_size,
    )
    _register_cleanup()
    return True


def _destroy_flash_evo_dist() -> None:
    if not _FLASH_EVO_DIST_INITIALIZED:
        return
    globals()["_FLASH_EVO_DIST_INITIALIZED"] = False
    globals()["_FLASH_EVO_DIST_GROUP"] = None
    fe = _flash_evo_dist()
    if fe is None:
        return
    with contextlib.suppress(Exception):  # dead device has nothing left to drain
        torch.lpu.synchronize()
    try:
        fe.LIB.dist_destroy_process_group()
    except Exception as exc:  # noqa: BLE001 -- teardown must not mask exit
        logger.warning("flashevo XCCL dist destroy failed: %s", exc)


def _register_cleanup() -> None:
    if not _FLASH_EVO_CLEANUP_REGISTERED:
        globals()["_FLASH_EVO_CLEANUP_REGISTERED"] = True
        atexit.register(_destroy_flash_evo_dist)


# xccl dtype whitelist.  bf16 is widened to fp32 (same exponent range, unlike
# fp16 whose 65504 ceiling turns finite bf16 values into Inf).
_FLASH_EVO_DTYPES = (torch.float32, torch.float16, torch.int32, torch.int8)


def _to_flashevo_dtype(t: torch.Tensor) -> tuple[torch.Tensor, torch.dtype]:
    if t.dtype in _FLASH_EVO_DTYPES:
        return t, t.dtype
    return t.to(torch.float32), t.dtype


def _dd_is_row_split(t: torch.Tensor) -> bool:
    if t.dim() == 0 or t.numel() == 0:
        return False
    return getattr(t, "split_dim", lambda: -1)() == 0


def _is_activation(t: torch.Tensor) -> bool:
    """Floating 2-D+ activations (row-split or single-die)."""
    return (
        t.dim() >= 2
        and t.numel() > 0
        and t.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def _ensure_row_split(t: torch.Tensor) -> torch.Tensor:
    if _dd_is_row_split(t):
        return t
    return torch.ops.lpu.clone_with_split_dim(t, split_dim=0)


def _check_flashevo_layout(t: torch.Tensor, op_name: str) -> None:
    # C++ AllReduce/AllGather read die0/die1 LPUStorageImpl addresses with count=numel/2.
    if not _dd_is_row_split(t) or not t.is_contiguous() or t.numel() % 2 != 0:
        raise RuntimeError(
            f"flashevo {op_name} requires contiguous row-split tensor with even numel "
            f"(got split_dim={getattr(t, 'split_dim', lambda: -1)()}, "
            f"shape={tuple(t.shape)}, contiguous={t.is_contiguous()})"
        )


def _dd_cast_back(dd: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
    return dd.to(orig_dtype) if orig_dtype != dd.dtype else dd


def _flash_evo_for(comm, tensor: torch.Tensor):
    """Return flash_evo when this collective can use the global LPU group."""
    if not (_dd_is_row_split(tensor) or _is_activation(tensor)):
        return None
    if comm.world_size != comm.global_world_size:
        raise RuntimeError(
            "flashevo XCCL supports only the process-global communicator, "
            f"but this collective is for a subgroup (rank={comm.rank}, "
            f"world={comm.world_size}, ranks={comm.ranks})"
        )
    fe = _flash_evo_dist()
    if fe is None:
        return None
    if not _ensure_flash_evo_dist(comm.global_rank, comm.global_world_size):
        return None
    return fe


def _dd_gather_permute(out_dd: torch.Tensor, world_size: int) -> torch.Tensor:
    """Convert flashevo's die-major all-gather output to rank-major."""
    bs = out_dd.shape[0] // world_size
    rest = out_dd.shape[1:]
    if bs < 2 or bs % 2 == 1:
        raise RuntimeError(
            f"flashevo all_gather requires an even per-rank row count (got {bs})"
        )
    bsh = bs // 2
    h = 1
    for d in rest:
        h *= d
    rm = torch.empty(
        (world_size * bs,) + rest, dtype=out_dd.dtype, device=out_dd.device
    )
    for r in range(world_size):
        rm[r * bs : (r + 1) * bs] = torch.cat(
            [
                out_dd[r * bsh : (r + 1) * bsh].reshape(bsh, h),
                out_dd[
                    world_size * bsh + r * bsh : world_size * bsh + (r + 1) * bsh
                ].reshape(bsh, h),
            ],
            dim=0,
        ).reshape(bs, *rest)
    return rm


def _dd_all_gather_rowsplit(
    input_: torch.Tensor,
    world_size: int,
    global_rank: int,
    global_world_size: int,
) -> torch.Tensor | None:
    """Flashevo all-gather for row-split double-die input, rank-major output."""
    orig_rows = input_.shape[0]
    odd = orig_rows % 2 == 1
    src = torch.cat([input_, input_], dim=0) if odd else input_
    t, orig_dtype = _to_flashevo_dtype(src)
    t = _ensure_row_split(t)
    _check_flashevo_layout(t, "all_gather")
    bs_logical = t.shape[0]

    import torch_lpu

    out_dd = torch_lpu.empty_with_format(
        (bs_logical * world_size,) + t.shape[1:],
        dtype=t.dtype,
        device=t.device,
        split_dim=0,
    )
    fe = _flash_evo_dist()
    if fe is None or not _ensure_flash_evo_dist(global_rank, global_world_size):
        return None
    _prepare_fe_stream(fe)
    fe.dist_all_gather(out_dd, t)
    _after_collective()
    out_dd = _dd_cast_back(out_dd, orig_dtype)
    rm = _dd_gather_permute(out_dd, world_size)
    if odd:
        # Each rank block is [real rows; duplicate rows]; keep the real rows.
        rest = rm.shape[1:]
        rm = (
            rm.reshape(world_size, bs_logical, *rest)[:, :orig_rows]
            .reshape(world_size * orig_rows, *rest)
            .contiguous()
        )
    return rm


# ---- CommunicatorFL method implementations (LPU + flagcx-disabled only) ----


def _fe_all_reduce_sum(fe, input_: torch.Tensor) -> torch.Tensor:
    """Sum input_ across ranks through flashevo without mutating it."""
    orig_rows = input_.shape[0]
    odd = orig_rows % 2 == 1
    if odd:
        # flashevo splits the row dim evenly across the two dies; an odd row
        # count leaves the halves asymmetric and corrupts the reduction, so
        # append one mirrored row, reduce, and drop it.
        src = torch.cat([input_, input_[-1:]], dim=0)
    elif input_.dtype in _FLASH_EVO_DTYPES and _dd_is_row_split(input_):
        # Upstream returns a fresh tensor; keep that contract for whitelist
        # dtypes that are reduced in place.
        src = input_.clone()
    else:
        src = input_
    t, orig_dtype = _to_flashevo_dtype(src)
    t = _ensure_row_split(t)
    _check_flashevo_layout(t, "all_reduce")
    _prepare_fe_stream(fe)
    fe.dist_all_reduce(t, t, "sum")
    _after_collective()
    out = _dd_cast_back(t, orig_dtype)
    return out[:orig_rows] if odd else out


def _lpu_all_reduce(self, input_):
    fe = _flash_evo_for(self, input_)
    if fe is not None:
        return _fe_all_reduce_sum(fe, input_)
    _require_fallback_safe(input_, "all_reduce")
    out = input_.clone()
    torch.distributed.all_reduce(out, group=self.device_group)
    return out


def _lpu_reduce_scatter(self, input_: torch.Tensor, dim: int = -1):
    world_size = self.world_size
    if dim < 0:
        dim += input_.dim()
    input_tensor = input_.movedim(dim, 0).contiguous()
    assert input_tensor.shape[0] % world_size == 0
    chunk_size = input_tensor.shape[0] // world_size
    offset = self.rank_in_group * chunk_size

    fe = _flash_evo_for(self, input_tensor)
    if fe is not None:
        # flashevo reduce_scatter is die-major; summing all chunks (extra
        # bandwidth) and slicing the local rank-major chunk is equivalent.
        out = _fe_all_reduce_sum(fe, input_tensor)[offset : offset + chunk_size]
        return out.movedim(0, dim).contiguous()

    _require_fallback_safe(input_, "reduce_scatter")
    reduced = input_tensor.clone()
    torch.distributed.all_reduce(reduced, group=self.device_group)
    out = reduced[offset : offset + chunk_size]
    return out.movedim(0, dim).contiguous()


def _lpu_reduce_scatterv(
    self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
):
    world_size = self.world_size
    if dim < 0:
        dim += input_.dim()
    input_tensor = input_.movedim(dim, 0).contiguous()
    if sizes is not None:
        assert len(sizes) == world_size
        assert input_tensor.shape[0] == sum(sizes)
        chunk_size = sizes[self.rank_in_group]
        offset = sum(sizes[: self.rank_in_group])
    else:
        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        offset = self.rank_in_group * chunk_size

    fe = _flash_evo_for(self, input_tensor)
    if fe is not None:
        out = _fe_all_reduce_sum(fe, input_tensor)[offset : offset + chunk_size]
        return out.movedim(0, dim).contiguous()

    _require_fallback_safe(input_, "reduce_scatterv")
    reduced = input_tensor.clone()
    torch.distributed.all_reduce(reduced, group=self.device_group)
    out = reduced[offset : offset + chunk_size]
    return out.movedim(0, dim).contiguous()


def _lpu_all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    world_size = self.world_size
    if dim < 0:
        dim += input_.dim()
    if _flash_evo_for(self, input_) is not None:
        rm = _dd_all_gather_rowsplit(
            input_, world_size, self.global_rank, self.global_world_size
        )
        if rm is not None:
            input_size = input_.size()
            out = rm.reshape((world_size,) + input_size).movedim(0, dim)
            return out.reshape(
                input_size[:dim]
                + (world_size * input_size[dim],)
                + input_size[dim + 1 :]
            )
    _require_fallback_safe(input_, "all_gather")
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    return DeviceCommunicatorBase.all_gather(self, input_, dim)


def _lpu_all_gatherv(
    self,
    input_: torch.Tensor | list[torch.Tensor],
    dim: int = 0,
    sizes: list[int] | None = None,
):
    if dim != 0:
        raise NotImplementedError("only dim 0 all-gatherv is supported")
    world_size = self.world_size
    if sizes is not None and all(s == sizes[0] for s in sizes):
        sizes = None

    def _one(inp: torch.Tensor, sizes: list[int] | None):
        if sizes is None:
            if _flash_evo_for(self, inp) is not None:
                rm = _dd_all_gather_rowsplit(
                    inp, world_size, self.global_rank, self.global_world_size
                )
                if rm is not None:
                    return rm
            _require_fallback_safe(inp, "all_gatherv")
            out = torch.empty(
                (inp.shape[0] * world_size,) + inp.shape[1:],
                dtype=inp.dtype,
                device=inp.device,
            )
            torch.distributed.all_gather_into_tensor(out, inp, group=self.device_group)
            return out
        max_rows = max(sizes)
        padded = inp
        if inp.shape[0] < max_rows:
            pad = torch.zeros(
                (max_rows - inp.shape[0],) + inp.shape[1:],
                dtype=inp.dtype,
                device=inp.device,
            )
            padded = torch.cat([inp, pad], dim=0)
        if _flash_evo_for(self, padded) is not None:
            rm = _dd_all_gather_rowsplit(
                padded, world_size, self.global_rank, self.global_world_size
            )
            if rm is not None:
                return torch.cat(
                    [
                        rm[r * max_rows : r * max_rows + sizes[r]]
                        for r in range(world_size)
                    ],
                    dim=0,
                )
        _require_fallback_safe(inp, "all_gatherv")
        gathered = torch.empty(
            (max_rows * world_size,) + inp.shape[1:],
            dtype=inp.dtype,
            device=inp.device,
        )
        torch.distributed.all_gather_into_tensor(
            gathered, padded, group=self.device_group
        )
        return torch.cat(
            [
                gathered[r * max_rows : r * max_rows + sizes[r]]
                for r in range(world_size)
            ],
            dim=0,
        )

    if isinstance(input_, torch.Tensor):
        return _one(input_, sizes)
    return [_one(inp, sizes) for inp in input_]


def _is_lpu_ccl_case(comm) -> bool:
    return (
        comm.device is not None
        and comm.device.type == "lpu"
        and comm.pyflagcx_comm is not None
        and comm.pyflagcx_comm.disabled
    )


def _wrap(orig, lpu_fn):
    @functools.wraps(orig)
    def wrapper(self, *args, **kwargs):
        if _is_lpu_ccl_case(self):
            return lpu_fn(self, *args, **kwargs)
        return orig(self, *args, **kwargs)

    return wrapper


def patch_flashevo_ccl() -> bool:
    """Route CommunicatorFL TP collectives through flashevo on LPU."""
    if _FLASHEVO_CCL_PATCHED:
        return False
    from vllm_fl.distributed.communicator import CommunicatorFL

    if is_patched(CommunicatorFL, _PATCH_FLAG):
        globals()["_FLASHEVO_CCL_PATCHED"] = True
        return False

    mark_patched(CommunicatorFL, _PATCH_FLAG)
    replacements = (
        ("all_reduce", _lpu_all_reduce),
        ("reduce_scatter", _lpu_reduce_scatter),
        ("reduce_scatterv", _lpu_reduce_scatterv),
        ("all_gather", _lpu_all_gather),
        ("all_gatherv", _lpu_all_gatherv),
    )
    for name, lpu_fn in replacements:
        orig = getattr(CommunicatorFL, name)
        bind_attribute(CommunicatorFL, name, _wrap(orig, lpu_fn))

    orig_destroy = CommunicatorFL.destroy

    def destroy(self):
        if _is_lpu_ccl_case(self):
            _destroy_flash_evo_dist()
        return orig_destroy(self)

    bind_attribute(CommunicatorFL, "destroy", destroy)
    globals()["_FLASHEVO_CCL_PATCHED"] = True
    logger.info(
        "LPU: routing CommunicatorFL collectives through flashevo XCCL when "
        "FlagCX is disabled"
    )
    return True
