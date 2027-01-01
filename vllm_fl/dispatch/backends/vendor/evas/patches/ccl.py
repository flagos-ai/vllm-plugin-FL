# Copyright (c) 2026 BAAI. All rights reserved.
"""Route LPU tensor-parallel collectives directly through libxccl via ctypes.

EVAS runs without FlagCX (``FLAGCX_PATH`` unset), so ``PyFlagcxCommunicator`` is
disabled and ``CommunicatorFL`` falls back to ``torch.distributed`` with the
``zccl`` backend, which mishandles row-split double-die tensors on LPU. Calling
XCCL directly via ctypes avoids importing ``flash_evo`` (which overrides
``torch.Tensor``'s global DLPack exchange API and needs ``tvm_ffi 0.1.7+lpu``,
breaking the image's ``tvm_ffi 0.1.16`` / ``xgrammar``). ``torch_lpu`` already
maps ``libxccl.so`` and links no ``tvm_ffi``.

xccl.h ABI and library-selection contracts:
- ``xcclDataBuffer_t.dataCount`` is elements per die (``numel // 2``); ``count``
  argument is total elements (``numel``) for both AllReduce and AllGather.
- ``xcclUniqueId`` (128 bytes) is passed by value; field must be ``c_ubyte``
  (``c_char`` converts via NUL-terminated ``bytes`` and truncates unique IDs).
- XCCL caches per-algorithm launch descriptors: call ``xcclFlushCCLCache`` with
  the previous algorithm when switching AllReduce (2) <-> AllGather (6).
- Bind only the single libxccl image already mapped in this process (shared with
  ``libtorch_lpu``). To select the SDK release build (e.g.
  ``/opt/evas/base_env/xccl_tp4_v2_fullmesh/lib/libxccl.so``), prepend its dir to
  ``LD_LIBRARY_PATH`` before Python execs (after profile scripts that overwrite
  ``LD_LIBRARY_PATH``); never ``LD_PRELOAD`` (no SONAME -> maps a second copy).

Group capability is agreed unanimously over a gloo control group before XCCL
init; once init starts, any failure cleans up and raises on all ranks.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import functools
import os

import torch

from vllm.logger import init_logger

from ._patch_utils import bind_attribute, is_patched, mark_patched

logger = init_logger(__name__)

XCCL_DIE_NUM = 2
XCCL_UNIQUE_ID_BYTES = 128
XCCL_SUM = 0

FLUSH_ALGO_ALL_REDUCE = 2
FLUSH_ALGO_ALL_GATHER = 6

XCCL_DTYPES: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.float16: 1,
    torch.int32: 8,
    torch.int8: 4,
}

_M_UID = "_Z15xcclGetUniqueIdP12xcclUniqueId"
_M_INIT = "_Z16xcclCommInitRankPP8xcclCommi12xcclUniqueIdibiP15xcclModelConfig"
_M_AR = "_Z13xcclAllReducePKvPvm14xcclDataType_t11xcclRedOp_tP8xcclCommS1_"
_M_AG = "_Z13xcclAllGatherPKvPvm14xcclDataType_tP8xcclCommS1_"
_M_DES = "_Z15xcclCommDestroyP8xcclComm"
_M_FLUSH = "_Z17xcclFlushCCLCachePv15xcclFlushAlgo_t"


class XcclUniqueId(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_ubyte * XCCL_UNIQUE_ID_BYTES)]


class XcclDataBuffer(ctypes.Structure):
    _fields_ = [
        ("dataBuff", ctypes.c_void_p * XCCL_DIE_NUM),
        ("dataCount", ctypes.c_size_t * XCCL_DIE_NUM),
    ]


def find_libxccl() -> str:
    """Return the single already-mapped libxccl image, or raise if more than one exists."""
    maps = "/proc/self/maps"
    if os.path.exists(maps):
        paths: list[str] = []
        with open(maps) as f:
            for line in f:
                if "libxccl.so" in line and "/" in line:
                    p = line.strip().split()[-1]
                    if p not in paths:
                        paths.append(p)
        if len(paths) > 1:
            raise RuntimeError(f"multiple libxccl images mapped in process: {paths}")
        if paths:
            return paths[0]
    return "libxccl.so"


class XcclLibrary:
    """Stateless ctypes wrapper over libxccl functions (comm handles are ints)."""

    def __init__(self, handle: ctypes.CDLL, path: str) -> None:
        self.handle = handle
        self.path = path
        self._uid = getattr(handle, _M_UID)
        self._uid.argtypes = [ctypes.POINTER(XcclUniqueId)]
        self._uid.restype = ctypes.c_int
        self._init = getattr(handle, _M_INIT)
        self._init.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            XcclUniqueId,
            ctypes.c_int,
            ctypes.c_bool,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self._init.restype = ctypes.c_int
        self._ar = getattr(handle, _M_AR)
        self._ar.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._ar.restype = ctypes.c_int
        self._ag = getattr(handle, _M_AG)
        self._ag.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._ag.restype = ctypes.c_int
        self._des = getattr(handle, _M_DES)
        self._des.argtypes = [ctypes.c_void_p]
        self._des.restype = ctypes.c_int
        self._flush = getattr(handle, _M_FLUSH)
        self._flush.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._flush.restype = ctypes.c_int
        self._getver = getattr(handle, "_Z14xcclGetVersionv", None)
        if self._getver is not None:
            self._getver.argtypes = []
            self._getver.restype = ctypes.c_char_p

    def get_version(self) -> str:
        if self._getver is None:
            return "unknown"
        v = self._getver()
        return v.decode("utf-8", errors="replace").strip() if v else "unknown"

    def get_unique_id(self) -> bytes:
        uid = XcclUniqueId()
        rc = int(self._uid(ctypes.byref(uid)))
        if rc != 0:
            raise RuntimeError(f"xcclGetUniqueId failed with rc={rc}")
        return bytes(uid.internal)

    def init_rank(self, nranks: int, uid_bytes: bytes, rank: int) -> tuple[int, int]:
        if len(uid_bytes) != XCCL_UNIQUE_ID_BYTES:
            raise ValueError(f"unique id must be {XCCL_UNIQUE_ID_BYTES} bytes")
        uid = XcclUniqueId()
        ctypes.memmove(ctypes.addressof(uid), uid_bytes, XCCL_UNIQUE_ID_BYTES)
        comm = ctypes.c_void_p(None)
        rc = int(
            self._init(
                ctypes.byref(comm),
                nranks,
                uid,
                rank,
                False,
                0,
                None,
            )
        )
        return rc, int(comm.value or 0)

    def comm_destroy(self, comm: int) -> int:
        if not comm:
            return 0
        return int(self._des(ctypes.c_void_p(comm)))

    def flush_cache(self, stream_ptr: int, prev_algo: int) -> int:
        return int(self._flush(ctypes.c_void_p(stream_ptr), prev_algo))

    def all_reduce_inplace(
        self,
        comm: int,
        die_ptrs: tuple[int, int],
        count_per_die: int,
        dtype_code: int,
        stream_ptr: int,
    ) -> int:
        sb = XcclDataBuffer(
            (ctypes.c_void_p * XCCL_DIE_NUM)(*die_ptrs),
            (ctypes.c_size_t * XCCL_DIE_NUM)(count_per_die, count_per_die),
        )
        rb = XcclDataBuffer(
            (ctypes.c_void_p * XCCL_DIE_NUM)(*die_ptrs),
            (ctypes.c_size_t * XCCL_DIE_NUM)(count_per_die, count_per_die),
        )
        return int(
            self._ar(
                ctypes.byref(sb),
                ctypes.byref(rb),
                count_per_die * XCCL_DIE_NUM,
                dtype_code,
                XCCL_SUM,
                ctypes.c_void_p(comm),
                ctypes.c_void_p(stream_ptr),
            )
        )

    def all_gather(
        self,
        comm: int,
        in_ptrs: tuple[int, int],
        out_ptrs: tuple[int, int],
        in_count_per_die: int,
        dtype_code: int,
        stream_ptr: int,
    ) -> int:
        sb = XcclDataBuffer(
            (ctypes.c_void_p * XCCL_DIE_NUM)(*in_ptrs),
            (ctypes.c_size_t * XCCL_DIE_NUM)(in_count_per_die, in_count_per_die),
        )
        rb = XcclDataBuffer(
            (ctypes.c_void_p * XCCL_DIE_NUM)(*out_ptrs),
            (ctypes.c_size_t * XCCL_DIE_NUM)(in_count_per_die, in_count_per_die),
        )
        return int(
            self._ag(
                ctypes.byref(sb),
                ctypes.byref(rb),
                in_count_per_die * XCCL_DIE_NUM,
                dtype_code,
                ctypes.c_void_p(comm),
                ctypes.c_void_p(stream_ptr),
            )
        )


def load_libxccl() -> XcclLibrary:
    preferred = find_libxccl()
    candidates = [preferred]
    if preferred != "libxccl.so":
        candidates.append("libxccl.so")
    last_err: Exception | None = None
    for path in candidates:
        try:
            handle = ctypes.CDLL(path, mode=os.RTLD_LOCAL)
            return XcclLibrary(handle, path)
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f"unable to load libxccl from {candidates}: {last_err}")


_PATCH_FLAG = "_fl_lpu_ccl_patched"
_XCCL_CCL_PATCHED = False
_XCCL_DIST_INITIALIZED = False
_XCCL_DIST_GROUP: tuple[int, int] | None = None
_XCCL_CLEANUP_REGISTERED = False
_XCCL_DIST_FAILED = False
_XCCL_PRECHECK_GROUP = None
_XCCL_COMM = 0
_XCCL_LAST_FLUSH_ALGO: int | None = None
_XCCL_LIB_CACHE: tuple[XcclLibrary | None, str] = (None, "not loaded")


def _xccl_lib() -> tuple[XcclLibrary | None, str]:
    global _XCCL_LIB_CACHE
    if _XCCL_LIB_CACHE[0] is not None or _XCCL_LIB_CACHE[1] != "not loaded":
        return _XCCL_LIB_CACHE
    try:
        _XCCL_LIB_CACHE = (load_libxccl(), "ok")
    except Exception as exc:  # noqa: BLE001 -- precheck reports, never raises
        _XCCL_LIB_CACHE = (None, f"{type(exc).__name__}: {exc}")
    return _XCCL_LIB_CACHE


def _after_collective() -> None:
    if not torch.lpu.is_current_stream_capturing():
        torch.lpu.synchronize()


def _precheck_control_group(world_size: int):
    """Return a cached gloo CPU group for pre-init exchange."""
    global _XCCL_PRECHECK_GROUP
    if _XCCL_PRECHECK_GROUP is None:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            return None
        if dist.get_world_size() != world_size:
            raise RuntimeError(
                f"XCCL precheck requires default-group size {world_size}, "
                f"but torch.distributed world_size is {dist.get_world_size()}"
            )
        _XCCL_PRECHECK_GROUP = dist.new_group(
            ranks=list(range(world_size)), backend="gloo"
        )
    return _XCCL_PRECHECK_GROUP


def _gather_group_capability(local_status: tuple[bool, str], world_size: int) -> list:
    """Exchange readiness over gloo so all ranks take one decision."""
    statuses: list[tuple[bool, str]] = [None] * world_size  # type: ignore[list-item]
    group = _precheck_control_group(world_size)
    if group is None:
        raise RuntimeError(
            "torch.distributed is not initialized; cannot agree XCCL "
            "capability across ranks"
        )
    torch.distributed.all_gather_object(statuses, local_status, group=group)
    return statuses


def _local_xccl_precheck(rank: int, world_size: int) -> tuple[bool, str]:
    if world_size < 2 or rank < 0 or rank >= world_size:
        return (
            False,
            f"XCCL requires world_size >= 2 (got rank={rank}, world_size={world_size})",
        )
    lib, err = _xccl_lib()
    if lib is None:
        return False, f"libxccl is not loadable: {err}"
    try:
        torch.lpu.current_device()
    except Exception as exc:  # noqa: BLE001 -- precheck must report, not throw
        return False, f"torch.lpu.current_device failed: {exc}"
    return True, "ok"


def _fallback_layout_safe(tensor: torch.Tensor) -> bool:
    """Reject row-split double-die tensors on zccl.

    Non-activation tensors (1D integers, empty tensors, non-floating dtypes)
    never route to XCCL and keep using torch.distributed as before.
    """
    return not _dd_is_row_split(tensor)


def _require_fallback_safe(tensor: torch.Tensor, op_name: str) -> None:
    if not _fallback_layout_safe(tensor):
        raise RuntimeError(
            f"XCCL unavailable for {op_name}; refusing torch.distributed "
            "fallback on an unverified layout "
            f"(shape={tuple(tensor.shape)}, dtype={tensor.dtype}, "
            f"split_dim={getattr(tensor, 'split_dim', lambda: -1)()})"
        )


def _ensure_xccl_dist(rank: int, world_size: int) -> bool:
    """Initialize XCCL once after pre-vote and post-init group vote.

    Returns False only on a unanimous pre-init capability decline. Any local or
    peer failure after XCCL init starts cleans up and raises on every rank.
    """
    global _XCCL_COMM, _XCCL_DIST_INITIALIZED, _XCCL_LAST_FLUSH_ALGO
    if _XCCL_DIST_FAILED:
        raise RuntimeError(
            "XCCL dist init previously failed on this rank; "
            "refusing to reinitialize or silently fall back"
        )
    if _XCCL_DIST_INITIALIZED:
        if (rank, world_size) != _XCCL_DIST_GROUP:
            raise RuntimeError(
                "XCCL dist is already initialized for "
                f"{_XCCL_DIST_GROUP}; cannot also serve "
                f"(rank={rank}, world_size={world_size})"
            )
        return True

    statuses = _gather_group_capability(
        _local_xccl_precheck(rank, world_size), world_size
    )
    if len(statuses) != world_size or not all(ok for ok, _ in statuses):
        logger.warning(
            "LPU: XCCL precheck declined on group (rank=%d, statuses=%s)",
            rank,
            statuses,
        )
        return False

    lib, lib_err = _xccl_lib()
    init_error = None
    new_comm = 0
    try:
        if lib is None:
            raise RuntimeError(lib_err)
        cpu_group = _precheck_control_group(world_size)
        uid_t = torch.zeros(XCCL_UNIQUE_ID_BYTES, dtype=torch.uint8)
        if rank == 0:
            uid_t.copy_(
                torch.frombuffer(bytearray(lib.get_unique_id()), dtype=torch.uint8)
            )
        torch.distributed.broadcast(uid_t, src=0, group=cpu_group)
        rc, new_comm = lib.init_rank(world_size, uid_t.numpy().tobytes(), rank)
        if rc != 0 or not new_comm:
            raise RuntimeError(f"xcclCommInitRank failed with rc={rc}")
    except Exception as exc:  # noqa: BLE001 -- report to group vote before raising
        init_error = exc
        if lib is not None and new_comm:
            with contextlib.suppress(Exception):
                lib.comm_destroy(new_comm)
            new_comm = 0

    try:
        results = _gather_group_capability(
            (init_error is None, str(init_error) if init_error else ""), world_size
        )
        group_ok = len(results) == world_size and all(ok for ok, _ in results)
    except Exception as vote_exc:  # noqa: BLE001 -- fail closed if vote cannot agree
        init_error = init_error or vote_exc
        group_ok = False

    if init_error is not None or not group_ok or not new_comm:
        globals()["_XCCL_DIST_FAILED"] = True
        if lib is not None and new_comm:
            with contextlib.suppress(Exception):
                lib.comm_destroy(new_comm)
        with contextlib.suppress(Exception):
            torch.lpu.synchronize()
        logger.error(
            "LPU: XCCL dist init failed on group (rank=%d, world_size=%d): %s",
            rank,
            world_size,
            init_error,
        )
        raise RuntimeError(
            f"XCCL dist init failed on group at rank {rank}/{world_size}; "
            "cleaned up and aborting group"
        ) from init_error

    _XCCL_COMM = new_comm
    _XCCL_LAST_FLUSH_ALGO = None
    _XCCL_DIST_INITIALIZED = True
    globals()["_XCCL_DIST_GROUP"] = (rank, world_size)
    lib_now, _ = _xccl_lib()
    ver_text = lib_now.get_version() if lib_now is not None else "unknown"
    commit = next((ln for ln in ver_text.splitlines() if ln.startswith("commit=")), "")
    logger.info(
        "LPU: XCCL dist initialized via libxccl ctypes (rank=%d, world_size=%d, lib=%s, %s)",
        rank,
        world_size,
        lib_now.path if lib_now is not None else "",
        commit,
    )
    _register_cleanup()
    return True


def _destroy_xccl_dist() -> None:
    global _XCCL_COMM, _XCCL_DIST_INITIALIZED, _XCCL_LAST_FLUSH_ALGO
    if not _XCCL_DIST_INITIALIZED:
        return
    _XCCL_DIST_INITIALIZED = False
    comm = _XCCL_COMM
    _XCCL_COMM = 0
    _XCCL_LAST_FLUSH_ALGO = None
    globals()["_XCCL_DIST_GROUP"] = None
    lib, _ = _xccl_lib()
    with contextlib.suppress(Exception):  # dead device has nothing left to drain
        torch.lpu.synchronize()
    if lib is not None and comm:
        try:
            lib.comm_destroy(comm)
        except Exception as exc:  # noqa: BLE001 -- teardown must not mask exit
            logger.warning("XCCL comm destroy failed: %s", exc)


def _register_cleanup() -> None:
    if not _XCCL_CLEANUP_REGISTERED:
        globals()["_XCCL_CLEANUP_REGISTERED"] = True
        atexit.register(_destroy_xccl_dist)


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


def _to_xccl_dtype(t: torch.Tensor) -> tuple[torch.Tensor, torch.dtype]:
    # bf16 widens to fp32 (same exponent range; XCCL bf16 path is unvalidated here).
    if t.dtype in XCCL_DTYPES:
        return t, t.dtype
    return t.to(torch.float32), t.dtype


def _ensure_row_split(t: torch.Tensor) -> torch.Tensor:
    t = t.contiguous()
    if _dd_is_row_split(t):
        return t
    return torch.ops.lpu.clone_with_split_dim(t, split_dim=0)


def _check_xccl_layout(t: torch.Tensor, op_name: str) -> None:
    if not _dd_is_row_split(t) or not t.is_contiguous() or t.numel() % 2 != 0:
        raise RuntimeError(
            f"XCCL {op_name} requires contiguous row-split tensor with even numel "
            f"(got split_dim={getattr(t, 'split_dim', lambda: -1)()}, "
            f"shape={tuple(t.shape)}, contiguous={t.is_contiguous()})"
        )


def _dd_die_ptrs(
    t: torch.Tensor,
) -> tuple[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]:
    # unzip returns views anchored at die0 and die1 bases; keep views referenced
    # by the caller until the collective has completed so storage is not freed.
    u0, u1 = torch.ops.lpu.unzip_double_die_tensor(t)
    return (int(u0.data_ptr()), int(u1.data_ptr())), (u0, u1)


def _dd_cast_back(dd: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
    return dd.to(orig_dtype) if orig_dtype != dd.dtype else dd


def _use_xccl(comm, tensor: torch.Tensor) -> bool:
    """Return True when all ranks agree XCCL serves this collective."""
    if comm.world_size == 1:
        return False
    if tensor.dtype not in XCCL_DTYPES and tensor.dtype != torch.bfloat16:
        return False
    if not (_dd_is_row_split(tensor) or _is_activation(tensor)):
        return False
    if comm.world_size != comm.global_world_size:
        raise RuntimeError(
            "XCCL supports only the process-global communicator, "
            f"but this collective is for a subgroup (rank={comm.rank}, "
            f"world={comm.world_size}, ranks={comm.ranks})"
        )
    return _ensure_xccl_dist(comm.global_rank, comm.global_world_size)


def _dd_gather_permute(out_dd: torch.Tensor, world_size: int) -> torch.Tensor:
    """Convert XCCL's die-major all-gather output to rank-major."""
    bs = out_dd.shape[0] // world_size
    rest = out_dd.shape[1:]
    if bs < 2 or bs % 2 == 1:
        raise RuntimeError(
            f"XCCL all_gather requires an even per-rank row count (got {bs})"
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


def _run_all_gather(out_dd: torch.Tensor, t: torch.Tensor) -> None:
    """Gather row-split tensors t (in) and out_dd (out, die-major) via XCCL."""
    global _XCCL_LAST_FLUSH_ALGO
    lib, _ = _xccl_lib()
    if lib is None or not _XCCL_DIST_INITIALIZED:
        raise RuntimeError("XCCL dist is not initialized for all_gather")
    in_ptrs, keep_in = _dd_die_ptrs(t)
    out_ptrs, keep_out = _dd_die_ptrs(out_dd)
    stream_ptr = int(torch.lpu.current_stream().lpu_stream)
    if (
        _XCCL_LAST_FLUSH_ALGO is not None
        and _XCCL_LAST_FLUSH_ALGO != FLUSH_ALGO_ALL_GATHER
    ):
        lib.flush_cache(stream_ptr, _XCCL_LAST_FLUSH_ALGO)
    _XCCL_LAST_FLUSH_ALGO = FLUSH_ALGO_ALL_GATHER
    rc = lib.all_gather(
        _XCCL_COMM,
        in_ptrs,
        out_ptrs,
        t.numel() // 2,
        XCCL_DTYPES[t.dtype],
        stream_ptr,
    )
    _after_collective()
    if rc != 0:
        raise RuntimeError(f"xcclAllGather failed with rc={rc}")


def _run_all_reduce_inplace(t: torch.Tensor) -> None:
    """Reduce row-split tensor t in place via XCCL."""
    global _XCCL_LAST_FLUSH_ALGO
    lib, _ = _xccl_lib()
    if lib is None or not _XCCL_DIST_INITIALIZED:
        raise RuntimeError("XCCL dist is not initialized for all_reduce")
    ptrs, keep = _dd_die_ptrs(t)
    stream_ptr = int(torch.lpu.current_stream().lpu_stream)
    if (
        _XCCL_LAST_FLUSH_ALGO is not None
        and _XCCL_LAST_FLUSH_ALGO != FLUSH_ALGO_ALL_REDUCE
    ):
        lib.flush_cache(stream_ptr, _XCCL_LAST_FLUSH_ALGO)
    _XCCL_LAST_FLUSH_ALGO = FLUSH_ALGO_ALL_REDUCE
    rc = lib.all_reduce_inplace(
        _XCCL_COMM, ptrs, t.numel() // 2, XCCL_DTYPES[t.dtype], stream_ptr
    )
    _after_collective()
    if rc != 0:
        raise RuntimeError(f"xcclAllReduce failed with rc={rc}")


def _dd_all_gather_rowsplit(
    input_: torch.Tensor,
    world_size: int,
    global_rank: int,
    global_world_size: int,
) -> torch.Tensor:
    """XCCL all-gather for row-split double-die input, rank-major output."""
    import torch_lpu

    orig_rows = input_.shape[0]
    odd = orig_rows % 2 == 1
    src = torch.cat([input_, input_], dim=0) if odd else input_
    t, orig_dtype = _to_xccl_dtype(src)
    t = _ensure_row_split(t)
    _check_xccl_layout(t, "all_gather")
    bs_logical = t.shape[0]
    out_dd = torch_lpu.empty_with_format(
        (bs_logical * world_size,) + t.shape[1:],
        dtype=t.dtype,
        device=t.device,
        split_dim=0,
    )
    _run_all_gather(out_dd, t)
    out_dd = _dd_cast_back(out_dd, orig_dtype)
    rm = _dd_gather_permute(out_dd, world_size)
    if odd:
        rest = rm.shape[1:]
        rm = (
            rm.reshape(world_size, bs_logical, *rest)[:, :orig_rows]
            .reshape(world_size * orig_rows, *rest)
            .contiguous()
        )
    return rm


# ---- CommunicatorFL method implementations (LPU + flagcx-disabled only) ----


def _xccl_all_reduce_sum(input_: torch.Tensor) -> torch.Tensor:
    """Sum input_ across ranks through XCCL without mutating it."""
    orig_rows = input_.shape[0]
    odd = orig_rows % 2 == 1
    if odd:
        # XCCL row-split geometry needs symmetric die halves; append a mirror row.
        src = torch.cat([input_, input_[-1:]], dim=0)
    elif input_.dtype in XCCL_DTYPES and _dd_is_row_split(input_):
        src = input_.clone()
    else:
        src = input_
    t, orig_dtype = _to_xccl_dtype(src)
    t = _ensure_row_split(t)
    _check_xccl_layout(t, "all_reduce")
    _run_all_reduce_inplace(t)
    out = _dd_cast_back(t, orig_dtype)
    return out[:orig_rows] if odd else out


def _lpu_all_reduce(self, input_):
    if _use_xccl(self, input_):
        return _xccl_all_reduce_sum(input_)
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

    if _use_xccl(self, input_tensor):
        # Sum all chunks and slice the local chunk (extra bandwidth, exact).
        out = _xccl_all_reduce_sum(input_tensor)[offset : offset + chunk_size]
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

    if _use_xccl(self, input_tensor):
        out = _xccl_all_reduce_sum(input_tensor)[offset : offset + chunk_size]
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
    if _use_xccl(self, input_):
        rm = _dd_all_gather_rowsplit(
            input_, world_size, self.global_rank, self.global_world_size
        )
        input_size = input_.size()
        out = rm.reshape((world_size,) + input_size).movedim(0, dim)
        return out.reshape(
            input_size[:dim] + (world_size * input_size[dim],) + input_size[dim + 1 :]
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
            if _use_xccl(self, inp):
                return _dd_all_gather_rowsplit(
                    inp, world_size, self.global_rank, self.global_world_size
                )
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
        if _use_xccl(self, padded):
            rm = _dd_all_gather_rowsplit(
                padded, world_size, self.global_rank, self.global_world_size
            )
            return torch.cat(
                [rm[r * max_rows : r * max_rows + sizes[r]] for r in range(world_size)],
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
        if _is_lpu_ccl_case(self) and self.world_size > 1:
            return lpu_fn(self, *args, **kwargs)
        return orig(self, *args, **kwargs)

    return wrapper


def patch_ccl() -> bool:
    """Route CommunicatorFL TP collectives through libxccl on LPU."""
    if _XCCL_CCL_PATCHED:
        return False
    from vllm_fl.distributed.communicator import CommunicatorFL

    if is_patched(CommunicatorFL, _PATCH_FLAG):
        globals()["_XCCL_CCL_PATCHED"] = True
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
        if _is_lpu_ccl_case(self) and self.world_size > 1:
            _destroy_xccl_dist()
        return orig_destroy(self)

    bind_attribute(CommunicatorFL, "destroy", destroy)
    globals()["_XCCL_CCL_PATCHED"] = True
    logger.info(
        "LPU: routing CommunicatorFL collectives through libxccl XCCL when "
        "FlagCX is disabled"
    )
    return True
