# Copyright 2026 BAAI. All rights reserved.
"""The device/constructor surface of ``PyFlagcxCommunicator`` on a stub host.

``tests/unit_tests/coverage/distributed/test_flagcx_collective_bindings.py``
exercises the collective entry points but skips wherever a real ``vllm``
import is unavailable, which is every CPU-only host. This module loads the
real ``vllm_fl.distributed.device_communicators.flagcx`` source under a
fabricated ``vllm`` graph (the same loader-restore idiom as the models and
platform suites) and covers the parts the skipped file cannot reach:

* the full constructor happy path: device-context entry, comm init, the
  warmup all_reduce and stream synchronization;
* the constructor guards: world_size 1, missing library, library
  exception, path resolution (wheel library, FLAGCX_PATH fallback);
* the unique-id handling for both the stateless and the
  torch.distributed group paths, including the legacy ``.contents`` API;
* ``destroy()``'s txda abort thread lifecycle (native abort invoked,
  memoization, thread-start failure logging, abort failure logging,
  non-txda no-op);
* ``_current_stream`` / ``_copy_flagcx_stream`` per-device dispatch;
* ``all_reduce``'s dedicated comm-stream submission, explicit-stream
  handling and the disabled/trace-tensor guards;
* ``group_start``/``group_end`` legacy-vs-comm-arg dispatch.

Vendor device types (npu/gcu/txda/musa) do not exist on CPU torch builds,
so the methods that only read ``device.type`` use ``SimpleNamespace(type=...)``
doubles — the suite's standard vendor-device idiom — while full-constructor
tests install a recording fake ``torch.cuda`` (the fallback branch) or a
fake ``torch.<vendor>`` module. The native FlagCX boundary is a recording
mock; every tensor the code under test touches is a plain CPU tensor.
"""

import contextlib
import ctypes
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.distributed import ReduceOp

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _ROOT / "vllm_fl" / "distributed" / "device_communicators" / "flagcx.py"
_MODULE_NAME = "fl_cov_flagcx_comm_under_test"

# The constructor asserts ``isinstance(device, torch.device)`` and then
# dispatches on ``device.type``; vendor types do not exist on CPU builds.
# Registering "npu" as the privateuse1 backend makes ``torch.device("npu:0")``
# constructible exactly once per interpreter — this module is the only
# privateuse1 consumer in the suite, so the global slot is free.
with contextlib.suppress(RuntimeError):  # noqa: SIM115 - idempotent rename
    torch.utils.rename_privateuse1_backend("npu")

# The rename is process-global and NOT reversible, and it makes
# ``torch._C._accelerator_getAccelerator()`` report "npu" for the rest of
# this xdist worker. That alone is harmless — the poison comes from
# ``torch.accelerator.is_available()`` / ``torch.get_device_module`` raising
# "Device 'npu' does not have a corresponding module registered as
# 'torch.npu'" for every LATER test that touches dynamo, opcheck or
# accelerator state (the 197-failure cascade on the CUDA CI lanes).
# Registering a ``torch.npu`` module shim alongside the rename keeps every
# accelerator API working: ``is_available`` consults the shim and reports
# False (there is no real NPU here), so later tests see "no accelerator"
# exactly as on an unpoisoned CPU build. The shim is idempotent and never
# removed, matching the once-per-interpreter rename above.
if not hasattr(torch, "npu"):
    _npu_shim = ModuleType("torch.npu")

    class _npu_device_ctx:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    _npu_shim.device = _npu_device_ctx
    _npu_shim.is_available = lambda: False
    _npu_shim.Event = object
    _npu_shim.Stream = object
    torch.npu = _npu_shim


def _leaf(name, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


class _OnceLogger:
    """vllm.logger.init_logger stand-in with the *_once helpers."""

    def __init__(self, name):
        import logging

        self._log = logging.getLogger(name)

    def __getattr__(self, item):
        return getattr(self._log, item)

    def warning_once(self, *args, **kwargs):
        self._log.warning(*args, **kwargs)

    def info_once(self, *args, **kwargs):
        self._log.info(*args, **kwargs)


class _StatelessProcessGroup:
    """Stub of vllm.distributed.utils.StatelessProcessGroup."""

    def __init__(self, rank=0, world_size=2):
        self.rank = rank
        self.world_size = world_size

    def broadcast_obj(self, obj, src=0):
        return obj


class _FakeUniqueId(ctypes.Structure):
    """Real ctypes structure so ``ctypes.pointer`` accepts it (legacy API)."""

    _fields_ = [("internal", ctypes.c_uint8 * 16)]

    def __init__(self):
        super().__init__()
        self.internal = (ctypes.c_uint8 * 16)(*range(16))


class _RecordingTorchDeviceFn:
    """Stand-in for ``torch.<vendor>`` recording context/stream lookups."""

    def __init__(self, stream=None):
        self.stream = stream
        self.entered = []
        self.exited = 0
        self.current_stream_calls = []
        self.device_calls = []

    def device(self, device):
        self.device_calls.append(device)
        outer = self

        class _Ctx:
            def __enter__(inner):
                outer.entered.append(device)
                return inner

            def __exit__(inner, *exc):
                outer.exited += 1
                return False

        return _Ctx()

    def current_stream(self, device):
        self.current_stream_calls.append(device)
        return self.stream

    def Stream(self, device=None):
        """torch.<vendor>.Stream double for the NPU all-reduce stream path."""

        class _Stream:
            def submit(self, fn, *args):
                return fn(*args)

        return _Stream()


@pytest.fixture
def flagcx_module(monkeypatch):
    """Load the real flagcx.py source under the fabricated vllm graph.

    The vllm_fl package itself is pointed at the real source tree so the
    ``from vllm_fl.utils import _env_vendor_name`` import resolves the
    production helper (pure os.environ logic).
    """
    fl_pkg = ModuleType("vllm_fl")
    fl_pkg.__path__ = [str(_ROOT / "vllm_fl")]
    monkeypatch.setitem(sys.modules, "vllm_fl", fl_pkg)

    modules = {
        "vllm": _leaf("vllm", __path__=[]),
        "vllm.distributed": _leaf("vllm.distributed", __path__=[]),
        "vllm.distributed.utils": _leaf(
            "vllm.distributed.utils", StatelessProcessGroup=_StatelessProcessGroup
        ),
        "vllm.logger": _leaf("vllm.logger", init_logger=_OnceLogger),
        "vllm.utils": _leaf("vllm.utils", __path__=[]),
        "vllm.utils.torch_utils": _leaf(
            "vllm.utils.torch_utils", current_stream=lambda: _SyncStream()
        ),
        "vllm.platforms": _leaf(
            "vllm.platforms",
            current_platform=SimpleNamespace(vendor_name=None, device_type="cpu"),
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    import importlib.util

    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _MODULE_NAME, module)
    spec.loader.exec_module(module)
    return module


class _SyncStream:
    """A stream stub that records synchronize calls (warmup path)."""

    def __init__(self):
        self.synchronized = 0

    def synchronize(self):
        self.synchronized += 1


def _make_native(monkeypatch, flagcx_module):
    """A recording FLAGCXLibrary boundary wired to a fake library object."""
    native = Mock(
        spec_set=[
            "adaptor_stream_copy",
            "adaptor_stream_free",
            "flagcxGetUniqueId",
            "flagcxCommInitRank",
            "flagcxAllReduce",
            "flagcxGroupStart",
            "flagcxGroupEnd",
        ]
    )
    native.adaptor_stream_copy.return_value = "flagcx-stream"
    library = SimpleNamespace(lib={}, FLAGCX_CHECK=Mock())
    monkeypatch.setattr(flagcx_module, "FLAGCXLibrary", lambda path: native)
    monkeypatch.setattr(flagcx_module, "_flagcx_wheel_library", "/fake/libflagcx.so")
    monkeypatch.setattr(flagcx_module, "_flagcx_packaged_library", False)
    return native, library


def _arm_ctypes_bindings(monkeypatch, flagcx_module):
    """Identity doubles for the ctypes structs the collectives construct."""
    monkeypatch.setattr(flagcx_module, "buffer_type", lambda address=0: address)
    monkeypatch.setattr(
        flagcx_module,
        "flagcxDataTypeEnum",
        SimpleNamespace(from_torch=lambda dtype: dtype),
    )
    monkeypatch.setattr(
        flagcx_module,
        "flagcxRedOpTypeEnum",
        SimpleNamespace(from_torch=lambda op: op),
    )


def _full_constructor(
    flagcx_module,
    monkeypatch,
    group,
    device,
    library=None,
    warmup_stream=None,
    wheel_library="/fake/libflagcx.so",
):
    """Run the real constructor with a recording fake torch.cuda installed.

    CPU hosts have no CUDA runtime, so the fallback ``torch.cuda.device``
    branch (and, with ``monkeypatch`` on ``torch.<vendor>``, every vendor
    branch) needs a recording stand-in. Returns the communicator, the
    recording stub, and the native mock actually bound. ``wheel_library``
    may be None to disable the NPU FlagCXAllReduceStream import gate.
    """
    native = library if library is not None else Mock()
    if warmup_stream is not None:
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: warmup_stream)
    monkeypatch.setattr(flagcx_module, "FLAGCXLibrary", lambda path: native)
    if wheel_library is not None:
        monkeypatch.setattr(flagcx_module, "_flagcx_wheel_library", wheel_library)
    else:
        monkeypatch.setattr(flagcx_module, "_flagcx_wheel_library", None)
    monkeypatch.setattr(flagcx_module, "_flagcx_packaged_library", False)
    stub = _RecordingTorchDeviceFn()
    monkeypatch.setattr(torch, "cuda", stub, raising=False)
    comm = flagcx_module.PyFlagcxCommunicator(group, device)
    return comm, stub, native


def _new_communicator(flagcx_module, device_type):
    """Build a bare PyFlagcxCommunicator double with a namespace device.

    Vendor device types do not exist on CPU torch builds, so ``device`` is a
    ``SimpleNamespace(type=...)`` — the suite's standard vendor-device
    double. Only the attributes the methods under test read are set.
    """
    comm = object.__new__(flagcx_module.PyFlagcxCommunicator)
    comm.comm = None
    comm._all_reduce_stream = None
    comm._destroy_lock = threading.Lock()
    comm._destroy_started = False
    comm._destroy_thread = None
    comm.available = True
    comm.disabled = False
    comm.rank = 0
    comm.world_size = 2
    comm.device = (
        torch.device("cpu")
        if device_type == "cpu"
        else SimpleNamespace(type=device_type)
    )
    return comm


# ---------------------------------------------------------------------------
# Constructor happy path and guards
# ---------------------------------------------------------------------------


class TestConstructor:
    def test_full_construction_enters_cuda_fallback_context(
        self, flagcx_module, monkeypatch
    ):
        """The default (non-vendor) device enters torch.cuda.device, init's
        the comm, warms up with a one-element all_reduce and synchronizes."""
        native, _ = _make_native(monkeypatch, flagcx_module)
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        unique = _FakeUniqueId()
        monkeypatch.setattr(flagcx_module, "flagcxUniqueId", lambda: unique)
        warmup = _SyncStream()
        group = _StatelessProcessGroup(rank=1, world_size=2)
        comm, stub, native = _full_constructor(
            flagcx_module,
            monkeypatch,
            group,
            torch.device("cpu"),
            library=native,
            warmup_stream=warmup,
        )
        assert comm.available is True
        assert comm.disabled is False
        assert comm.device == torch.device("cpu")
        # The fallback device context was entered exactly once.
        assert stub.entered == [torch.device("cpu")]
        assert stub.exited == 1
        # Comm initialized with (world_size, unique_id, rank).
        native.flagcxCommInitRank.assert_called_once()
        args = native.flagcxCommInitRank.call_args[0]
        assert args[0] == 2
        assert args[2] == 1
        # Warmup: one all_reduce on the current stream, then synchronize.
        assert native.flagcxAllReduce.call_count == 1
        assert warmup.synchronized == 1
        # The broadcast replaced the empty unique id for the stateless path.
        assert comm.unique_id is unique

    def test_vendor_device_context_entered(self, flagcx_module, monkeypatch):
        """A vendor torch.<dev> module is preferred over the cuda fallback.

        The "npu" privateuse1 registration at module import makes a real
        ``torch.device("npu:0")`` constructible on CPU builds, so the
        constructor's isinstance guard passes and the npu branch runs.
        """
        native, _ = _make_native(monkeypatch, flagcx_module)
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        monkeypatch.setattr(flagcx_module, "flagcxUniqueId", lambda: _FakeUniqueId())
        # wheel_library=None clears the default library location, so give
        # the ctor the FLAGCX_PATH fallback instead of letting it disable.
        monkeypatch.setenv("FLAGCX_PATH", "/opt/flagcx")
        npu_stub = _RecordingTorchDeviceFn(stream=_SyncStream())
        monkeypatch.setattr(torch, "npu", npu_stub, raising=False)
        group = _StatelessProcessGroup(rank=0, world_size=2)
        native.flagcxGetUniqueId.return_value = _FakeUniqueId()
        warmup = _SyncStream()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: warmup)
        # The warmup allocates torch.zeros(1, device=npu) — no npu kernels
        # exist on CPU builds. A meta warmup tensor exercises the documented
        # trace-tensor guard of all_reduce (no native launch under tracing),
        # so the constructor completes without any device kernel while the
        # device-context selection under test still runs for real.
        warmup_data = torch.zeros(1, device="meta")
        monkeypatch.setattr(flagcx_module.torch, "zeros", lambda *a, **k: warmup_data)
        comm, cuda_stub, _ = _full_constructor(
            flagcx_module,
            monkeypatch,
            group,
            torch.device("npu:0"),
            library=native,
            wheel_library=None,
        )
        assert npu_stub.entered == [torch.device("npu:0")]
        assert cuda_stub.entered == []  # cuda fallback untouched

    def test_world_size_one_disables_communicator(self, flagcx_module, monkeypatch):
        """A single-rank group skips FlagCX construction entirely."""
        native, _ = _make_native(monkeypatch, flagcx_module)
        group = _StatelessProcessGroup(rank=0, world_size=1)
        comm = flagcx_module.PyFlagcxCommunicator(
            group, torch.device("cpu"), library_path="/fake"
        )
        assert comm.available is False
        assert comm.disabled is True
        assert comm.comm is None
        native.flagcxCommInitRank.assert_not_called()

    def test_missing_library_records_init_error(self, flagcx_module, monkeypatch):
        """With FLAGCXLibrary None the failure is recorded, not raised."""
        monkeypatch.setattr(flagcx_module, "FLAGCXLibrary", None)
        monkeypatch.setattr(flagcx_module, "_flagcx_packaged_library", False)
        monkeypatch.setattr(flagcx_module, "_flagcx_wheel_library", None)
        monkeypatch.delenv("FLAGCX_PATH", raising=False)
        group = _StatelessProcessGroup(rank=0, world_size=2)
        comm = flagcx_module.PyFlagcxCommunicator(group, torch.device("cpu"))
        assert comm.available is False
        assert comm.disabled is True
        assert isinstance(comm.init_error, ImportError)

    def test_library_construction_error_disables(self, flagcx_module, monkeypatch):
        """A library-level exception is swallowed into the disabled state."""

        def boom(path):
            raise OSError("cannot dlopen")

        monkeypatch.setattr(flagcx_module, "FLAGCXLibrary", boom)
        monkeypatch.setenv("FLAGCX_PATH", "/opt/flagcx")
        group = _StatelessProcessGroup(rank=0, world_size=2)
        comm = flagcx_module.PyFlagcxCommunicator(group, torch.device("cpu"))
        assert comm.disabled is True
        assert isinstance(comm.init_error, OSError)

    def test_wheel_library_path_used_by_default(self, flagcx_module, monkeypatch):
        """Without an explicit path the wheel library location is passed on."""
        native, _ = _make_native(monkeypatch, flagcx_module)
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        monkeypatch.setattr(flagcx_module, "flagcxUniqueId", lambda: _FakeUniqueId())
        warmup = _SyncStream()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: warmup)
        seen = []

        def fake_library(path):
            seen.append(path)
            return native

        monkeypatch.setattr(flagcx_module, "FLAGCXLibrary", fake_library)
        group = _StatelessProcessGroup(rank=0, world_size=2)
        stub = _RecordingTorchDeviceFn()
        monkeypatch.setattr(torch, "cuda", stub, raising=False)
        comm = flagcx_module.PyFlagcxCommunicator(group, torch.device("cpu"))
        assert seen == ["/fake/libflagcx.so"]
        assert comm.disabled is False

    def test_flagcx_path_env_fallback(self, flagcx_module, monkeypatch):
        """No wheel library: FLAGCX_PATH/build/lib is the default location."""
        native, _ = _make_native(monkeypatch, flagcx_module)
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        monkeypatch.setattr(flagcx_module, "flagcxUniqueId", lambda: _FakeUniqueId())
        warmup = _SyncStream()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: warmup)
        monkeypatch.setattr(flagcx_module, "_flagcx_wheel_library", None)
        monkeypatch.setenv("FLAGCX_PATH", "/opt/flagcx")
        seen = []

        def fake_library(path):
            seen.append(path)
            return native

        monkeypatch.setattr(flagcx_module, "FLAGCXLibrary", fake_library)
        group = _StatelessProcessGroup(rank=0, world_size=2)
        stub = _RecordingTorchDeviceFn()
        monkeypatch.setattr(torch, "cuda", stub, raising=False)
        flagcx_module.PyFlagcxCommunicator(group, torch.device("cpu"))
        assert len(seen) == 1
        assert seen[0].replace("\\", "/").endswith("build/lib/libflagcx.so")


class TestUniqueIds:
    def test_rank_zero_reads_native_unique_id(self, flagcx_module, monkeypatch):
        """Rank 0 of a stateless group gets the native unique id object."""
        native, _ = _make_native(monkeypatch, flagcx_module)
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        unique = SimpleNamespace(internal=list(range(16)))
        native.flagcxGetUniqueId.return_value = unique
        warmup = _SyncStream()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: warmup)
        group = _StatelessProcessGroup(rank=0, world_size=2)
        comm, _, _ = _full_constructor(
            flagcx_module, monkeypatch, group, torch.device("cpu"), library=native
        )
        assert comm.unique_id is unique
        native.flagcxGetUniqueId.assert_called_once_with()

    def test_nonzero_rank_builds_empty_unique_id(self, flagcx_module, monkeypatch):
        """Non-zero ranks construct the empty unique id before the broadcast."""
        native, _ = _make_native(monkeypatch, flagcx_module)
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        flagcx_module.flagcxUniqueId = _FakeUniqueId
        warmup = _SyncStream()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: warmup)
        group = _StatelessProcessGroup(rank=1, world_size=2)
        comm, _, _ = _full_constructor(
            flagcx_module, monkeypatch, group, torch.device("cpu"), library=native
        )
        # broadcast_obj replaced it with the (stub) broadcast result — the
        # empty instance was constructed on the way.
        assert comm.unique_id is not None

    def test_legacy_unique_id_uses_contents(self, flagcx_module, monkeypatch):
        """The legacy wrapper API exposes .contents of the unique id."""
        native = Mock(
            spec_set=[
                "adaptor_stream_copy",
                "adaptor_stream_free",
                "flagcxGetUniqueId",
                "flagcxCommInitRank",
                "flagcxAllReduce",
                "flagcxGroupStart",
                "flagcxGroupEnd",
                "handler",
            ]
        )
        native.adaptor_stream_copy.return_value = "flagcx-stream"
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        # The legacy API passes ``ctypes.pointer(self.unique_id)`` to
        # flagcxCommInitRank, so the contents must be a real ctypes
        # structure with storage.
        contents = _FakeUniqueId()
        native.flagcxGetUniqueId.return_value = SimpleNamespace(contents=contents)
        warmup = _SyncStream()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: warmup)
        monkeypatch.setattr(flagcx_module, "FLAGCXLibrary", lambda path: native)
        monkeypatch.setattr(
            flagcx_module, "_flagcx_wheel_library", "/fake/libflagcx.so"
        )
        monkeypatch.setattr(flagcx_module, "_flagcx_packaged_library", False)
        stub = _RecordingTorchDeviceFn()
        monkeypatch.setattr(torch, "cuda", stub, raising=False)
        group = _StatelessProcessGroup(rank=0, world_size=2)
        comm = flagcx_module.PyFlagcxCommunicator(group, torch.device("cpu"))
        assert comm.unique_id is contents
        assert comm._legacy_unique_id_api is True
        # The legacy API passes a ctypes pointer at comm init; LP.contents
        # builds a fresh view on each access, so compare the pointed-to
        # storage address instead of identity.
        init_args = native.flagcxCommInitRank.call_args[0]
        import ctypes as _ct

        assert isinstance(init_args[1], _ct._Pointer)
        assert _ct.addressof(init_args[1].contents) == _ct.addressof(contents)

    def test_modern_api_detected(self, flagcx_module, monkeypatch):
        """A wrapper without the legacy handler attribute is the modern API."""
        native, _ = _make_native(monkeypatch, flagcx_module)
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        native.flagcxGetUniqueId.return_value = SimpleNamespace(
            internal=list(range(16))
        )
        warmup = _SyncStream()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: warmup)
        group = _StatelessProcessGroup(rank=0, world_size=2)
        comm, _, _ = _full_constructor(
            flagcx_module, monkeypatch, group, torch.device("cpu"), library=native
        )
        assert comm._legacy_unique_id_api is False
        # The modern API passes the unique id object directly.
        init_args = native.flagcxCommInitRank.call_args[0]
        assert init_args[1] is comm.unique_id


class _FakeTorchDistributed:
    """Stands in for the torch.distributed group handling in the ctor."""

    def __init__(self):
        self.backend = "gloo"
        self.rank = 0
        self.world_size = 2
        self.ranks = [5, 6]
        self.broadcasts = []

    def is_initialized(self):
        return True

    def get_backend(self, group):
        return self.backend

    def get_rank(self, group):
        return self.rank

    def get_world_size(self, group):
        return self.world_size

    def get_process_group_ranks(self, group):
        return self.ranks

    def broadcast(self, tensor, src, group=None):
        self.broadcasts.append((tensor, src))
        return tensor


class TestTorchDistributedGroupConstruction:
    def test_group_broadcast_writes_unique_id_bytes(self, flagcx_module, monkeypatch):
        """A real process group broadcasts the id bytes from the group's
        first global rank and copies them into the unique id slots."""
        native, _ = _make_native(monkeypatch, flagcx_module)
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        fake_dist = _FakeTorchDistributed()
        monkeypatch.setattr(
            flagcx_module.dist, "is_initialized", fake_dist.is_initialized
        )
        monkeypatch.setattr(
            flagcx_module.dist, "get_backend", lambda g: fake_dist.backend
        )
        monkeypatch.setattr(flagcx_module.dist, "get_rank", lambda g: fake_dist.rank)
        monkeypatch.setattr(
            flagcx_module.dist, "get_world_size", lambda g: fake_dist.world_size
        )
        monkeypatch.setattr(
            flagcx_module.dist,
            "get_process_group_ranks",
            fake_dist.get_process_group_ranks,
        )
        monkeypatch.setattr(
            flagcx_module.dist,
            "broadcast",
            lambda tensor, src, group=None: (
                fake_dist.broadcasts.append((tensor, src)),
                tensor.fill_(7),
            ),
        )
        native_id = SimpleNamespace(internal=list(range(16)))
        monkeypatch.setattr(flagcx_module, "flagcxUniqueId", lambda: _FakeUniqueId())
        native.flagcxGetUniqueId.return_value = native_id
        warmup = _SyncStream()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: warmup)
        group = object()
        comm, _, _ = _full_constructor(
            flagcx_module, monkeypatch, group, torch.device("cpu"), library=native
        )
        assert len(fake_dist.broadcasts) == 1
        tensor, src = fake_dist.broadcasts[0]
        assert src == 5  # global rank of the group's first member
        # The broadcast tensor is a byte tensor built from the native id's
        # bytes (rank 0's own id) — same length, and the recording broadcast
        # has since overwritten the contents with the "received" 7s.
        assert tensor.dtype == torch.uint8
        assert tensor.numel() == len(native_id.internal)
        assert tensor.tolist() == [7] * 16
        # The received bytes land back in the unique id's slots, copied
        # slot by slot by the tolist write-back.
        assert comm.unique_id is native_id
        assert native_id.internal == [7] * 16


# ---------------------------------------------------------------------------
# _current_stream dispatch
# ---------------------------------------------------------------------------


class TestCurrentStreamDispatch:
    @pytest.mark.parametrize(
        ("device_type", "attribute"),
        [("npu", "npu"), ("gcu", "gcu"), ("txda", "txda")],
    )
    def test_device_stream_lookup(
        self, flagcx_module, monkeypatch, device_type, attribute
    ):
        """_current_stream resolves the vendor stream module on each device."""
        stream = SimpleNamespace(npu_stream=11, gcu_stream=22, txda_stream=33)
        stub = _RecordingTorchDeviceFn(stream=stream)
        monkeypatch.setattr(torch, attribute, stub, raising=False)
        comm = _new_communicator(flagcx_module, device_type)
        result = comm._current_stream()
        assert result is stream
        assert stub.current_stream_calls == [comm.device]

    def test_amd_source_uses_cuda_stream(self, flagcx_module, monkeypatch):
        """The _flagcx_amd_source branch prefers torch.cuda.current_stream."""
        stream = object()
        stub = _RecordingTorchDeviceFn(stream=stream)
        monkeypatch.setattr(torch, "cuda", stub, raising=False)
        monkeypatch.setattr(flagcx_module, "_flagcx_amd_source", True)
        try:
            comm = _new_communicator(flagcx_module, "cuda")
            assert comm._current_stream() is stream
        finally:
            monkeypatch.setattr(flagcx_module, "_flagcx_amd_source", False)

    def test_cuda_without_amd_source_uses_vllm_stream(self, flagcx_module, monkeypatch):
        """Plain cuda defers to the vllm helper — the stream cache may still
        point at the default stream (the AMD caveat's inverse)."""
        vllm_stream = object()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: vllm_stream)
        comm = _new_communicator(flagcx_module, "cuda")
        assert comm._current_stream() is vllm_stream

    def test_default_uses_vllm_current_stream(self, flagcx_module, monkeypatch):
        """Any other device defers to the vllm helper captured at import."""
        vllm_stream = object()
        monkeypatch.setattr(flagcx_module, "current_stream", lambda: vllm_stream)
        comm = _new_communicator(flagcx_module, "ptpu")
        assert comm._current_stream() is vllm_stream


class TestCopyFlagcxStream:
    def test_npu_stream_exposes_cuda_stream_field(self, flagcx_module, monkeypatch):
        """NPU streams are rewrapped exposing .cuda_stream (wrapper quirk)."""
        stream = SimpleNamespace(npu_stream=4321)
        native, _ = _make_native(monkeypatch, flagcx_module)
        comm = _new_communicator(flagcx_module, "npu")
        comm.flagcx = native
        comm._copy_flagcx_stream(stream)
        copied = native.adaptor_stream_copy.call_args[0][0]
        assert copied.cuda_stream == 4321

    def test_gcu_stream_exposes_cuda_stream_field(self, flagcx_module, monkeypatch):
        """GCU streams likewise map gcu_stream onto the wrapper field."""
        stream = SimpleNamespace(gcu_stream=8765)
        native, _ = _make_native(monkeypatch, flagcx_module)
        comm = _new_communicator(flagcx_module, "gcu")
        comm.flagcx = native
        comm._copy_flagcx_stream(stream)
        copied = native.adaptor_stream_copy.call_args[0][0]
        assert copied.cuda_stream == 8765

    def test_other_devices_pass_stream_through(self, flagcx_module, monkeypatch):
        """Non-remapped devices hand the stream object to the wrapper."""
        stream = SimpleNamespace()
        native, _ = _make_native(monkeypatch, flagcx_module)
        comm = _new_communicator(flagcx_module, "cuda")
        comm.flagcx = native
        comm._copy_flagcx_stream(stream)
        assert native.adaptor_stream_copy.call_args[0][0] is stream


# ---------------------------------------------------------------------------
# all_reduce: guards and stream submission
# ---------------------------------------------------------------------------


class TestAllReduceGuards:
    def _armed(self, flagcx_module, monkeypatch, device_type="cpu"):
        native, _ = _make_native(monkeypatch, flagcx_module)
        _arm_ctypes_bindings(monkeypatch, flagcx_module)
        comm = _new_communicator(flagcx_module, device_type)
        comm.flagcx = native
        comm.disabled = False
        return comm, native

    def test_disabled_returns_none(self, flagcx_module, monkeypatch):
        comm, native = self._armed(flagcx_module, monkeypatch)
        comm.disabled = True
        assert comm.all_reduce(torch.ones(2)) is None
        native.adaptor_stream_copy.assert_not_called()

    def test_trace_tensor_returns_empty_like(self, flagcx_module, monkeypatch):
        comm, native = self._armed(flagcx_module, monkeypatch)
        meta = torch.ones(2, device="meta")
        result = comm.all_reduce(meta)
        assert result.shape == meta.shape
        assert result.device.type == "meta"
        native.adaptor_stream_copy.assert_not_called()

    def test_trace_output_tensor_skips_native(self, flagcx_module, monkeypatch):
        comm, native = self._armed(flagcx_module, monkeypatch)
        out = torch.empty(2, device="meta")
        result = comm.all_reduce(torch.ones(2), out_tensor=out)
        # Tracing returns a fresh allocation shaped like the input, not the
        # meta out buffer (its data_ptr must never reach the C library).
        assert result is not out
        assert result.shape == out.shape
        native.adaptor_stream_copy.assert_not_called()

    def test_wrong_device_asserts(self, flagcx_module, monkeypatch):
        """A real tensor whose device differs from the communicator's raises
        the illegal-memory-access guard."""
        comm, native = self._armed(flagcx_module, monkeypatch)
        comm.device = SimpleNamespace(type="npu")
        tensor = torch.ones(2)  # real CPU tensor: not a trace tensor
        with pytest.raises(AssertionError, match="input tensor is on"):
            comm.all_reduce(tensor)

    def test_all_reduce_on_stream_submits(self, flagcx_module, monkeypatch):
        """A dedicated comm stream receives the submission, not the caller."""
        comm, native = self._armed(flagcx_module, monkeypatch)
        stream = SimpleNamespace()
        monkeypatch.setattr(comm, "_current_stream", lambda: stream)
        submitted = []
        comm._all_reduce_stream = SimpleNamespace(
            submit=lambda fn, *args: submitted.append((fn, args))
        )
        tensor = torch.ones(4)
        result = comm.all_reduce(tensor)
        assert result is not tensor
        assert result.shape == tensor.shape
        assert len(submitted) == 1
        fn, args = submitted[0]
        assert fn == comm._all_reduce_on_stream
        assert args[0] is tensor
        assert args[2] == ReduceOp.SUM
        native.flagcxAllReduce.assert_not_called()

    def test_all_reduce_on_stream_executes(self, flagcx_module, monkeypatch):
        """Without a comm stream the reduction runs inline on the stream."""
        comm, native = self._armed(flagcx_module, monkeypatch)
        stream = object()
        monkeypatch.setattr(comm, "_current_stream", lambda: stream)
        tensor = torch.ones(4)
        out = comm.all_reduce(tensor)
        assert out.shape == tensor.shape
        native.flagcxAllReduce.assert_called_once()
        native.adaptor_stream_free.assert_called_once_with("flagcx-stream")

    def test_all_reduce_passes_explicit_stream(self, flagcx_module, monkeypatch):
        """An explicit stream argument skips _current_stream entirely."""
        comm, native = self._armed(flagcx_module, monkeypatch)
        stream = object()
        calls = []
        monkeypatch.setattr(
            comm, "_current_stream", lambda: calls.append("resolved") or stream
        )
        explicit = object()
        comm.all_reduce(torch.ones(4), stream=explicit)
        native.adaptor_stream_copy.assert_called_once_with(explicit)
        assert calls == []

    def test_all_reduce_uses_out_tensor_storage(self, flagcx_module, monkeypatch):
        """The provided out tensor's data pointer is handed to the kernel."""
        comm, native = self._armed(flagcx_module, monkeypatch)
        stream = object()
        monkeypatch.setattr(comm, "_current_stream", lambda: stream)
        tensor = torch.ones(4)
        out = torch.zeros(4)
        returned = comm.all_reduce(tensor, out_tensor=out)
        assert returned is out
        args = native.flagcxAllReduce.call_args[0]
        assert args[0] == tensor.data_ptr()
        assert args[1] == out.data_ptr()
        assert args[2] == 4
        assert args[3] is tensor.dtype
        assert args[4] == ReduceOp.SUM
        assert args[5] is comm.comm


# ---------------------------------------------------------------------------
# destroy(): txda abort lifecycle
# ---------------------------------------------------------------------------


class TestDestroyLifecycle:
    def _txda_comm(self, flagcx_module, monkeypatch):
        native, library = _make_native(monkeypatch, flagcx_module)
        comm = _new_communicator(flagcx_module, "txda")
        comm.flagcx = library
        comm.comm = object()
        abort_mock = Mock()
        library.lib["flagcxCommAbort"] = abort_mock
        monkeypatch.setattr(flagcx_module, "flagcxComm_t", "comm-type")
        # The abort body enters torch.txda.device — a namespace absent on
        # CPU builds. Install a recording stand-in so the native abort runs.
        txda_stub = _RecordingTorchDeviceFn()
        monkeypatch.setattr(torch, "txda", txda_stub, raising=False)
        return comm, library, abort_mock

    def test_non_txda_device_is_noop(self, flagcx_module, monkeypatch):
        comm, library, abort_mock = self._txda_comm(flagcx_module, monkeypatch)
        comm.device = SimpleNamespace(type="cpu")
        comm.destroy()
        assert comm.available is True
        assert comm._destroy_started is False
        library.FLAGCX_CHECK.assert_not_called()

    def test_txda_abort_runs_in_thread(self, flagcx_module, monkeypatch):
        comm, library, abort_mock = self._txda_comm(flagcx_module, monkeypatch)
        comm_handle = comm.comm
        comm.destroy()
        assert comm._destroy_started is True
        assert comm.available is False
        assert comm.disabled is True
        assert comm.comm is None
        assert comm._destroy_thread is not None
        comm._destroy_thread.join(timeout=5)
        library.FLAGCX_CHECK.assert_called_once()
        # The native abort was invoked with the captured comm handle.
        abort_mock.assert_called_once_with(comm_handle)
        # argtypes/restype were configured on the native abort prototype
        assert abort_mock.argtypes == ["comm-type"]
        assert abort_mock.restype is flagcx_module.ctypes.c_int

    def test_destroy_twice_runs_abort_once(self, flagcx_module, monkeypatch):
        comm, library, abort_mock = self._txda_comm(flagcx_module, monkeypatch)
        comm.destroy()
        first_thread = comm._destroy_thread
        comm.destroy()  # second call: memoized, no new thread
        assert comm._destroy_thread is first_thread
        first_thread.join(timeout=5)
        assert library.FLAGCX_CHECK.call_count == 1

    def test_destroy_with_none_comm_is_noop(self, flagcx_module, monkeypatch):
        comm, library, abort_mock = self._txda_comm(flagcx_module, monkeypatch)
        comm.comm = None
        comm.destroy()
        assert comm._destroy_thread is None
        library.FLAGCX_CHECK.assert_not_called()

    def test_thread_start_failure_logs(self, flagcx_module, monkeypatch, caplog):
        comm, library, abort_mock = self._txda_comm(flagcx_module, monkeypatch)
        original_thread = flagcx_module.threading.Thread

        class _FailingThread(original_thread):
            def start(self):
                raise RuntimeError("cannot spawn")

        monkeypatch.setattr(flagcx_module.threading, "Thread", _FailingThread)
        with caplog.at_level("ERROR"):
            comm.destroy()  # must not raise
        assert any("cleanup is incomplete" in r.message for r in caplog.records)
        assert comm._destroy_started is True

    def test_abort_exception_logged_not_raised(
        self, flagcx_module, monkeypatch, caplog
    ):
        comm, library, abort_mock = self._txda_comm(flagcx_module, monkeypatch)

        def check(value):
            raise ValueError("abort failed")

        library.FLAGCX_CHECK = check
        with caplog.at_level("ERROR"):
            comm.destroy()  # must not raise
        comm._destroy_thread.join(timeout=5)
        assert any("abort failed" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# group_start / group_end dispatch
# ---------------------------------------------------------------------------


class TestGroupStartEnd:
    @pytest.mark.parametrize(
        ("device_type", "amd_source", "legacy", "expects_comm"),
        [
            ("npu", False, False, True),  # npu device → comm arg
            ("npu", False, True, True),  # npu still wins
            ("cuda", True, False, True),  # amd source → comm arg
            ("cuda", True, True, True),  # amd source still wins
            ("cuda", False, True, False),  # legacy API → bare call
            ("cuda", False, False, True),  # modern API → comm arg
        ],
    )
    def test_dispatch_variants(
        self, flagcx_module, monkeypatch, device_type, amd_source, legacy, expects_comm
    ):
        """group_start/group_end pass self.comm exactly on the new-API paths.

        The modern-API predicate is ``not _legacy_unique_id_api`` — a modern
        wrapper (legacy=False) or any npu/amd-source deployment routes the
        comm handle through; only the legacy wrapper without npu/amd calls
        the bare entry points.
        """
        native, _ = _make_native(monkeypatch, flagcx_module)
        comm = _new_communicator(flagcx_module, device_type)
        comm.flagcx = native
        comm.comm = object()
        comm._legacy_unique_id_api = legacy
        monkeypatch.setattr(flagcx_module, "_flagcx_amd_source", amd_source)
        try:
            comm.group_start()
            comm.group_end()
        finally:
            monkeypatch.setattr(flagcx_module, "_flagcx_amd_source", False)
        if expects_comm:
            native.flagcxGroupStart.assert_called_once_with(comm.comm)
            native.flagcxGroupEnd.assert_called_once_with(comm.comm)
        else:
            native.flagcxGroupStart.assert_called_once_with()
            native.flagcxGroupEnd.assert_called_once_with()
