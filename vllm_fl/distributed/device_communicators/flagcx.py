# Copyright (c) 2025 BAAI. All rights reserved.
# Adapted from https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/distributed/device_communicators/pynccl.py
# Below is the original copyright:
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import importlib.util
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup, ReduceOp

from vllm.distributed.utils import StatelessProcessGroup
from vllm.logger import init_logger
from vllm.utils.torch_utils import current_stream

from vllm_fl.utils import _env_vendor_name

logger = init_logger(__name__)
_TXDA_ABORT_TIMEOUT_SECONDS = 5.0


def _load_flagcx_wheel_bindings(api_path):
    """Load the wheel's C API without running its Torch backend initializer."""
    name = f"{__name__}._wheel_api"
    spec = importlib.util.spec_from_file_location(name, api_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load FlagCX API from {api_path}")
    api = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    # Dataclasses resolve annotations through their defining module.
    sys.modules[name] = api
    try:
        spec.loader.exec_module(api)
        try:
            return (
                api.FLAGCXLibrary,
                api.buffer_type,
                api.flagcxComm_t,
                api.flagcxDataTypeEnum,
                api.flagcxUniqueId,
                api.flagcxRedOpTypeEnum,
            )
        except AttributeError as exc:
            raise ImportError(f"Incomplete FlagCX API at {api_path}") from exc
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise


def _load_amd_flagcx_api(api_path: Path):
    """Load the pinned source API without initializing the Torch ProcessGroup."""
    name = f"{__name__}._amd_api"
    spec = importlib.util.spec_from_file_location(name, api_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load FlagCX API from {api_path}")
    api = importlib.util.module_from_spec(spec)
    # The wrapper's dataclasses resolve their defining module by name.
    sys.modules[name] = api
    try:
        spec.loader.exec_module(api)
    except BaseException:
        del sys.modules[name]
        raise
    return api


def _is_kunlunxin() -> bool:
    vendor = _env_vendor_name()
    if vendor:
        return vendor == "kunlunxin"
    try:
        from vllm.platforms import current_platform
    except ImportError:
        return False
    return getattr(current_platform, "vendor_name", None) == "kunlunxin"


def _load_kunlunxin_flagcx_api(flagcx_path):
    if flagcx_path:
        if os.path.isdir(flagcx_path):
            sys.path.append(flagcx_path)
        try:
            from plugin.interservice import flagcx_wrapper
        except ImportError:
            pass
        else:
            return flagcx_wrapper

    from flagcx import api

    return api


_flagcx_path = os.getenv("FLAGCX_PATH")
_flagcx_root = Path(_flagcx_path) if _flagcx_path else None
_flagcx_wheel_library = None
_flagcx_amd_source = False
if _flagcx_path and torch.version.hip:
    from vllm.platforms import current_platform

    _flagcx_amd_source = getattr(current_platform, "vendor_name", None) == "amd"

_flagcx_kunlunxin = not _flagcx_amd_source and _is_kunlunxin()
_flagcx_packaged_library = False
_flagcx_import_error = None
try:
    if _flagcx_amd_source or _flagcx_kunlunxin:
        if _flagcx_amd_source:
            _api_path = Path(_flagcx_path) / "src" / "flagcx" / "api.py"
            _api = _load_amd_flagcx_api(_api_path)
        else:
            _api = _load_kunlunxin_flagcx_api(_flagcx_path)
            _flagcx_packaged_library = _api.__name__ == "flagcx.api"
        FLAGCXLibrary = _api.FLAGCXLibrary
        buffer_type = _api.buffer_type
        flagcxComm_t = _api.flagcxComm_t
        flagcxDataTypeEnum = _api.flagcxDataTypeEnum
        flagcxUniqueId = _api.flagcxUniqueId
        flagcxRedOpTypeEnum = _api.flagcxRedOpTypeEnum
    elif (
        _flagcx_root is not None
        and (_flagcx_root / "api.py").is_file()
        and (_flagcx_root / "lib" / "libflagcx.so").is_file()
    ):
        (
            FLAGCXLibrary,
            buffer_type,
            flagcxComm_t,
            flagcxDataTypeEnum,
            flagcxUniqueId,
            flagcxRedOpTypeEnum,
        ) = _load_flagcx_wheel_bindings(_flagcx_root / "api.py")
        _flagcx_wheel_library = str((_flagcx_root / "lib" / "libflagcx.so").absolute())
    else:
        if _flagcx_path and os.path.isdir(_flagcx_path):
            sys.path.append(_flagcx_path)
        try:
            from plugin.interservice.flagcx_wrapper import (
                FLAGCXLibrary,
                buffer_type,
                flagcxComm_t,
                flagcxDataTypeEnum,
                flagcxRedOpTypeEnum,
                flagcxUniqueId,
            )
        except ImportError:
            from vllm.platforms import current_platform

            if current_platform.device_type != "ptpu":
                raise
            from flagcx.api import (
                FLAGCXLibrary,
                buffer_type,
                flagcxComm_t,
                flagcxDataTypeEnum,
                flagcxRedOpTypeEnum,
                flagcxUniqueId,
            )

            _flagcx_packaged_library = True
    _flagcx_available = True
except (ImportError, OSError, AttributeError) as exc:
    if (
        not _flagcx_amd_source
        and not _flagcx_kunlunxin
        and not isinstance(exc, ImportError)
    ):
        raise
    _flagcx_available = False
    _flagcx_import_error = exc
    FLAGCXLibrary = None
    buffer_type = None
    flagcxComm_t = None
    flagcxDataTypeEnum = None
    flagcxUniqueId = None
    flagcxRedOpTypeEnum = None

_FAKE_TENSOR_CLS = ()
try:  # FakeTensor lives in torch._subclasses; keep the import optional.
    from torch._subclasses.fake_tensor import FakeTensor as _FakeTensor

    _FAKE_TENSOR_CLS = (_FakeTensor,)
except Exception:  # pragma: no cover - very old torch
    _FAKE_TENSOR_CLS = ()


def is_trace_tensor(tensor) -> bool:
    """True if `tensor` has no real device storage (fake/meta during tracing).

    The FlagCX entry points below hand `tensor.data_ptr()` to the C library.
    Under `torch.compile` tracing the tensors are FakeTensors whose data_ptr()
    is a placeholder: launching a collective on it faults asynchronously and
    leaves a sticky device error that only surfaces at the next synchronize
    (observed as cudaErrorIllegalAddress / kl3ChannelCheckErrors several
    seconds later, at the first real request).
    """
    if tensor is None or not isinstance(tensor, torch.Tensor):
        return False
    if tensor.is_meta:
        return True
    return isinstance(tensor, _FAKE_TENSOR_CLS)


class PyFlagcxCommunicator:
    def __init__(
        self,
        group: ProcessGroup | StatelessProcessGroup,
        device: str | torch.device,
        library_path: str | None = None,
    ):
        """
        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the PyNcclCommunicator to. If None,
                it will be bound to f"cuda:{local_rank}".
            library_path: the path to the NCCL library. If None, it will
                use the default library path.
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device.
        """
        self.comm = None
        self._all_reduce_stream = None
        self._destroy_lock = threading.Lock()
        self._destroy_started = False
        self._destroy_thread = None

        if not isinstance(group, StatelessProcessGroup):
            assert dist.is_initialized()
            ### TODO(lms)
            assert dist.get_backend(group) != dist.Backend.NCCL, (
                "PyNcclCommunicator should be attached to a non-NCCL group.")
            # note: this rank is the rank in the group
            self.rank = dist.get_rank(group)
            self.world_size = dist.get_world_size(group)
        else:
            self.rank = group.rank
            self.world_size = group.world_size

        self.group = group

        # if world_size == 1, no need to create communicator
        if self.world_size == 1:
            self.available = False
            self.disabled = True
            return
        try:
            if FLAGCXLibrary is None:
                raise ImportError(
                    "FlagCX Python bindings are unavailable"
                ) from _flagcx_import_error
            if library_path is None and not _flagcx_packaged_library:
                library_path = _flagcx_wheel_library
                if library_path is None:
                    flagcx_path = os.getenv("FLAGCX_PATH")
                    library_path = os.path.join(flagcx_path, "build/lib/libflagcx.so")
            self.flagcx = FLAGCXLibrary(library_path)
        except Exception as exc:
            # disable because of missing NCCL library
            # e.g. in a non-GPU environment
            self.init_error = exc
            self.available = False
            self.disabled = True
            return

        self.available = True
        self.disabled = False

        self._legacy_unique_id_api = (
            hasattr(self.flagcx, "handler")
            and not hasattr(self.flagcx, "devHandle")
        )

        if self.rank == 0:
            # get the unique id from NCCL
            if self._legacy_unique_id_api:
                self.unique_id = self.flagcx.flagcxGetUniqueId().contents
            else:
                self.unique_id = self.flagcx.flagcxGetUniqueId()
        else:
            # construct an empty unique id
            self.unique_id = flagcxUniqueId()

        if not isinstance(group, StatelessProcessGroup):
            tensor = torch.ByteTensor(list(self.unique_id.internal))
            ranks = dist.get_process_group_ranks(group)
            # arg `src` in `broadcast` is the global rank
            dist.broadcast(tensor, src=ranks[0], group=group)
            byte_list = tensor.tolist()
            for i, byte in enumerate(byte_list):
                self.unique_id.internal[i] = byte
        else:
            self.unique_id = group.broadcast_obj(self.unique_id, src=0)

        # assert isinstance(device, str)
        if isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        # nccl communicator and stream will use this device
        # `torch.cuda.device` / `torch.musa.device` are context managers that
        # change the current device to the specified one
        if self.device.type == "musa":
            device_ctx = torch.musa.device(self.device)
        elif self.device.type == "npu":
            device_ctx = torch.npu.device(self.device)
        elif self.device.type == "gcu":
            device_ctx = torch.gcu.device(self.device)
        elif self.device.type == "ptpu":
            device_ctx = torch.device(self.device)
        elif self.device.type == "txda":
            # Tsingmicro Txda NPU: use the torch.txda device context manager.
            # The torch.cuda.device fallback below has no CUDA runtime on txda.
            device_ctx = torch.txda.device(self.device)
        else:
            device_ctx = torch.cuda.device(self.device)

        with device_ctx:
            if self._legacy_unique_id_api:
                self.comm = self.flagcx.flagcxCommInitRank(
                    self.world_size, ctypes.pointer(self.unique_id), self.rank)
            else:
                self.comm = self.flagcx.flagcxCommInitRank(
                    self.world_size, self.unique_id, self.rank)

            _all_reduce_stream_factory = None
            if self.device.type == "npu" and _flagcx_wheel_library is not None:
                from vllm_fl.dispatch.backends.vendor.ascend.patches.flagcx import (
                    FlagCXAllReduceStream,
                )

                self._all_reduce_stream = FlagCXAllReduceStream(self.device)
            elif self.device.type == "txda":
                # TXDA NCCL synchronises the legacy default stream (NULL
                # handle) while preparing a collective, which spins forever.
                # Submitting on a dedicated stream keeps every collective on a
                # real handle. See .../vendor/txda/patches/flagcx.py.
                #
                # Built inside the warmup's try/except below: the stream and
                # event allocations happen after flagcxCommInitRank returned a
                # live handle, so a failure here must reach the same cleanup.
                from vllm_fl.dispatch.backends.vendor.txda.patches.flagcx import (
                    TXDAFlagCXAllReduceStream,
                )

                _all_reduce_stream_factory = TXDAFlagCXAllReduceStream

            try:
                if _all_reduce_stream_factory is not None:
                    self._all_reduce_stream = _all_reduce_stream_factory(
                        self.device
                    )
                stream = self._current_stream()
                # A small all_reduce warms up the selected submission path.
                data = torch.zeros(1, device=device)
                # Keep the new output allocation alive through synchronization.
                warmup_output = self.all_reduce(data)
                stream.synchronize()
                del data, warmup_output
            except Exception:
                # A returned native handle still needs cleanup if warmup fails.
                # Other vendors retain their existing initialization behavior.
                if self.device.type == "txda":
                    self.destroy()
                raise

    def destroy(self):
        """Stop a TXDA communicator without waiting indefinitely for peers.

        The caller must stop issuing collectives first. This is deliberately
        explicit, not a Python finalizer: ranks may tear down in any order.
        FlagCX Abort releases the underlying TCCL communicator, but the current
        vendor implementation does not free all FlagCX host bookkeeping.
        """
        if getattr(getattr(self, "device", None), "type", None) != "txda":
            return

        with self._destroy_lock:
            if self._destroy_started or self.comm is None:
                return
            self._destroy_started = True
            self.available = False
            self.disabled = True
            library, comm, device = self.flagcx, self.comm, self.device
            self.comm = None

            def abort():
                # Keep the wrapper, CDLL and handle alive even after the caller
                # drops this communicator or the bounded join times out.
                try:
                    # The shipped wrapper exposes Destroy but not Abort. CDLL
                    # indexing creates a separate function object, so binding
                    # its prototype does not mutate a shared cached function.
                    native_abort = library.lib["flagcxCommAbort"]
                    native_abort.argtypes = [flagcxComm_t]
                    native_abort.restype = ctypes.c_int
                    with torch.txda.device(device):
                        library.FLAGCX_CHECK(native_abort(comm))
                except Exception:
                    logger.exception(
                        "TXDA FlagCX communicator abort failed on %s; "
                        "cleanup is incomplete",
                        device,
                    )

            # Like upstream PyNccl, let main-thread teardown continue if native
            # cleanup waits on peers or retained graphs. Never follow Abort with
            # Destroy: the underlying TCCL handle may already have been freed.
            thread = threading.Thread(
                target=abort, name="txda-flagcx-abort", daemon=True
            )
            self._destroy_thread = thread
            try:
                thread.start()
            except Exception:
                logger.exception(
                    "Could not start TXDA FlagCX communicator abort on %s; "
                    "cleanup is incomplete",
                    device,
                )
                return

        thread.join(timeout=_TXDA_ABORT_TIMEOUT_SECONDS)
        if thread.is_alive():
            logger.warning(
                "TXDA FlagCX communicator abort on %s did not finish within "
                "%.1f seconds; cleanup is incomplete and continues in a daemon "
                "thread. Do not reinitialize this communicator in this process",
                device,
                _TXDA_ABORT_TIMEOUT_SECONDS,
            )

    def _current_stream(self):
        if self.device.type == "npu":
            return torch.npu.current_stream(self.device)
        if self.device.type == "gcu":
            return torch.gcu.current_stream(self.device)
        if self.device.type == "txda":
            # The upstream helper may cache the default stream while TXDA
            # graph preparation selects a side stream for model execution.
            return torch.txda.current_stream(self.device)
        if _flagcx_amd_source:
            # The vLLM stream cache may still point at the default stream.
            return torch.cuda.current_stream(self.device)
        return current_stream()

    def _copy_flagcx_stream(self, stream):
        if self.device.type == "npu":
            # FlagCX v0.13.0's wrapper reads cuda_stream even for NPU streams.
            stream = SimpleNamespace(cuda_stream=stream.npu_stream)
        elif self.device.type == "gcu":
            stream = SimpleNamespace(cuda_stream=stream.gcu_stream)
        return self.flagcx.adaptor_stream_copy(stream)

    def all_reduce(self,
                   in_tensor: torch.Tensor,
                   out_tensor: torch.Tensor = None,
                   op: ReduceOp = ReduceOp.SUM,
                   stream=None) -> torch.Tensor:
        if self.disabled:
            return None
        if is_trace_tensor(in_tensor) or is_trace_tensor(out_tensor):
            # torch.compile tracing: no real storage to hand to FlagCX.
            return torch.empty_like(in_tensor)

        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert in_tensor.device == self.device, (
            f"this flagcx communicator is created to work on {self.device}, "
            f"but the input tensor is on {in_tensor.device}")

        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)

        if stream is None:
            stream = self._current_stream()
        comm_stream = getattr(self, "_all_reduce_stream", None)
        if comm_stream is None:
            self._all_reduce_on_stream(in_tensor, out_tensor, op, stream)
        else:
            comm_stream.submit(
                self._all_reduce_on_stream, in_tensor, out_tensor, op, stream
            )
        return out_tensor

    def _all_reduce_on_stream(self, in_tensor, out_tensor, op, stream):
        flagcx_stream = self._copy_flagcx_stream(stream)
        try:
            self.flagcx.flagcxAllReduce(
                buffer_type(in_tensor.data_ptr()),
                buffer_type(out_tensor.data_ptr()),
                in_tensor.numel(),
                flagcxDataTypeEnum.from_torch(in_tensor.dtype),
                flagcxRedOpTypeEnum.from_torch(op),
                self.comm,
                flagcx_stream,
            )
        finally:
            self.flagcx.adaptor_stream_free(flagcx_stream)

    def all_gather(self,
                   output_tensor: torch.Tensor,
                   input_tensor: torch.Tensor,
                   stream=None):
        if self.disabled:
            return
        if is_trace_tensor(input_tensor) or is_trace_tensor(output_tensor):
            # torch.compile tracing: no real storage to hand to FlagCX.
            return

        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}")
        if stream is None:
            stream = self._current_stream()
        flagcx_stream = self._copy_flagcx_stream(stream)
        self.flagcx.flagcxAllGather(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()), input_tensor.numel(),
            flagcxDataTypeEnum.from_torch(input_tensor.dtype), self.comm,
            flagcx_stream)
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def all_gatherv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        stream=None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}")
        if stream is None:
            stream = self._current_stream()
        if is_trace_tensor(input_tensor) or is_trace_tensor(output_tensor):
            # torch.compile tracing: no real storage to hand to FlagCX.
            return
        assert output_tensor.shape[0] == sum(sizes)
        if self.device.type == "npu":
            assert input_tensor.shape[0] == sizes[self.rank]
        split_offset = 0
        flagcx_stream = self._copy_flagcx_stream(stream)
        self.group_start()
        for root, split_size in enumerate(sizes):
            dst_slice = output_tensor[split_offset:split_offset + split_size]
            self.flagcx.flagcxBroadcast(
                buffer_type(input_tensor.data_ptr()),
                buffer_type(dst_slice.data_ptr()),
                dst_slice.numel(),
                flagcxDataTypeEnum.from_torch(input_tensor.dtype),
                root,
                self.comm,
                flagcx_stream,
            )
            split_offset += split_size
        self.group_end()
        if self.device.type == "npu":
            # FlagCX v0.13's Ascend broadcast copies only `count` bytes to the
            # root's distinct receive buffer, so fill its own slice here.
            own_offset = sum(sizes[:self.rank])
            with torch.npu.stream(stream):
                output_tensor[own_offset:own_offset + sizes[self.rank]].copy_(
                    input_tensor)
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def reduce_scatter(self,
                       output_tensor: torch.Tensor,
                       input_tensor: torch.Tensor,
                       op: ReduceOp = ReduceOp.SUM,
                       stream=None):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}")
        if stream is None:
            stream = self._current_stream()
        if is_trace_tensor(input_tensor) or is_trace_tensor(output_tensor):
            # torch.compile tracing: no real storage to hand to FlagCX.
            return
        flagcx_stream = self._copy_flagcx_stream(stream)
        self.flagcx.flagcxReduceScatter(
            buffer_type(input_tensor.data_ptr()),
            buffer_type(output_tensor.data_ptr()), output_tensor.numel(),
            flagcxDataTypeEnum.from_torch(input_tensor.dtype),
            flagcxRedOpTypeEnum.from_torch(op), self.comm,
            flagcx_stream)
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def reduce_scatterv(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        sizes: list[int],
        op: ReduceOp = ReduceOp.SUM,
        stream=None,
    ):
        if self.disabled:
            return
        # nccl communicator created on a specific device
        # will only work on tensors on the same device
        # otherwise it will cause "illegal memory access"
        assert input_tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {input_tensor.device}")
        if stream is None:
            stream = self._current_stream()

        if is_trace_tensor(input_tensor) or is_trace_tensor(output_tensor):
            # torch.compile tracing: no real storage to hand to FlagCX.
            return
        split_offset = 0
        flagcx_stream = self._copy_flagcx_stream(stream)
        self.group_start()
        for root, split_size in enumerate(sizes):
            chunk = input_tensor[split_offset:split_offset + split_size, ...]
            self.flagcx.flagcxReduce(
                buffer_type(chunk.data_ptr()),
                buffer_type(output_tensor.data_ptr()), chunk.numel(),
                flagcxDataTypeEnum.from_torch(input_tensor.dtype),
                flagcxRedOpTypeEnum.from_torch(op), root, self.comm,
                flagcx_stream)
            split_offset += split_size
        self.group_end()
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def send(self, tensor: torch.Tensor, dst: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}")
        if stream is None:
            stream = self._current_stream()
        if is_trace_tensor(tensor):
            # torch.compile tracing: no real storage to hand to FlagCX.
            return
        flagcx_stream = self._copy_flagcx_stream(stream)
        self.flagcx.flagcxSend(buffer_type(tensor.data_ptr()), tensor.numel(),
                           flagcxDataTypeEnum.from_torch(tensor.dtype), dst,
                           self.comm, flagcx_stream)
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def recv(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}")
        if stream is None:
            stream = self._current_stream()
        if is_trace_tensor(tensor):
            # torch.compile tracing: no real storage to hand to FlagCX.
            return
        flagcx_stream = self._copy_flagcx_stream(stream)
        self.flagcx.flagcxRecv(buffer_type(tensor.data_ptr()), tensor.numel(),
                           flagcxDataTypeEnum.from_torch(tensor.dtype), src,
                           self.comm, flagcx_stream)
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def broadcast(self, tensor: torch.Tensor, src: int, stream=None):
        if self.disabled:
            return
        assert tensor.device == self.device, (
            f"this nccl communicator is created to work on {self.device}, "
            f"but the input tensor is on {tensor.device}")
        if stream is None:
            stream = self._current_stream()
        if is_trace_tensor(tensor):
            # torch.compile tracing: no real storage to hand to FlagCX.
            return
        if src == self.rank:
            sendbuff = buffer_type(tensor.data_ptr())
            # NCCL requires the sender also to have a receive buffer
            recvbuff = buffer_type(tensor.data_ptr())
        else:
            sendbuff = buffer_type()
            recvbuff = buffer_type(tensor.data_ptr())
        flagcx_stream = self._copy_flagcx_stream(stream)
        self.flagcx.flagcxBroadcast(sendbuff, recvbuff, tensor.numel(),
                                flagcxDataTypeEnum.from_torch(tensor.dtype), src,
                                self.comm, flagcx_stream)
        self.flagcx.adaptor_stream_free(flagcx_stream)

    def group_start(self):
        if (
            self.device.type == "npu"
            or _flagcx_amd_source
            or not getattr(self, "_legacy_unique_id_api", True)
        ):
            self.flagcx.flagcxGroupStart(self.comm)
        else:
            self.flagcx.flagcxGroupStart()

    def group_end(self):
        if (
            self.device.type == "npu"
            or _flagcx_amd_source
            or not getattr(self, "_legacy_unique_id_api", True)
        ):
            self.flagcx.flagcxGroupEnd(self.comm)
        else:
            self.flagcx.flagcxGroupEnd()
