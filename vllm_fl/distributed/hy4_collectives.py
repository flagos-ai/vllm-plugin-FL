# SPDX-License-Identifier: Apache-2.0
"""Opt-in HY4 collectives on MetaX, scoped to the model's TP communicator."""

import ctypes
import os
from threading import Lock

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.parallel_state import get_tp_group, in_the_same_node_as
from vllm.logger import init_logger

from vllm_fl.models.hy4.compact915 import compact915_enabled

logger = init_logger(__name__)


class _FlagCXAllGather:
    def __init__(self, api, library, comm, device):
        self.api = api
        self.library = library
        self.comm = comm
        self.device = device
        self._streams = {}
        self._lock = Lock()

    @classmethod
    def create(cls, cpu_group, device_group, device, world_size):
        if world_size != 8 or dist.get_backend(cpu_group) != dist.Backend.GLOO:
            return None
        ranks = dist.get_process_group_ranks(cpu_group)
        if ranks != dist.get_process_group_ranks(device_group):
            return None

        api = library = uid_type = None
        # Respect the existing FlagCX configuration. Only UniRunner P2pAG has
        # been qualified for this path, and no process-global flags are changed.
        if (
            os.environ.get("FLAGCX_USE_HETERO_COMM") == "1"
            and os.environ.get("FLAGCX_UNIRUNNER_ALGO") == "8"
        ):
            try:
                from flagcx import api

                uid_type = api.flagcxUniqueId
                uid_size = ctypes.sizeof(uid_type)
                with torch.cuda.device(device):
                    library = api.FLAGCXLibrary()
            except (
                ImportError,
                AttributeError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                logger.warning(
                    "HY4 FlagCX TP all-gather unavailable on this rank: %s", exc
                )

        # All ranks must agree to use the second communicator before any rank
        # enters flagcxCommInitRank. In mixed installations keep MCCL everywhere.
        available = torch.tensor(
            int(library is not None), dtype=torch.int32, device="cpu"
        )
        dist.all_reduce(available, op=dist.ReduceOp.MIN, group=cpu_group)
        if not available.item() or not all(in_the_same_node_as(cpu_group)):
            return None

        rank = dist.get_rank(cpu_group)
        uid = torch.zeros(uid_size + 1, dtype=torch.uint8, device="cpu")
        with torch.cuda.device(device):
            if rank == 0:
                try:
                    identifier = bytes(library.flagcxGetUniqueId())
                    if len(identifier) != uid.numel() - 1:
                        raise ValueError("invalid FlagCX unique ID size")
                except (OSError, RuntimeError, ValueError) as exc:
                    logger.warning(
                        "HY4 FlagCX TP all-gather could not get a unique ID: %s", exc
                    )
                else:
                    uid[:-1].copy_(
                        torch.tensor(list(identifier), dtype=torch.uint8, device="cpu")
                    )
                    uid[-1] = 1
            dist.broadcast(uid, src=ranks[0], group=cpu_group)
            if not uid[-1].item():
                return None
            unique_id = uid_type.from_buffer_copy(bytes(uid[:-1].tolist()))
            comm = library.flagcxCommInitRank(world_size, unique_id, rank)
        return cls(api, library, comm, device)

    def gather(self, output, source):
        with self._lock:
            if self.comm is None:
                raise RuntimeError("HY4 FlagCX TP all-gather communicator is closed")
            stream = torch.cuda.current_stream(source.device)
            key = stream.cuda_stream
            if key not in self._streams:
                self._streams[key] = (stream, self.library.adaptor_stream_copy(stream))
            _, adapter = self._streams[key]

            # P2pAG reads each rank's buffer from peer devices. Wait for the
            # local producer before publishing it, and for completion before
            # releasing either buffer to the caller's allocator.
            stream.synchronize()
            try:
                self.library.flagcxAllGather(
                    self.api.buffer_type(source.data_ptr()),
                    self.api.buffer_type(output.data_ptr()),
                    source.numel(),
                    self.api.flagcxDataTypeEnum.from_torch(source.dtype),
                    self.comm,
                    adapter,
                )
            finally:
                stream.synchronize()

    def close(self):
        with self._lock, torch.cuda.device(self.device):
            if self.comm is None:
                return
            comm, self.comm = self.comm, None
            try:
                for stream, adapter in self._streams.values():
                    stream.synchronize()
                    self.library.adaptor_stream_free(adapter)
            finally:
                self._streams.clear()
                self.library.flagcxCommDestroy(comm)


class MetaXCudaCommunicator(CudaCommunicator):
    """Preserve vendor defaults until the HY4 model configures its TP group."""

    _hy4_collectives = False
    _flagcx_all_gather = None

    def enable_hy4_collectives(self):
        if self._hy4_collectives or self.unique_name.split(":", 1)[0] != "tp":
            return
        self._flagcx_all_gather = _FlagCXAllGather.create(
            self.cpu_group, self.device_group, self.device, self.world_size
        )
        self._hy4_collectives = True

    def _supports_hy4_tensor(self, input_):
        return (
            input_.is_cuda
            and input_.device == self.device
            and input_.dtype in (torch.bfloat16, torch.float32)
            and input_.is_contiguous()
            and input_.numel() > 0
        )

    def all_reduce(self, input_):
        pynccl = self.pynccl_comm
        if (
            self._hy4_collectives
            and pynccl is not None
            and pynccl.available
            and not pynccl.disabled
            and self._supports_hy4_tensor(input_)
        ):
            # Passing no output buffer has PyNccl allocate an out-of-place result.
            # It submits MCCL on the current stream, including during graph capture.
            return pynccl.all_reduce(
                input_, stream=torch.cuda.current_stream(input_.device)
            )
        # The MetaX parent may reduce in place. Preserve the vLLM custom
        # collective's out-of-place contract on all groups in this profile.
        if compact915_enabled():
            input_ = input_.clone()
        return super().all_reduce(input_)

    def all_gather(self, input_, dim=-1):
        gather = self._flagcx_all_gather
        if (
            gather is None
            or not -input_.ndim <= dim < input_.ndim
            or not self._supports_hy4_tensor(input_)
        ):
            return super().all_gather(input_, dim)
        with torch.cuda.device(input_.device):
            if torch.cuda.is_current_stream_capturing():
                return super().all_gather(input_, dim)
            output = torch.empty(
                (self.world_size, *input_.shape),
                device=input_.device,
                dtype=input_.dtype,
            )
            gather.gather(output, input_)
        dim %= input_.ndim
        return output.movedim(0, dim).flatten(dim, dim + 1)

    def destroy(self):
        gather = self._flagcx_all_gather
        self._flagcx_all_gather = None
        self._hy4_collectives = False
        try:
            if gather is not None:
                gather.close()
        finally:
            super().destroy()


def gather_hy4_streams(tp, output, shard):
    """Gather PP1's independent receive shard into the fixed TP8 graph input."""
    comm = tp.device_communicator
    if (
        isinstance(comm, MetaXCudaCommunicator)
        and comm._hy4_collectives
        and comm._flagcx_all_gather is not None
    ):
        if comm.device_group is not tp.device_group:
            raise RuntimeError("HY4 PP gather must use the local TP communicator")
        comm._flagcx_all_gather.gather(output, shard)
    else:
        # The PP group joins hosts. Only the local TP group owns these shards.
        dist.all_gather_into_tensor(output.view(-1), shard, group=tp.device_group)


def configure_hy4_collectives(vllm_config):
    """Configure the TP group at model initialization, before graph capture."""
    if compact915_enabled(vllm_config):
        communicator = get_tp_group().device_communicator
        if isinstance(communicator, MetaXCudaCommunicator):
            communicator.enable_hy4_collectives()
