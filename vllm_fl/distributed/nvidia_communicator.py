# Copyright (c) 2026 BAAI. All rights reserved.

"""NVIDIA FlagCX communicator entry point."""

import threading

import torch

from vllm.logger import init_logger

from vllm_fl.distributed.cuda_flagcx_communicator import CudaFlagcxCommunicatorFL
from vllm_fl.distributed.device_communicators.flagcx import PyFlagcxCommunicator

logger = init_logger(__name__)


def require_flagcx_backend() -> None:
    """Fail before vLLM can substitute Gloo for the selected Torch backend."""
    if not torch.distributed.is_backend_available("flagcx"):
        raise RuntimeError("FLAGCX_PATH requires the FlagCX Torch backend on NVIDIA")


class _NvidiaFlagCX(PyFlagcxCommunicator):
    def __init__(self, group, device):
        try:
            super().__init__(group=group, device=device)
        except Exception:
            # Warmup can fail after flagcxCommInitRank returned a handle.
            if getattr(self, "comm", None) is not None:
                self.destroy()
            raise

    def destroy(self):
        with self._destroy_lock:
            if self.comm is None:
                return
            comm, self.comm = self.comm, None
            self.disabled = True
            self.available = False
        # As in vLLM 0.36 PyNcclCommunicator.destroy, live CUDA graphs can
        # hold references until later in shutdown. Do not block their owner
        # or retain the Torch process group in the cleanup thread.
        library, device = self.flagcx, self.device

        def release():
            try:
                with torch.cuda.device(device):
                    library.flagcxCommDestroy(comm)
            except Exception:
                logger.exception("FlagCX communicator cleanup failed on %s", device)

        thread = threading.Thread(target=release, name="flagcx-destroy", daemon=True)
        self._destroy_thread = thread
        thread.start()
        thread.join(timeout=5.0)
        if thread.is_alive():
            logger.warning(
                "FlagCX cleanup on %s is still waiting for peers or graphs", device
            )


class NvidiaCommunicatorFL(CudaFlagcxCommunicatorFL):
    """Own the native communicator separately from the Torch process group."""

    @staticmethod
    def _create_flagcx_communicator(group, device):
        comm = _NvidiaFlagCX(group=group, device=device)
        if comm.disabled:
            raise RuntimeError(
                "FlagCX requested on NVIDIA but failed to initialize"
            ) from comm.init_error
        return comm

    def destroy(self):
        try:
            if self.pyflagcx_comm is not None:
                self.pyflagcx_comm.destroy()
        finally:
            super().destroy()
