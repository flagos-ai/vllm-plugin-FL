# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: CUDA FlagCX communicator bridge.

``vllm_fl/distributed/cuda_flagcx_communicator.py`` (20 missing) and
``nvidia_communicator.py`` (2 missing): the CUDA-identity bridge
disabling every secondary communication stack so FlagCX stays the sole
owner, and the NVIDIA subclass preserving the class path.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.supplementary]

cuda_fcx = pytest.importorskip("vllm_fl.distributed.cuda_flagcx_communicator")

import vllm_fl.distributed.cuda_flagcx_communicator as cfc

_DISABLED_STACKS = (
    "use_custom_allreduce",
    "use_torch_symm_mem",
    "use_flashinfer_allreduce",
    "use_flashinfer_pcie_ipc_allreduce",
    "use_aiter_allreduce",
)

_NULL_COMMS = (
    "pynccl_comm",
    "ca_comm",
    "qr_comm",
    "symm_mem_comm",
    "fi_ar_comm",
    "fi_pcie_ipc_ar_comm",
    "aiter_ar_comm",
)


class TestCudaFlagcxCommunicatorBridgeStage4:
    def test_cuda_identity_and_disabled_stacks(self):
        from vllm.distributed.device_communicators.cuda_communicator import (
            CudaCommunicator,
        )

        assert issubclass(cfc.CudaFlagcxCommunicatorFL, CudaCommunicator)
        # instantiate through the MRO with the CommunicatorFL base
        # doubled: constructing the real DeviceCommunicatorBase chain
        # requires an initialized process group, so drive __init__ on a
        # bare instance with the super-constructor stubbed
        instance = object.__new__(cfc.CudaFlagcxCommunicatorFL)

        saved_init = cfc.CommunicatorFL.__init__
        cfc.CommunicatorFL.__init__ = lambda self, **kw: None
        try:
            instance.__init__(
                cpu_group=Mock(),
                device=None,
                device_group=None,
                unique_name="",
                global_ranks=None,
                global_world_size=None,
                tcp_store_group=None,
                use_all2all=False,
            )
        finally:
            cfc.CommunicatorFL.__init__ = saved_init

        for attr in _DISABLED_STACKS:
            assert getattr(instance, attr) is False, attr
        for attr in _NULL_COMMS:
            assert getattr(instance, attr) is None, attr


class TestNvidiaCommunicatorStage4:
    def test_subclass_preserves_class_path(self):
        import vllm_fl.distributed.nvidia_communicator as nv

        assert issubclass(nv.NvidiaCommunicatorFL, cfc.CudaFlagcxCommunicatorFL)
