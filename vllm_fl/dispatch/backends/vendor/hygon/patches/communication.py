"""Hygon compatibility for vLLM's local DP launcher and process groups."""

import ctypes
import os
from functools import cache


@cache
def patch_distributed() -> None:
    from vllm.distributed import parallel_state
    from vllm.platforms import Platform, current_platform
    from vllm.v1.engine import utils

    platform_cls = type(current_platform)
    if platform_cls.device_control_env_var == Platform.device_control_env_var:
        platform_cls.device_control_env_var = (
            "HIP_VISIBLE_DEVICES"
            if "HIP_VISIBLE_DEVICES" in os.environ
            else "CUDA_VISIBLE_DEVICES"
        )

    def use_custom_op_collectives(cls) -> bool:
        """Keep RCCL calls opaque to torch.compile."""
        return cls.dist_backend == "nccl"

    platform_cls.use_custom_op_collectives = classmethod(use_custom_op_collectives)
    assign_dp_devices = utils.set_assigned_physical_gpu_ids_for_dp_rank
    init_world_group = parallel_state.init_world_group

    def assign_devices(vllm_config, local_dp_rank, user_assigned_gpu_ids=None):
        """Keep node-local indexing when WorkerFL applies the DP offset."""
        assign_dp_devices(vllm_config, local_dp_rank, user_assigned_gpu_ids)
        config = vllm_config.parallel_config
        if (
            config.nnodes_within_dp == 1
            and config.data_parallel_backend != "ray"
            and not config.use_ray
            and config.distributed_executor_backend != "external_launcher"
        ):
            config.assigned_physical_gpu_ids = user_assigned_gpu_ids

    def init_group(ranks, local_rank, backend):
        """Bind OOT process groups to the same visible ordinal as the worker."""
        visible_rank = current_platform.logical_device_id_to_visible_device_id(
            local_rank
        )
        group = init_world_group(ranks, visible_rank, backend)
        group.local_rank = local_rank
        return group

    utils.set_assigned_physical_gpu_ids_for_dp_rank = assign_devices
    parallel_state.init_world_group = init_group


@cache
def patch_rccl_optional_symbols() -> None:
    """Allow ordinary collectives with RCCL versions without window registration."""
    from vllm import envs
    from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary
    from vllm.utils.nccl import find_nccl_library

    if envs.VLLM_USE_NCCL_SYMM_MEM:
        return
    try:
        library = ctypes.CDLL(find_nccl_library())
    except OSError:
        return

    optional = {"ncclCommWindowRegister", "ncclCommWindowDeregister"}
    NCCLLibrary.exported_functions = [
        entry
        for entry in NCCLLibrary.exported_functions
        if entry.name not in optional or hasattr(library, entry.name)
    ]
