# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Apply qualified C550 launch parameters before model construction."""

import importlib
from contextlib import ExitStack
from copy import deepcopy
from functools import wraps

import torch
import triton


from vllm_fl.dispatch.config import get_effective_config


def configure_kernel_tuning():
    config = get_effective_config().get("kernel_launch_configs", {})
    if not config:
        return
    kda_configs = config.get("kda_recurrent", {})
    moe_config = config.get("moe")
    rejection_config = config.get("rejection_insert")
    if rejection_config and int(rejection_config["num_warps"]) != 1:
        raise ValueError(
            "C550 rejection insertion requires one warp for the in-place counter"
        )
    choices = {int(n): deepcopy(v) for n, v in kda_configs.items()}
    for choice in choices.values():
        bv = int(choice["BV"])
        if bv < 1 or bv > 128 or bv & (bv - 1):
            raise ValueError("KDA BV must be a power of two within 1..128")
        if int(choice["num_warps"]) not in (1, 2, 4, 8):
            raise ValueError("Unsupported KDA warp count")
    with ExitStack() as rollback:
        if rejection_config and "C550" in torch.cuda.get_device_name():
            module = importlib.import_module(
                "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils"
            )
            kernel = module._insert_resampled_kernel
            original_insert = kernel.run
            if not getattr(original_insert, "_fl_metax_rejection_insert", False):

                @wraps(original_insert)
                def insert(*args, **kwargs):
                    # A scalar accepted count is read, then incremented in
                    # place. C550's replicated loads can observe the store
                    # in another warp; one warp keeps the read uniform.
                    kwargs["num_warps"] = 1
                    return original_insert(*args, **kwargs)

                insert._fl_metax_rejection_insert = True
                rollback.callback(setattr, kernel, "run", original_insert)
                kernel.run = insert

        if kda_configs:
            module = importlib.import_module(
                "vllm.models.glm5next.nvidia.ops.third_party.kda.fused_recurrent"
            )
            kernel = module.fused_recurrent_gated_delta_rule_fwd_kernel
            original = kernel.run
            if not getattr(original, "_fl_metax_launch_policy", False):

                @wraps(original)
                def launch(*args, **kwargs):
                    n = kwargs.get("N")
                    choice = choices.get(n)
                    qualified = (
                        choice is not None
                        and kwargs.get("IS_KDA") is True
                        and kwargs.get("COMPUTE_GATE") is True
                        and kwargs.get("K") == kwargs.get("V") == 128
                        and kwargs.get("BK") == 128
                        and kwargs.get("H") == kwargs.get("HV") == 8
                        and kwargs.get("T")
                        in tuple(n * q for q in choice["query_lengths"])
                        and getattr(kwargs.get("q"), "dtype", None) == torch.bfloat16
                    )
                    if qualified:
                        bv = int(choice["BV"])
                        kwargs.update(
                            BV=bv,
                            num_warps=int(choice["num_warps"]),
                            num_stages=int(choice["num_stages"]),
                            grid=(n * kwargs["HV"], triton.cdiv(kwargs["V"], bv), 1),
                        )
                    return original(*args, **kwargs)

                launch._fl_metax_launch_policy = True
                rollback.callback(setattr, kernel, "run", original)
                kernel.run = launch

        if moe_config and "C550" in torch.cuda.get_device_name():
            module = importlib.import_module("flaggems_vllm.ops.fused_moe")
            tables, _ = module.get_embedded_moe_configs()
            name = torch.cuda.get_device_name().replace(" ", "_")
            key = str(moe_config["key"])
            entries = {}
            for tokens, values in moe_config["tokens"].items():
                if not isinstance(values, dict):
                    raise ValueError("MoE launch entries must be dictionaries")
                selected = deepcopy(values)
                entries[int(tokens)] = {
                    "gemm1": selected.copy(),
                    "gemm2": selected.copy(),
                }
            if name not in tables:
                rollback.callback(tables.pop, name, None)
            device_table = tables.setdefault(name, {})
            previous = device_table.get(key)
            if previous is None:
                rollback.callback(device_table.pop, key, None)
            else:
                rollback.callback(device_table.__setitem__, key, previous)
            device_table[key] = entries
            module._get_device_name.cache_clear()

        rollback.pop_all()
