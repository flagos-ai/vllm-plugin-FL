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
    choices = {int(n): deepcopy(v) for n, v in kda_configs.items()}
    for choice in choices.values():
        bv = int(choice["BV"])
        if bv < 1 or bv > 128 or bv & (bv - 1):
            raise ValueError("KDA BV must be a power of two within 1..128")
        if int(choice["num_warps"]) not in (1, 2, 4, 8):
            raise ValueError("Unsupported KDA warp count")
    with ExitStack() as rollback:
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

        rollback.pop_all()
