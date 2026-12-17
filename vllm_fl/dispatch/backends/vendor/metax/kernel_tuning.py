# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Apply qualified C550 launch parameters before model construction."""

import importlib
from contextlib import ExitStack
from copy import deepcopy
from functools import wraps

import torch
import triton

from vllm.logger import init_logger

from vllm_fl.dispatch.config import get_effective_config

logger = init_logger(__name__)


def _launch_choice(config, name, *, allow_mtp=True, **geometry):
    """Select a configured launch only for matching C550 TP8 text layers."""
    choice = get_effective_config().get("kernel_launch_configs", {}).get(name)
    text = getattr(getattr(config, "model_config", None), "hf_text_config", None)
    parallel = getattr(config, "parallel_config", None)
    model = getattr(text, "model_type", None)
    if (
        choice
        and (
            model in ("glm5_next", "glm5_next_text")
            or (allow_mtp and model == "glm5_next_mtp")
        )
        and all(
            getattr(text, field, None) == value for field, value in geometry.items()
        )
        and getattr(parallel, "tensor_parallel_size", None) == 8
        and getattr(parallel, "pipeline_parallel_size", None) == 1
        and "C550" in torch.cuda.get_device_name()
    ):
        return choice
    return None


def configure_indexer_mqa(vllm_config):
    """Select the measured C550 FP8 prefill schedule before its first launch."""
    choice = _launch_choice(
        vllm_config, "indexer_mqa", index_n_heads=32, index_head_dim=128
    )
    if not choice:
        return False
    selected = tuple(
        int(choice[k])
        for k in ("BLOCK_M", "BLOCK_N", "HEAD_BLOCK", "num_warps", "num_stages")
    )
    bm, bn, hb, warps, stages = selected
    if (
        bm not in (16, 32, 64)
        or bn not in (32, 64, 128)
        or hb != 2
        or warps not in (2, 4, 8)
        or stages not in (1, 2)
    ):
        raise ValueError("Unsupported C550 prefill MQA schedule")
    module = importlib.import_module("flaggems_vllm.ops.fp8_fp4_mqa_logits")
    entry = module._fp8_fp4_mqa_logits_kernel
    tuner = entry
    while not hasattr(tuner, "configs"):
        tuner = tuner.fn
    previous = getattr(tuner, "_fl_metax_indexer_mqa", None)
    if previous == selected:
        return True
    if previous is not None or any(getattr(entry, "kernel_cache", ())):
        raise RuntimeError("Configure prefill MQA before the first launch")
    # LibTuner may already have persistent SQL entries. Its setter assigns
    # the selected configs a distinct hash/namespace, preserving old entries.
    setter = getattr(tuner, "_set_configs_and_strategy", None)
    if not callable(setter):
        raise RuntimeError(
            "The installed FGV tuner cannot select an isolated config namespace"
        )
    old_configs, old_strategy = tuner.configs, tuner.strategy
    with ExitStack() as rollback:
        rollback.callback(setter, old_configs, old_strategy)
        rollback.callback(tuner.__dict__.pop, "_fl_metax_indexer_mqa", None)
        setter(
            [
                triton.Config(
                    {"BLOCK_M": bm, "BLOCK_N": bn, "HEAD_BLOCK": hb},
                    num_warps=warps,
                    num_stages=stages,
                )
            ],
            old_strategy,
        )
        tuner._fl_metax_indexer_mqa = selected
        logger.info_once("MetaX GLM prefill MQA schedule: %s", selected)
        rollback.pop_all()
    return True


def configure_mhc_post_tuning(choice):
    """Select an existing FGV post tile before its first public API call."""
    _configure_mhc_tuning(choice, "mhc_post", "mhc_post_kernel_hc_mult_4", "post")


def configure_mhc_pre_tuning(choice):
    """Select the existing FGV epilogue tile without changing the projection."""
    _configure_mhc_tuning(choice, "mhc_pre", "mhc_pre_mm_fuse_kernel", "pre")


def _configure_mhc_tuning(choice, module_name, kernel_name, label):
    tile = int(choice["BLOCK_H"])
    warps = int(choice["num_warps"])
    stages = int(choice["num_stages"])
    if tile < 128 or tile > 8192 or tile & (tile - 1):
        raise ValueError(f"MHC {label} BLOCK_H must be a power of two within 128..8192")
    if warps not in (4, 8) or stages not in (1, 2):
        raise ValueError(f"Unsupported MHC {label} launch parameters")
    module = importlib.import_module(f"flaggems_vllm.ops.mhc.{module_name}")
    kernel = getattr(module, kernel_name)
    selected = (tile, warps, stages)
    marker = f"_fl_metax_{label}_config"
    previous = getattr(kernel, marker, None)
    if previous == selected:
        return
    if previous is not None or kernel.cache:
        raise RuntimeError(f"Configure MHC {label} before its first launch")
    # A single validated tile is used for the full qualified active set. The
    # public FGV API retains its layout checks and ordinary launch machinery.
    config = triton.Config({"BLOCK_H": tile}, num_warps=warps, num_stages=stages)
    with ExitStack() as rollback:
        rollback.callback(setattr, kernel, "configs", kernel.configs)
        rollback.callback(kernel.__dict__.pop, marker, None)
        kernel.configs = [config]
        setattr(kernel, marker, selected)
        rollback.pop_all()


def configure_kernel_tuning():
    config = get_effective_config().get("kernel_launch_configs", {})
    if not config:
        return
    kda_configs = config.get("kda_recurrent", {})
    moe_config = config.get("moe")
    rejection_config = config.get("rejection_insert")
    wy_config = config.get("kda_wy")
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
        if wy_config and "C550" in torch.cuda.get_device_name():
            selected = (int(wy_config["num_warps"]), int(wy_config["num_stages"]))
            if selected != (4, 1):
                raise ValueError(
                    "C550 KDA WY requires the validated four-warp single-stage launch"
                )
            module = importlib.import_module(
                "vllm.models.glm5next.nvidia.ops.third_party.kda.kernels"
            )
            tuner = module.recompute_w_u_fwd_kernel
            while not hasattr(tuner, "configs"):
                tuner = tuner.fn
            previous = getattr(tuner, "_fl_metax_wy_config", None)
            if previous != selected:
                if previous is not None or tuner.cache:
                    raise RuntimeError("Configure KDA WY before its first launch")
                rollback.callback(setattr, tuner, "configs", tuner.configs)
                rollback.callback(tuner.__dict__.pop, "_fl_metax_wy_config", None)
                # Preserve upstream equations, buffers and launch machinery.
                # Several multi-stage C550 candidates fail numerical validation.
                tuner.configs = [triton.Config({}, num_warps=4, num_stages=1)]
                tuner._fl_metax_wy_config = selected
                logger.info_once(
                    "MetaX C550 KDA WY selects the native four-warp single-stage kernel."
                )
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
