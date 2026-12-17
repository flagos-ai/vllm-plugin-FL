# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Apply qualified C550 launch parameters before model construction."""

import importlib
from contextlib import ExitStack
from copy import deepcopy
from functools import wraps

import torch
import triton
from triton.runtime.autotuner import Autotuner
from triton.runtime.jit import JITFunction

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


def configure_paged_indexer(vllm_config):
    """Select measured page-32 key tiles before the first paged-MQA launch."""
    choice = _launch_choice(
        vllm_config, "paged_indexer", index_n_heads=32, index_head_dim=128
    )
    if not choice:
        return False
    page, capacity = int(choice["page_size"]), int(choice["max_pool_len"])
    warps, stages = int(choice["num_warps"]), int(choice["num_stages"])
    if any(
        isinstance(tile, dict) and set(tile) - {"tile", "num_warps"}
        for tile in choice["tiles"].values()
    ):
        raise ValueError("Unsupported C550 paged-MQA row-bucket fields")
    buckets = tuple(
        sorted(
            (
                int(n),
                int(tile["tile"] if isinstance(tile, dict) else tile),
                int(tile.get("num_warps", warps) if isinstance(tile, dict) else warps),
            )
            for n, tile in choice["tiles"].items()
        )
    )
    if (
        page != 32
        or capacity != 4352
        or (warps, stages) != (4, 1)
        or not buckets
        or any(
            n < 1
            or tile not in (32, 64, 128, 256, 512, 1024)
            or bucket_warps not in (2, 4)
            for n, tile, bucket_warps in buckets
        )
    ):
        raise ValueError("Unsupported C550 page-32 paged-MQA schedule")
    selected = (page, capacity, warps, stages, buckets)
    module = importlib.import_module("flaggems_vllm.ops.paged_mqa")
    kernel = module._paged_mqa_logits_kernel
    needs_kv_major = any(w == 2 for _, _, w in buckets)
    if needs_kv_major and not (
        "KV_MAJOR" in kernel.arg_names
        and getattr(
            getattr(module, "paged_mqa_logits", None),
            "supports_kv_major_schedule",
            False,
        )
    ):
        raise RuntimeError("Two-warp paged MQA requires the FGV KV-major schedule")
    fields = (
        "num_heads",
        "head_dim",
        "NATIVE_FP8",
        "block_size",
        "max_model_len",
        "total_rows",
    )
    if not all(name in kernel.arg_names for name in fields):
        raise RuntimeError(
            "The installed FGV paged-MQA launch contract is incompatible"
        )
    previous = getattr(kernel, "_fl_metax_paged_indexer", None)
    if previous == selected:
        return True
    if previous is not None or getattr(kernel, "device_caches", {}):
        raise RuntimeError("Configure paged MQA before the first launch")
    positions = tuple(kernel.arg_names.index(name) for name in fields)
    original = kernel.run

    @wraps(original)
    def launch(*args, **kwargs):
        heads, dim, native_fp8, block, maximum, rows = (
            kwargs[name] if name in kwargs else args[pos]
            for name, pos in zip(fields, positions)
        )
        if (heads, dim, native_fp8, block, maximum) == (32, 128, False, page, capacity):
            _, tile, bucket_warps = next(
                (v for v in buckets if rows <= v[0]), buckets[-1]
            )
            if rows > buckets[-1][0]:
                bucket_warps = warps
            if bucket_warps == 2 and not kwargs.get("KV_MAJOR", False):
                raise RuntimeError("The two-warp schedule requires KV-major scores")
            kwargs.update(
                BLOCK_KV=tile,
                NUM_BLOCKS=tile // page,
                num_warps=bucket_warps,
                num_stages=stages,
                grid=(triton.cdiv(maximum, tile), rows),
            )
        return original(*args, **kwargs)

    kernel.run = launch
    kernel._fl_metax_paged_indexer = selected
    logger.info_once("MetaX GLM page-32 paged-MQA row buckets: %s", selected)
    return True


def configure_kda_intra(vllm_config):
    """Use an offline C550 schedule for long native KDA diagonal sub-blocks."""
    choice = _launch_choice(vllm_config, "kda_intra", allow_mtp=False, hidden_size=4096)
    if not choice:
        return False
    selected = tuple(
        int(choice[k]) for k in ("min_rows", "max_rows", "num_warps", "num_stages")
    )
    minimum, maximum, warps, stages = selected
    if minimum < 1 or maximum < minimum or warps not in (4, 8) or stages != 1:
        raise ValueError("Unsupported C550 KDA intra schedule")
    module = importlib.import_module(
        "vllm.models.glm5next.nvidia.ops.third_party.kda.kernels"
    )
    symbol = "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra"
    original = getattr(module, symbol)
    previous = getattr(original, "_fl_metax_kda_intra", None)
    if previous == selected:
        return True
    if previous is not None:
        raise RuntimeError("Configure KDA intra before the first launch")
    kernel = original
    while not isinstance(kernel, JITFunction) and hasattr(kernel, "fn"):
        kernel = kernel.fn
    names = (
        "q",
        "k",
        "g",
        "beta",
        "A",
        "Aqk",
        "scale",
        "cu_seqlens",
        "chunk_indices",
        "T",
        "H",
        "K",
        "BT",
        "BC",
        "BK",
        "IS_VARLEN",
    )
    if not isinstance(kernel, JITFunction) or tuple(kernel.arg_names) != names:
        raise RuntimeError("The native KDA intra launch contract is incompatible")
    if getattr(kernel, "device_caches", {}):
        raise RuntimeError("Configure KDA intra before the first launch")

    class SelectedLaunch:
        _fl_metax_kda_intra = selected
        _reported = False

        def __getattr__(self, name):
            return getattr(original, name)

        def __getitem__(self, grid):
            native = original[grid]

            def launch(*args, **kwargs):
                # Preserve explicit native launch options and malformed calls.
                if len(args) > len(names) or set(names[: len(args)]) & kwargs.keys():
                    return native(*args, **kwargs)
                if any(name not in names for name in kwargs):
                    return native(*args, **kwargs)
                values = dict(zip(names, args))
                values.update(kwargs)
                t = values.get("T")
                q = values.get("q")
                tensors = [
                    values.get(name) for name in ("q", "k", "g", "beta", "A", "Aqk")
                ]
                if not (
                    isinstance(t, int)
                    and minimum <= t <= maximum
                    and tuple(values.get(k) for k in ("H", "K", "BT", "BC", "BK"))
                    == (8, 128, 64, 16, 128)
                    and all(
                        isinstance(x, torch.Tensor) and x.is_cuda and x.is_contiguous()
                        for x in tensors
                    )
                    and all(x.device == q.device for x in tensors)
                    and tuple(q.shape) == (1, t, 8, 128)
                    and tuple(tensors[1].shape) == tuple(q.shape)
                    and tuple(tensors[2].shape) == tuple(q.shape)
                    and tuple(tensors[3].shape) == (1, t, 8)
                    and all(tuple(x.shape) == (1, t, 8, 64) for x in tensors[4:])
                    and q.dtype == tensors[1].dtype == torch.bfloat16
                    and all(x.dtype == torch.float32 for x in tensors[2:])
                ):
                    return native(*args, **kwargs)
                varlen = values.get("cu_seqlens") is not None
                if "IS_VARLEN" in values and values["IS_VARLEN"] != varlen:
                    return native(*args, **kwargs)
                options = dict(
                    kwargs, IS_VARLEN=varlen, num_warps=warps, num_stages=stages
                )
                # IS_VARLEN is normally supplied by the upstream heuristics.
                if len(args) == len(names):
                    options.pop("IS_VARLEN")
                if not self._reported:
                    logger.info_once(
                        "MetaX GLM KDA intra selected native fixed launch: %s", selected
                    )
                    self._reported = True
                return kernel[grid](*args, **options)

            return launch

    setattr(module, symbol, SelectedLaunch())
    logger.info_once("MetaX GLM native KDA intra row schedule: %s", selected)
    return True


def configure_mhc_projection(vllm_config):
    """Tile rows of the existing fixed-tree FP32 projection on C550."""
    choice = _launch_choice(vllm_config, "mhc_projection", hidden_size=4096)
    if not choice:
        return False
    selected = tuple(
        int(choice[k]) for k in ("min_rows", "BLOCK_M", "num_warps", "num_stages")
    )
    if selected != (256, 64, 4, 1):
        raise ValueError("Unsupported C550 fixed-tree mHC projection schedule")
    kernel = importlib.import_module("flaggems_vllm.ops.mhc.mhc_pre")._hc4_fp32_partials
    fields = ("rows", "BLOCK_M", "SPLITS", "X", "W")
    if not all(k in kernel.arg_names for k in fields):
        raise RuntimeError("Installed FGV fixed-tree projection launch is incompatible")
    previous = getattr(kernel, "_fl_metax_mhc_projection", None)
    if previous == selected:
        return True
    if previous is not None or getattr(kernel, "device_caches", {}):
        raise RuntimeError("Configure mHC projection before the first launch")
    positions = {k: kernel.arg_names.index(k) for k in fields}
    original = kernel.run

    @wraps(original)
    def launch(*args, **kwargs):
        values = {
            k: kwargs[k] if k in kwargs else args[i] for k, i in positions.items()
        }
        if (
            values["rows"] >= selected[0]
            and values["SPLITS"] == 64
            and getattr(values["X"], "dtype", None) == torch.bfloat16
            and getattr(values["W"], "dtype", None) == torch.float32
        ):
            args = list(args)
            if "BLOCK_M" in kwargs:
                kwargs["BLOCK_M"] = selected[1]
            else:
                args[positions["BLOCK_M"]] = selected[1]
            kwargs.update(
                grid=(triton.cdiv(values["rows"], selected[1]), 64),
                num_warps=selected[2],
                num_stages=selected[3],
            )
        return original(*args, **kwargs)

    kernel.run = launch
    kernel._fl_metax_mhc_projection = selected
    logger.info_once("MetaX mHC fixed-tree projection launch: %s", selected)
    return True


def configure_scaled_int8_quant(vllm_config):
    """Use one existing C550 quant plan instead of searching each row count."""
    choice = _launch_choice(vllm_config, "scaled_int8_quant", hidden_size=4096)
    if not choice or not choice.get("enabled", False):
        return False
    selected = (int(choice["num_warps"]), int(choice["num_stages"]))
    if selected != (4, 1):
        raise ValueError("Unsupported C550 scaled-INT8 quantization plan")
    module = importlib.import_module("flaggems_vllm.ops.scaled_int8_quant")
    tuner = module._dynamic_int8_quant_kernel_single_pass
    while not isinstance(tuner, Autotuner):
        tuner = getattr(tuner, "fn", None)
        if tuner is None:
            raise RuntimeError("Installed FGV quantization has no compatible tuner")
    previous = getattr(tuner, "_fl_metax_scaled_int8", None)
    if previous == selected:
        return True
    if not {"hidden_size", "num_tokens", "ROW_BLOCK"}.issubset(tuner.arg_names):
        raise RuntimeError("Installed FGV quantization launch is incompatible")
    jit = tuner.fn
    while hasattr(jit, "fn") and hasattr(jit.fn, "run"):
        jit = jit.fn
    if previous is not None or tuner.cache or getattr(jit, "device_caches", {}):
        raise RuntimeError("Configure quantization before the first launch")
    configs = [c for c in tuner.configs if (c.num_warps, c.num_stages) == selected]
    if len(configs) != 1:
        raise RuntimeError("Installed FGV lacks the validated quantization plan")
    tuner.configs = configs
    tuner._fl_metax_scaled_int8 = selected
    logger.info_once("MetaX GLM scaled-INT8 quantization fixed plan: %s", selected)
    return True


def configure_mhc_post_tuning(choice):
    """Select an existing FGV post tile before its first public API call."""
    _configure_mhc_tuning(choice, "mhc_post", "mhc_post_kernel_hc_mult_4", "post")


def configure_mhc_pre_tuning(choice):
    """Select the existing FGV epilogue tile without changing the projection."""
    _configure_mhc_tuning(choice, "mhc_pre", "mhc_pre_mm_fuse_kernel", "pre")
    tiled = choice.get("tiled")
    if not tiled:
        return
    selected = tuple(
        int(tiled[k])
        for k in ("min_rows", "TOKEN_TILE", "BLOCK_H", "num_warps", "num_stages")
    )
    if selected != (256, 4, 512, 4, 1):
        raise ValueError("Unsupported C550 tiled mHC pre schedule")
    module = importlib.import_module("flaggems_vllm.ops.mhc.mhc_pre")
    source = module.mhc_pre_mm_fuse_kernel
    target = module.mhc_pre_mm_fuse_tiled_kernel.fn
    previous = getattr(source, "_fl_metax_pre_tiled", None)
    if previous == selected:
        return
    fields = (
        "num_tokens",
        "num_tokens_bucket",
        "hidden_size",
        "hc_hidden_size",
        "residual_ptr",
        "gemm_out_ptr",
    )
    names = source.fn.arg_names
    if target.arg_names != names + ["TOKEN_TILE"] or not all(
        k in names for k in fields
    ):
        raise RuntimeError("Installed FGV tiled mHC pre launch is incompatible")
    if previous is not None or source.cache or getattr(target, "device_caches", {}):
        raise RuntimeError("Configure tiled mHC pre before the first launch")
    positions = {k: names.index(k) for k in fields}
    block_position = names.index("BLOCK_H")
    bucket_position = names.index("num_tokens_bucket")
    original = source.run

    @wraps(original)
    def launch(*args, **kwargs):
        values = {
            k: kwargs[k] if k in kwargs else args[i] for k, i in positions.items()
        }
        if (
            values["num_tokens"] >= selected[0]
            and values["hidden_size"] == 4096
            and values["hc_hidden_size"] == 16384
            and getattr(values["residual_ptr"], "dtype", None) == torch.bfloat16
            and getattr(values["gemm_out_ptr"], "dtype", None) == torch.float32
        ):
            args = list(args)
            # This hint is unused by the tiled body; its schedule is fixed.
            # The separate num_tokens argument remains the real row bound.
            if len(args) > bucket_position:
                args[bucket_position] = 0
                kwargs.pop("num_tokens_bucket", None)
            else:
                kwargs["num_tokens_bucket"] = 0
            if len(args) > block_position:
                args[block_position] = selected[2]
                kwargs.pop("BLOCK_H", None)
            else:
                kwargs["BLOCK_H"] = selected[2]
            kwargs.update(
                TOKEN_TILE=selected[1],
                grid=(triton.cdiv(values["num_tokens"], selected[1]),),
                num_warps=selected[3],
                num_stages=selected[4],
            )
            return target.run(*args, **kwargs)
        return original(*args, **kwargs)

    source.run = launch
    source._fl_metax_pre_tiled = selected
    logger.info_once("MetaX mHC pre token tile: %s", selected)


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
                if {"gemm1", "gemm2"}.intersection(selected):
                    if set(selected) != {"gemm1", "gemm2"} or any(
                        not isinstance(stage, dict) for stage in selected.values()
                    ):
                        raise ValueError("MoE stage entries require gemm1 and gemm2")
                    block_m = selected["gemm1"].get("BLOCK_SIZE_M")
                    if not isinstance(block_m, int) or block_m != selected["gemm2"].get(
                        "BLOCK_SIZE_M"
                    ):
                        raise ValueError("MoE stages must share BLOCK_SIZE_M")
                    entries[int(tokens)] = selected
                else:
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
