# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Let the native GLM5Next MLA projections consume compressed-tensors W8A8."""

import inspect
from contextlib import ExitStack
from copy import copy
from functools import wraps

import torch


def _is_channelwise_w8a8(quant_config):
    if getattr(quant_config, "quant_format", None) != "int-quantized":
        return False
    schemes = quant_config.target_scheme_map
    # compressed-tensors may add RoutedExperts as an alias of Linear when the
    # first MoE layer is built. Inspect the checkpoint's declared targets.
    groups = (quant_config.config or {}).get("config_groups", {})
    if len(groups) != 1 or next(iter(groups.values())).get("targets") != ["Linear"]:
        return False
    if not schemes.get("Linear"):
        return False
    from vllm_fl.quantization.w8a8.int8_mode import is_dynamic_token_int8

    scheme = schemes["Linear"]
    weight = scheme["weights"]
    return (
        weight.type == "int"
        and weight.num_bits == 8
        and weight.strategy == "channel"
        and weight.symmetric
        and not weight.dynamic
        and is_dynamic_token_int8(scheme.get("input_activations"))
    )


def _require_projection_weights(linear, shards):
    """Check each local weight/scale shard before the native method repacks it."""
    if linear.weight.dtype != torch.int8:
        return
    prefix = linear.prefix
    missing = {(part, shard) for part in ("weight", "weight_scale") for shard in shards}
    method = linear.quant_method
    postprocess = method.process_weights_after_loading

    def track(part, loader):
        @wraps(loader)
        def load(param, tensor, *args, **kwargs):
            if part == "weight" and tensor.dtype != torch.int8:
                raise ValueError(
                    f"Expected INT8 weight for {prefix}, got {tensor.dtype}"
                )
            if part == "weight_scale" and not tensor.is_floating_point():
                raise ValueError(
                    f"Expected floating-point scale for {prefix}, got {tensor.dtype}"
                )
            shard = args[0] if args else kwargs.get("loaded_shard_id")
            result = loader(param, tensor, *args, **kwargs)
            ids = shards if shard is None else (shard,)
            if isinstance(shard, tuple):
                ids = shard
            missing.difference_update((part, i) for i in ids)
            return result

        return load

    for part in ("weight", "weight_scale"):
        param = getattr(linear, part)
        param.weight_loader = track(part, param.weight_loader)

    def finish(layer):
        if missing:
            raise ValueError(
                f"Incomplete W8A8 projection {layer.prefix}: {sorted(missing)}"
            )
        return postprocess(layer)

    method.process_weights_after_loading = finish


def install_glm5next_w8a8(vllm_config):
    if getattr(vllm_config.model_config.hf_config, "model_type", None) != "glm5_next":
        return
    quant = vllm_config.quant_config
    if getattr(quant, "quant_format", None) != "int-quantized":
        return
    if not _is_channelwise_w8a8(quant):
        raise ValueError(
            "GLM5Next INT8 MLA requires symmetric per-channel weights and dynamic per-token activations"
        )

    from vllm.model_executor.models.utils import WeightsMapper
    from vllm.models.glm5next.common import model, mtp

    attention = model.Glm5NextMLAAttention
    original_init = attention.__init__
    original_fp8_loader = model._try_load_fp8_attn_proj
    if mtp._try_load_fp8_attn_proj is not original_fp8_loader:
        raise RuntimeError("GLM5Next target and MTP projection loaders differ")
    installed = getattr(original_init, "_fl_glm5next_w8a8_loader", None)
    if installed is not None:
        if installed is not original_fp8_loader:
            raise RuntimeError("GLM5Next W8A8 projection loader was replaced")
        return
    signature = inspect.signature(original_init)
    signature.bind_partial(None, vllm_config=vllm_config, prefix="", quant_config=quant)
    inspect.signature(original_fp8_loader).bind(None, None, {}, {}, set(), 0)

    @wraps(original_init)
    def init_attention(self, vllm_config, *args, **kwargs):
        quant = vllm_config.quant_config
        if not _is_channelwise_w8a8(quant):
            return original_init(self, vllm_config, *args, **kwargs)
        bound = signature.bind(self, vllm_config, *args, **kwargs)
        if bound.arguments.get("quant_config") is not None:
            return original_init(*bound.args, **bound.kwargs)
        quant = copy(quant)
        quant.packed_modules_mapping = {
            **quant.packed_modules_mapping,
            "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
        }
        # Keep the drafter's BF16 exclusions under its text-only layer prefix.
        if bound.arguments.get("prefix", "").startswith("model.layers."):
            quant.apply_vllm_mapper(
                WeightsMapper(
                    orig_to_new_prefix={
                        "model.language_model.": "model.",
                        "language_model.model.": "model.",
                    }
                )
            )
        bound.arguments["quant_config"] = quant
        original_init(*bound.args, **bound.kwargs)
        if vllm_config.load_config.load_format in ("auto", "safetensors"):
            for name, shards in (
                ("fused_qkv_a_proj", (0, 1)),
                ("q_b_proj", (None,)),
                ("o_proj", (None,)),
            ):
                linear = getattr(self, name, None)
                if linear is not None:
                    _require_projection_weights(linear, shards)

    @wraps(original_fp8_loader)
    def try_load_fp8(name, tensor, buf, params_dict, loaded_params, kv_a_pad_size):
        if name.endswith(".weight_scale"):
            # Let the original stacked/direct parameter loaders shard the INT8
            # scales the same way as the weights. FP8 has a separate buffer.
            dest = name.replace(".q_a_proj.", ".fused_qkv_a_proj.").replace(
                ".kv_a_proj_with_mqa.", ".fused_qkv_a_proj."
            )
            weight = params_dict.get(dest.removesuffix("_scale"))
            if (
                dest in params_dict
                and weight is not None
                and weight.dtype == torch.int8
            ):
                return False
        return original_fp8_loader(
            name, tensor, buf, params_dict, loaded_params, kv_a_pad_size
        )

    init_attention._fl_glm5next_w8a8_loader = try_load_fp8
    with ExitStack() as rollback:
        for owner, name, replacement in (
            (model, "_try_load_fp8_attn_proj", try_load_fp8),
            (mtp, "_try_load_fp8_attn_proj", try_load_fp8),
            (attention, "__init__", init_attention),
        ):
            rollback.callback(setattr, owner, name, getattr(owner, name))
            setattr(owner, name, replacement)
        rollback.pop_all()
