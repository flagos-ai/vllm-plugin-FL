# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA Qwen4 BF16 vision LayerNorm dispatch."""

import logging
from functools import wraps
from weakref import ref

import torch

logger = logging.getLogger(__name__)


def _vision_kernel():
    # Changing the warp count changes FP32 reduction order and can flip BF16
    # image answers. Keep the upstream row search in a separate tuner.
    # https://github.com/flagos-ai/FlagGems/issues/12585
    import triton

    try:
        from flag_gems import runtime
        from flag_gems.ops.layernorm import layer_norm_persistent_kernel_multiline
        from flag_gems.runtime.backend._nvidia.ops.layernorm import (
            prune_layer_norm_configs,
        )
        from flag_gems.utils import libentry
    except ImportError:
        return None

    jit = getattr(layer_norm_persistent_kernel_multiline, "jit_function", None)
    configs = [
        c for c in runtime.get_tuned_config("layer_norm_rows") if c.num_warps == 4
    ]
    if jit is None or not configs:
        return None
    return libentry()(
        triton.autotune(
            configs=configs,
            key=["M", "N"],
            prune_configs_by={"early_config_prune": prune_layer_norm_configs},
        )(jit)
    )


def _vision_parameters(worker):
    # Registration precedes model loading. Index the actual vision modules
    # lazily and avoid keeping a worker or its weights alive on reload.
    owner = ref(worker)
    previous = None
    norms = {}

    def belongs(weight, bias):
        nonlocal previous, norms
        runner = getattr(owner(), "model_runner", None)
        visual = getattr(getattr(runner, "model", None), "visual", None)
        if visual is None:
            return False
        if previous is None or previous() is not visual:
            norms = {
                id(m.weight): ref(m)
                for m in visual.modules()
                if isinstance(m, torch.nn.LayerNorm) and m.normalized_shape == (1152,)
            }
            previous = ref(visual)
            if id(weight) in norms:
                logger.info("Using 4-warp FlagGems LayerNorm for Qwen4 BF16 vision")
        match = norms.get(id(weight))
        module = match() if match else None
        return module is not None and module.weight is weight and module.bias is bias

    return belongs


def vision_norm_patch(worker):
    """Return a registrar wrapper only for unquantized Qwen4 vision."""
    config = getattr(worker, "model_config", None)
    hf = getattr(config, "hf_config", None)
    if not (
        getattr(hf, "model_type", None) in ("qwen4_moe", "qwen4_exp")
        and tuple(getattr(hf, "architectures", None) or ())
        == ("Qwen4MoeForConditionalGeneration",)
        and getattr(getattr(hf, "vision_config", None), "hidden_size", None) == 1152
        and getattr(config, "dtype", None) == torch.bfloat16
        and getattr(config, "quantization", None) is None
        and getattr(hf, "quantization_config", None) is None
    ):
        return None

    belongs = _vision_parameters(worker)

    def patch(original):
        kernel = _vision_kernel()
        if kernel is None:
            return original
        import triton

        @wraps(original)
        def native_layer_norm(
            input, normalized_shape, weight=None, bias=None, eps=1e-5
        ):
            if (
                tuple(normalized_shape) != (1152,)
                or not input.is_cuda
                or input.dtype != torch.bfloat16
                or input.shape[-1:] != (1152,)
                or not input.numel()
                or not input.is_contiguous()
                or any(
                    t is None
                    or t.dtype != input.dtype
                    or t.device != input.device
                    or t.shape != (1152,)
                    or not t.is_contiguous()
                    for t in (weight, bias)
                )
                or not belongs(weight, bias)
            ):
                return original(input, normalized_shape, weight, bias, eps)

            width = input.shape[-1]
            rows = input.numel() // width
            output = torch.empty_like(input)
            mean = torch.empty(
                (*input.shape[:-1], 1), dtype=torch.float32, device=input.device
            )
            rstd = torch.empty_like(mean)
            with torch.cuda.device(input.device):
                kernel[lambda meta: (triton.cdiv(rows, meta["TILE_M"]),)](
                    input,
                    output,
                    weight,
                    bias,
                    mean,
                    rstd,
                    rows,
                    width,
                    eps,
                    TILE_N=triton.next_power_of_2(width),
                )
            return output, mean, rstd

        return native_layer_norm

    return patch
