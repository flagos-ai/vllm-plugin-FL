# Copyright (c) 2026 BAAI. All rights reserved.

"""FlagGems-backed quantization operator implementations."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

import vllm_fl.envs as fl_envs


@triton.jit
def _round_half_to_even(x):
    """Match torch.round without relying on a vendor-specific libdevice."""
    floor = tl.floor(x)
    fraction = x - floor
    is_odd = tl.abs(floor - 2.0 * tl.floor(floor / 2.0)) > 0.5
    round_up = (fraction > 0.5) | ((tl.abs(fraction - 0.5) < 1e-10) & is_odd)
    return tl.where(round_up, floor + 1.0, floor)


@libentry()
@triton.jit
def _dynamic_per_token_quant_int8_kernel(
    input_ptr,
    output_ptr,
    scale_ptr,
    hidden_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_size
    values = tl.load(
        input_ptr + token_idx * hidden_size + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    absmax = tl.max(tl.abs(values), axis=0)
    inv_scale = tl.where(absmax != 0.0, 127.0 / absmax, 0.0)
    quantized = _round_half_to_even(values * inv_scale)
    quantized = tl.minimum(tl.maximum(quantized, -128.0), 127.0)

    tl.store(
        output_ptr + token_idx * hidden_size + offsets,
        quantized.to(tl.int8),
        mask=mask,
    )
    tl.store(scale_ptr + token_idx, absmax / 127.0)


def dynamic_per_token_quant_int8_flaggems_vllm(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run optional fused or in-tree symmetric per-token INT8 quantization.

    ``scaled_int8_quant`` selects its dynamic path when ``scale`` is ``None``.
    Import and runtime failures propagate to dispatch, which then tries the
    local FlagGems/Triton implementation before the PyTorch reference.
    """
    if torch.compiler.is_compiling():
        return _quantize_for_graph(x)
    if not fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
        return dynamic_per_token_quant_int8_flaggems_triton(x)

    from flaggems_vllm.ops.scaled_int8_quant import scaled_int8_quant

    output, scale, _ = scaled_int8_quant(
        x.contiguous(),
        scale=None,
        azp=None,
        symmetric=True,
    )
    return output, scale


_quantize_for_graph = torch.library.custom_op(
    "vllm_fl::flaggems_dynamic_per_token_quant_int8",
    dynamic_per_token_quant_int8_flaggems_vllm,
    mutates_args=(),
)


@_quantize_for_graph.register_fake
def _fake_dynamic_per_token_quant_int8(x):
    output = torch.empty_like(
        x, dtype=torch.int8, memory_format=torch.contiguous_format
    )
    return output, x.new_empty((x.numel() // x.shape[-1], 1), dtype=torch.float32)


def dynamic_per_token_quant_int8_flaggems_triton(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the in-tree backend-neutral FlagGems/Triton fallback kernel."""
    if x.ndim != 2:
        raise ValueError("x must be a 2D [tokens, hidden_size] tensor")
    if not x.is_floating_point():
        raise TypeError(f"x must be floating point, got {x.dtype}")
    if x.shape[1] == 0:
        raise ValueError("hidden_size must be positive")

    x = x.contiguous()
    output = torch.empty_like(x, dtype=torch.int8)
    scale = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
    block_size = triton.next_power_of_2(x.shape[1])
    with torch_device_fn.device(x.device):
        _dynamic_per_token_quant_int8_kernel[(x.shape[0],)](
            x,
            output,
            scale,
            hidden_size=x.shape[1],
            BLOCK_SIZE=block_size,
        )
    return output, scale


def fused_moe_wna16_flaggems(
    A,
    B,
    C,
    B_scale,
    B_zp,
    topk_weights,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    mul_routed_weight,
    top_k,
    config,
    compute_type,
    use_int8_w8a16,
    use_int4_w4a16,
    block_shape,
):
    from vllm_fl.quantization.wna16.moe_experts import flaggems_fused_moe_wna16

    return flaggems_fused_moe_wna16(
        A,
        B,
        C,
        B_scale,
        B_zp,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        mul_routed_weight,
        top_k,
        config,
        compute_type,
        use_int8_w8a16,
        use_int4_w4a16,
        block_shape,
    )
