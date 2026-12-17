# Copyright (c) 2026 BAAI. All rights reserved.

"""Thin dynamic-token W8A8 adapter to the FlagGems-vLLM public API."""

from __future__ import annotations

import torch

from vllm_fl.dispatch import resolve_op


def _dynamic_per_token_quant_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Resolve through the existing policy, then invoke the chosen quantizer once.
    # A failure after launch must not trigger another quantization implementation.
    return resolve_op("dynamic_per_token_quant_int8")(x)


def w8a8_dynamic_per_token_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    # triton_scaled_mm supports INT8 operands; flag_gems.scaled_mm is FP8-only.
    from flaggems_vllm import triton_scaled_mm

    if x.shape[0] == 0:
        return x.new_empty((0, weight.shape[1]))
    x_q, x_scale = _dynamic_per_token_quant_int8(x)
    return triton_scaled_mm(
        x_q, weight, x_scale, weight_scale, out_dtype=x.dtype, bias=bias
    )
