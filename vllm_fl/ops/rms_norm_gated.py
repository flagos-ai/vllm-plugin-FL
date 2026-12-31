# Copyright 2026 FlagOS Contributors

"""Compile-safe boundary for vLLM's fused gated RMSNorm implementation."""

import torch

from vllm.model_executor.layers.layernorm import RMSNormGated


@torch.library.custom_op("vllm_fl::rms_norm_gated", mutates_args=())
def rms_norm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    gate: torch.Tensor | None,
    eps: float,
    group_size: int | None,
    norm_before_gate: bool,
    activation: str,
) -> torch.Tensor:
    from vllm.model_executor.layers.fla.ops.layernorm_guard import rmsnorm_fn

    return rmsnorm_fn(
        x, weight, bias, gate, eps, group_size, norm_before_gate, activation
    )


@rms_norm_gated.register_fake
def fake_rms_norm_gated(
    x, weight, bias, gate, eps, group_size, norm_before_gate, activation
):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


class RMSNormGatedFL(RMSNormGated):
    """Use the upstream fused kernel behind an opaque compiler boundary."""

    def forward_cuda(self, x, z=None):
        return rms_norm_gated(
            x,
            self.weight,
            self.bias,
            z,
            self.eps,
            self.group_size,
            self.norm_before_gate,
            self.activation,
        )
