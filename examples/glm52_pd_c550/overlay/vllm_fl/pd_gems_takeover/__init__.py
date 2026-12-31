# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 P/D operator integration, installed by the MetaX model entry point."""

import torch
from flag_gems import layer_norm
from flag_gems.fused.concat_and_cache_mla import concat_and_cache_mla_kernel

from .gems_group_quant_int8 import per_token_int8_metax_compat


@torch.library.custom_op("glm52_pd_gems::dynamic_int8", mutates_args=())
def dynamic_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return per_token_int8_metax_compat(x)


@dynamic_int8.register_fake
def _quant_fake(x):
    return (
        torch.empty_like(x, dtype=torch.int8),
        torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("glm52_pd_gems::cache_mla", mutates_args=("cache",))
def cache_mla(
    a: torch.Tensor,
    b: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    concat_and_cache_mla_kernel[(slots.numel(),)](
        a,
        b,
        cache,
        slots,
        cache.stride(0),
        cache.stride(1),
        a.stride(0),
        b.stride(0),
        512,
        64,
        cache.shape[1],
        scale,
        kv_dtype=0,
        BLOCK_SIZE=512,
    )


@cache_mla.register_fake
def _cache_fake(a, b, cache, slots, scale):
    return None


@torch.library.custom_op("glm52_pd_gems::indexer_layer_norm", mutates_args=())
def indexer_layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    return layer_norm(x.float(), (128,), weight, bias, eps)[0].to(x.dtype)


@indexer_layer_norm.register_fake
def _norm_fake(x, weight, bias, eps):
    return torch.empty_strided(
        x.shape,
        (x.stride(0) if x.shape[0] == 1 else 128, 1),
        device=x.device,
        dtype=x.dtype,
    )


def install_indexer_norm():
    from vllm.model_executor.models import deepseek_v2

    class GemsIndexerLayerNorm(deepseek_v2.LayerNorm):
        def forward(self, x):
            if self.dim != 128 or x.numel() == 0:
                return super().forward(x)
            return indexer_layer_norm(x, self.weight, self.bias, self.eps)

    deepseek_v2.LayerNorm = GemsIndexerLayerNorm


def install():
    from vllm import _custom_ops as ops

    native_cache = ops.concat_and_cache_mla
    native_quant = ops.scaled_int8_quant

    def quant(input, scale=None, azp=None, symmetric=True):
        # Dynamic symmetric per-token INT8 for the GLM-5.2 hidden sizes.
        if (
            scale is not None
            or azp is not None
            or not symmetric
            or input.dtype != torch.bfloat16
            or not input.is_contiguous()
            or input.shape[0] == 0
            or input.shape[1] not in (128, 768, 1024, 2048, 6144)
        ):
            return native_quant(input, scale, azp, symmetric)
        output, scales = dynamic_int8(input)
        return output, scales, None

    def cache(kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale):
        # BF16 MLA cache with the GLM-5.2 512 + 64 latent layout.
        if (
            kv_cache_dtype != "auto"
            or kv_cache.dtype != torch.bfloat16
            or kv_c.shape[1] != 512
            or k_pe.shape[1] != 64
        ):
            return native_cache(
                kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale
            )
        if slot_mapping.numel():
            cache_mla(kv_c, k_pe, kv_cache, slot_mapping, scale)

    ops.concat_and_cache_mla = cache
    ops.scaled_int8_quant = quant
    install_indexer_norm()
