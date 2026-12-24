# Copyright (c) 2026 BAAI. All rights reserved.

"""Operator bridges for the GLM Sparse MLA empty-extension build."""

import functools
from types import SimpleNamespace

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_fl.dispatch import CachedOp
from vllm_fl.patches.glm_5_2 import uses_shared_glm_indexer


def mark_sparse_worker(vllm_config):
    # The target and MTP workers share this ordered table during graph replay.
    layers = vllm_config.compilation_config.static_forward_context
    if layers:
        next(iter(layers.values()))._fl_glm52_sparse_worker = True


def _in_glm_worker():
    if is_forward_context_available():
        layers = get_forward_context().no_compile_layers
        return len(layers) > 0 and getattr(
            next(iter(layers.values())), "_fl_glm52_sparse_worker", False
        )
    return uses_shared_glm_indexer(get_current_vllm_config_or_none())


def _glm_only(original, replacement):
    @functools.wraps(original)
    def call(*args, **kwargs):
        if _in_glm_worker():
            return replacement(*args, **kwargs)
        return original(*args, **kwargs)

    return call


def patch_indexer_quant():
    from vllm.model_executor.models import deepseek_v2

    from vllm_fl.ops.indexer import quant_fp8

    original_quant = deepseek_v2.per_token_group_quant_fp8
    if getattr(original_quant, "_fl_indexer_quant_patched", False):
        return

    @functools.wraps(original_quant)
    def indexer_quant(
        x,
        group_size,
        eps=1e-10,
        dtype=None,
        column_major_scales=False,
        tma_aligned_scales=False,
        out_q=None,
        use_ue8m0=None,
    ):
        if (
            not column_major_scales
            and not tma_aligned_scales
            and out_q is None
            and dtype in (None, torch.float8_e4m3fn)
        ):
            return quant_fp8(x, group_size, eps, bool(use_ue8m0))
        return original_quant(
            x,
            group_size,
            eps,
            dtype,
            column_major_scales,
            tma_aligned_scales,
            out_q,
            use_ue8m0,
        )

    deepseek_v2.per_token_group_quant_fp8 = _glm_only(original_quant, indexer_quant)
    deepseek_v2.per_token_group_quant_fp8._fl_indexer_quant_patched = True


def patch_compiled_custom_ops() -> None:
    """Keep dispatched operators outside Dynamo's model trace."""
    from vllm_fl.ops.activation import SiluAndMulFL
    from vllm_fl.ops.layernorm import RMSNormFL
    from vllm_fl.ops.rotary_embedding import RotaryEmbeddingFL, apply_rotary_embedding

    if getattr(RMSNormFL, "_fl_glm52_compiled_patched", False):
        return

    rms_norm = CachedOp("rms_norm")
    silu_and_mul = CachedOp("silu_and_mul")

    @torch.library.custom_op("vllm_fl::glm52_silu_and_mul", mutates_args=())
    def silu(x: torch.Tensor) -> torch.Tensor:
        return silu_and_mul(None, x)

    @silu.register_fake
    def silu_fake(x):
        return torch.empty_like(x[..., : x.shape[-1] // 2])

    patch_indexer_quant()

    @torch.library.custom_op("vllm_fl::glm52_rms_norm", mutates_args=())
    def norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        obj = SimpleNamespace(weight=weight, variance_epsilon=eps)
        return rms_norm(obj, x)

    @norm.register_fake
    def norm_fake(x, weight, eps):
        return torch.empty_like(x)

    @torch.library.custom_op("vllm_fl::glm52_add_rms_norm", mutates_args=())
    def add_norm(
        x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obj = SimpleNamespace(weight=weight, variance_epsilon=eps)
        return rms_norm(obj, x.clone(), residual.clone())

    @add_norm.register_fake
    def add_norm_fake(x, residual, weight, eps):
        return torch.empty_like(x), torch.empty_like(residual)

    @torch.library.custom_op("vllm_fl::glm52_rotary_embedding", mutates_args=())
    def rope(
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cache: torch.Tensor,
        head_size: int,
        rotary_dim: int,
        interleaved: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q, k = query.clone(), key.clone()
        return apply_rotary_embedding(
            positions, q, k, head_size, cache, not interleaved, rotary_dim=rotary_dim
        )

    @rope.register_fake
    def rope_fake(positions, query, key, cache, head_size, rotary_dim, interleaved):
        return torch.empty_like(query), torch.empty_like(key)

    def norm_forward(self, x, residual=None):
        if residual is None:
            return norm(x, self.weight, self.variance_epsilon)
        return add_norm(x, residual, self.weight, self.variance_epsilon)

    def silu_forward(self, x):
        return silu(x)

    original_rope = RotaryEmbeddingFL.forward_oot

    def rope_forward(self, positions, query, key=None):
        if key is None:
            return original_rope(self, positions, query, key)
        return rope(
            positions,
            query,
            key,
            self.cos_sin_cache,
            self.head_size,
            self.rotary_dim,
            not self.is_neox_style,
        )

    RMSNormFL.forward_oot = _glm_only(RMSNormFL.forward_oot, norm_forward)
    RMSNormFL.forward_hip = _glm_only(RMSNormFL.forward_hip, norm_forward)
    SiluAndMulFL.forward_oot = _glm_only(SiluAndMulFL.forward_oot, silu_forward)
    RotaryEmbeddingFL.forward_oot = _glm_only(
        RotaryEmbeddingFL.forward_oot, rope_forward
    )
    RMSNormFL._fl_glm52_compiled_patched = True


def _forward_sparse_indexer(self, hidden_states, q_quant, k, weights):
    return self.forward_cuda(hidden_states, q_quant, k, weights)


def patch_sparse_mla_ops():
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers import sparse_attn_indexer as indexer_module

    indexer_cls = indexer_module.SparseAttnIndexer
    if getattr(indexer_cls, "_fl_sparse_indexer_patched", False):
        return
    from vllm_fl.ops.indexer import get_sparse_manager

    manager = get_sparse_manager()
    for name in (
        "indexer_k_quant_and_cache",
        "cp_gather_indexer_k_quant_cache",
        "top_k_per_row_prefill",
        "top_k_per_row_decode",
    ):
        setattr(
            ops,
            name,
            _glm_only(getattr(ops, name), functools.partial(manager.call, name)),
        )
    for name in ("fp8_fp4_mqa_logits", "fp8_fp4_paged_mqa_logits"):
        setattr(
            indexer_module,
            name,
            _glm_only(
                getattr(indexer_module, name), functools.partial(manager.call, name)
            ),
        )
    from vllm_fl.ops.rotary_embedding import apply_rotary_embedding

    original_rotary = ops.rotary_embedding

    @functools.wraps(original_rotary)
    def rotary(
        positions,
        query,
        key,
        head_size,
        cos_sin_cache,
        is_neox,
        rope_dim_offset=0,
        inverse=False,
    ):
        if rope_dim_offset or inverse:
            return original_rotary(
                positions,
                query,
                key,
                head_size,
                cos_sin_cache,
                is_neox,
                rope_dim_offset,
                inverse,
            )
        q, k = apply_rotary_embedding(
            positions, query, key, head_size, cos_sin_cache, is_neox
        )
        query.copy_(q)
        if key is not None:
            key.copy_(k)

    ops.rotary_embedding = _glm_only(original_rotary, rotary)
    indexer_cls.forward = _glm_only(indexer_cls.forward, _forward_sparse_indexer)
    indexer_cls.forward_native = _glm_only(
        indexer_cls.forward_native, _forward_sparse_indexer
    )
    indexer_cls._fl_sparse_indexer_patched = True


def install_sparse_mla_bridges() -> bool:
    """Supply missing CUDA-dispatch indexer operators on empty-extension builds."""
    from vllm.platforms import current_platform

    if current_platform.device_type != "cuda":
        return False
    decode = getattr(torch.ops._C, "top_k_per_row_decode", None)
    if decode is not None and decode.default.has_kernel_for_dispatch_key("CUDA"):
        return False

    from vllm_fl.patches.glm_5_2 import patch_glm5_2_sparse_mla_no_prefill

    patch_glm5_2_sparse_mla_no_prefill()
    patch_compiled_custom_ops()
    patch_sparse_mla_ops()
    return True
