"""Hygon vendor backend for vLLM-FL."""

from __future__ import annotations

import os
import shutil

import torch

from vllm_fl.dispatch.backends.base import Backend


class HygonBackend(Backend):
    """Operators and backend selection for the Hygon vendor backend."""

    _available: bool | None = None

    @property
    def name(self) -> str:
        return "hygon"

    @property
    def vendor(self) -> str | None:
        return "hygon"

    def is_available(self) -> bool:
        if HygonBackend._available is not None:
            return HygonBackend._available

        try:
            from vllm.platforms import current_platform

            if getattr(current_platform, "vendor_name", "").lower() == "hygon":
                HygonBackend._available = True
                return True
        except Exception:
            pass

        if os.environ.get("GEMS_VENDOR", "").strip().lower() == "hygon":
            HygonBackend._available = True
            return True

        # Some installations expose both management commands.
        HygonBackend._available = bool(
            shutil.which("hy-smi") and shutil.which("rocm-smi")
        )
        return HygonBackend._available

    def silu_and_mul(self, obj, x: torch.Tensor):
        from .impl.activation import silu_and_mul_hygon

        return silu_and_mul_hygon(obj, x)

    def gelu_and_mul(self, obj, x: torch.Tensor):
        from .impl.activation import gelu_and_mul_hygon

        return gelu_and_mul_hygon(obj, x)

    def rms_norm(self, obj, x: torch.Tensor, residual=None):
        from .impl.normalization import rms_norm_hygon

        return rms_norm_hygon(obj, x, residual)

    def rotary_embedding(
        self,
        obj,
        query: torch.Tensor,
        key: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_interleaved: bool = False,
        inplace: bool = True,
    ):
        from .impl.rotary import rotary_embedding_hygon

        return rotary_embedding_hygon(
            obj,
            query,
            key,
            cos,
            sin,
            position_ids,
            rotary_interleaved=rotary_interleaved,
            inplace=inplace,
        )

    def attention_backend(self, use_mla: bool = False, use_sparse: bool = False) -> str:
        """Select an attention backend backed by installed Hygon operators."""
        from vllm.v1.attention.backends.registry import (
            AttentionBackendEnum,
            register_backend,
        )

        from vllm_fl.dispatch.capabilities import get_vendor_operator

        if use_sparse:
            if not use_mla:
                raise ValueError("use_sparse=True requires use_mla=True")
            raise NotImplementedError(
                "Hygon has no integrated sparse MLA attention backend"
            )
        if use_mla:
            from vllm._aiter_ops import rocm_aiter_ops

            if not rocm_aiter_ops.is_mla_enabled() or not all(
                callable(get_vendor_operator("aiter", name))
                for name in (
                    "get_mla_metadata_info_v1",
                    "get_mla_metadata_v1",
                    "mla_decode_fwd",
                )
            ):
                raise NotImplementedError(
                    "Hygon MLA requires vLLM-compatible AITER MLA operators"
                )
            return AttentionBackendEnum.ROCM_AITER_MLA.get_path()

        if not callable(
            get_vendor_operator(
                "aiter.ops.triton.unified_attention", "unified_attention"
            )
        ):
            raise NotImplementedError(
                "Hygon attention requires AITER unified_attention"
            )
        if not callable(get_vendor_operator("lightop", "reshape_and_cache_cuda")):
            raise NotImplementedError(
                "Hygon attention requires LightOp reshape_and_cache_cuda"
            )
        backend = AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN
        register_backend(
            backend,
            class_path="vllm_fl.dispatch.backends.vendor.hygon.impl.attention.HygonAttentionBackend",
        )
        return backend.get_path()

    def moe_align_block_size(
        self,
        topk_ids,
        block_size: int,
        num_experts: int,
        expert_map=None,
        pad_sorted_ids: bool = False,
        ignore_invalid_experts: bool = False,
    ):
        from .impl.fused_moe import moe_align_block_size_hygon

        return moe_align_block_size_hygon(
            topk_ids,
            block_size,
            num_experts,
            expert_map,
            pad_sorted_ids,
            ignore_invalid_experts,
        )

    def moe_sum(self, inp, out):
        from .impl.fused_moe import moe_sum_hygon

        return moe_sum_hygon(inp, out)

    def topk_softmax(
        self,
        topk_weights,
        topk_indices,
        token_expert_indices,
        gating_output,
        renormalize=False,
    ):
        from .impl.fused_moe import topk_softmax_hygon

        return topk_softmax_hygon(
            topk_weights,
            topk_indices,
            token_expert_indices,
            gating_output,
            renormalize,
        )

    def grouped_topk(
        self,
        scores,
        n_group,
        topk_group,
        topk,
        renormalize,
        routed_scaling_factor,
        bias,
        scoring_func=0,
    ):
        from .impl.fused_moe import grouped_topk_hygon

        return grouped_topk_hygon(
            scores,
            n_group,
            topk_group,
            topk,
            renormalize,
            routed_scaling_factor,
            bias,
            scoring_func,
        )

    def fused_moe_wna16(
        self,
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
        from .impl.wna16 import fused_moe_wna16

        return fused_moe_wna16(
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
