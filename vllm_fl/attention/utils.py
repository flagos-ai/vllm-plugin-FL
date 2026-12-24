from vllm.logger import init_logger

logger = init_logger(__name__)

_KUNLUNXIN_SDPA_QUERY_CHUNK_SIZE = 512


def resolve_vit_flash_attn_func():
    """Return an executable flash_attn_varlen_func for ViT attention, or None.

    Empty vLLM builds stub ``vllm.vllm_flash_attn`` with
    ``flash_attn_varlen_func = None``, so an import succeeding without
    ``ImportError`` does not imply an executable FlashAttention kernel exists.
    """
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        if callable(flash_attn_varlen_func):
            return flash_attn_varlen_func
    except (ImportError, ModuleNotFoundError):
        pass

    try:
        from flash_attn import flash_attn_varlen_func

        if callable(flash_attn_varlen_func):
            return flash_attn_varlen_func
    except (ImportError, ModuleNotFoundError):
        pass

    return None


def is_vit_flash_attn_available() -> bool:
    """Return True only when a callable ViT FlashAttention kernel is available."""
    return resolve_vit_flash_attn_func() is not None


def patch_mm_encoder_attention():
    """
    Patch vllm.attention.layers.mm_encoder_attention.maybe_get_vit_flash_attn_backend
    to support OOT platforms.

    The original implementation imports flash_attn_varlen_func from fa_utils,
    which may not have it defined for OOT platforms. This patch changes the
    FLASH_ATTN branch to resolve a callable implementation from
    vllm.vllm_flash_attn with a fallback to external flash_attn.
    """
    import sys

    import vllm.model_executor.layers.attention.mm_encoder_attention as mm_mod
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    if getattr(current_platform, "vendor_name", None) == "kunlunxin":
        import torch
        import torch.nn.functional as F

        def _apply_chunked_sdpa(q, k, v, scale, enable_gqa):
            """Run exact SDPA while bounding the materialized score matrix."""
            q = q.permute(0, 2, 1, 3)
            k = k.permute(0, 2, 1, 3)
            v = v.permute(0, 2, 1, 3)
            batch_outputs = []
            for batch_idx in range(q.size(0)):
                q_batch = q[batch_idx : batch_idx + 1]
                k_batch = k[batch_idx : batch_idx + 1]
                v_batch = v[batch_idx : batch_idx + 1]
                query_outputs = []
                for start in range(
                    0, q_batch.size(2), _KUNLUNXIN_SDPA_QUERY_CHUNK_SIZE
                ):
                    query_outputs.append(
                        F.scaled_dot_product_attention(
                            q_batch[
                                :,
                                :,
                                start : start + _KUNLUNXIN_SDPA_QUERY_CHUNK_SIZE,
                                :,
                            ],
                            k_batch,
                            v_batch,
                            dropout_p=0.0,
                            scale=scale,
                            enable_gqa=enable_gqa,
                        )
                    )
                batch_outputs.append(torch.cat(query_outputs, dim=2))
            return torch.cat(batch_outputs, dim=0).permute(0, 2, 1, 3)

        def _kunlunxin_forward_sdpa(self, query, key, value, cu_seqlens=None):
            bsz, q_len = query.size()[:2]
            kv_len = key.size(1)
            is_reshaped = query.dim() != 4
            query, key, value = self.view_qkv_to_4d(
                query, key, value, bsz, q_len, kv_len
            )

            if cu_seqlens is None:
                output = _apply_chunked_sdpa(
                    query,
                    key,
                    value,
                    self.scale,
                    self.num_heads > self.num_kv_heads,
                )
            else:
                lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
                outputs = []
                for q_part, k_part, v_part in zip(
                    torch.split(query, lengths, dim=1),
                    torch.split(key, lengths, dim=1),
                    torch.split(value, lengths, dim=1),
                ):
                    outputs.append(
                        _apply_chunked_sdpa(
                            q_part,
                            k_part,
                            v_part,
                            self.scale,
                            self.num_heads > self.num_kv_heads,
                        )
                    )
                output = torch.cat(outputs, dim=1)

            if is_reshaped:
                output = output.reshape(bsz, q_len, -1)
            return output

        mm_mod.MMEncoderAttention._forward_sdpa = _kunlunxin_forward_sdpa
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.mm_encoder_attention import (
            forward_mm_attention,
        )

        mm_mod.MMEncoderAttention.forward_oot = forward_mm_attention
        logger.info_once(
            "Using query-chunked Torch SDPA for Kunlunxin MM encoder attention "
            "(chunk_size=%d).",
            _KUNLUNXIN_SDPA_QUERY_CHUNK_SIZE,
        )

    fa_func = resolve_vit_flash_attn_func()
    if fa_func is not None:
        vllm_fa_mod = sys.modules.get("vllm.vllm_flash_attn")
        if vllm_fa_mod is not None and not callable(
            getattr(vllm_fa_mod, "flash_attn_varlen_func", None)
        ):
            vllm_fa_mod.flash_attn_varlen_func = fa_func

    # PlatformFL is registered as an OOT platform, so CustomOp would otherwise
    # bind MMEncoderAttention to forward_oot -> forward_native (Torch SDPA).
    # Only bind NVIDIA to forward_cuda when an executable FlashAttention kernel
    # is actually available; empty builds without FA must stay on the native
    # SDPA path instead of entering _forward_fa with flash_attn_varlen_func=None.
    if (
        current_platform.is_cuda()
        and getattr(current_platform, "vendor_name", None) != "kunlunxin"
        and fa_func is not None
    ):
        mm_mod.MMEncoderAttention.forward_oot = mm_mod.MMEncoderAttention.forward_cuda

    def _patched_maybe_get_vit_flash_attn_backend(attn_backend):
        if attn_backend == AttentionBackendEnum.FLASH_ATTN:
            func = resolve_vit_flash_attn_func()
            if func is not None:
                logger.info_once("Using FlashAttention for vit attention")
            return func
        elif attn_backend == AttentionBackendEnum.ROCM_AITER_FA:
            from aiter import flash_attn_varlen_func

            return flash_attn_varlen_func
        else:
            return None

    mm_mod.maybe_get_vit_flash_attn_backend = _patched_maybe_get_vit_flash_attn_backend


def patch_oot_apply_rotary_emb():
    """Bind ApplyRotaryEmb to FL dispatch before model construction."""

    from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

    from vllm_fl.ops.rotary_embedding import apply_rotary_emb_dispatch

    ApplyRotaryEmb.forward_oot = apply_rotary_emb_dispatch
    logger.info_once("Routing ApplyRotaryEmb through FL dispatch")
