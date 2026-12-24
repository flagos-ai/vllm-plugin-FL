"""Fuse gated NeoX attention input preparation with BF16 KV writes on Iluvatar."""

from types import MethodType

import torch

from vllm.forward_context import is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

from ..impl.attention import IluvatarPagedAttentionBackend
from ..impl.fused_qk_norm_rope_cache import fused_qk_rmsnorm_rope_cache

logger = init_logger(__name__)


def _install_on_layer(module: Qwen3NextAttention) -> None:
    original = module.forward
    q_weight = (module.q_norm.weight.float() + 1).contiguous()
    k_weight = (module.k_norm.weight.float() + 1).contiguous()

    def forward(self, positions, hidden_states):
        layer = self.attn
        if not is_forward_context_available():
            return original(positions, hidden_states)
        metadata, _, cache, slots = get_attention_context(layer.layer_name)
        if (
            not isinstance(metadata, TritonAttentionMetadata)
            or getattr(metadata, "use_cascade", False)
            or metadata.causal is not True
            or getattr(metadata, "sinks", None) is not None
            or getattr(metadata, "mm_prefix_range", None) is not None
            or getattr(metadata, "mm_prefix_range_tensor", None) is not None
            or slots is None
            or slots.ndim != 1
            or slots.stride(0) != 1
            or cache.ndim != 4
            or cache.shape[1:] != (self.num_kv_heads, 16, 2 * self.head_dim)
            or cache.stride(-1) != 1
            or cache.dtype != torch.bfloat16
            or hidden_states.dtype != torch.bfloat16
            or positions.ndim not in (1, 2)
            or positions.stride(-1) != 1
            or positions.shape[-1] != hidden_states.shape[0]
            or slots.numel() != hidden_states.shape[0]
        ):
            return original(positions, hidden_states)

        qkv, _ = self.qkv_proj(hidden_states)
        if qkv.dtype != torch.bfloat16 or qkv.stride(-1) != 1:
            query, key, value, gate = self._project_qkv_gate(qkv, positions)
            attention_output = self.attn(query, key, value)
            if gate is not None:
                attention_output = attention_output * torch.sigmoid(gate)
            output, _ = self.o_proj(attention_output)
            return output
        q_gate, key, value = qkv.split(
            [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
        )
        key_cache, value_cache = cache.transpose(1, 2).split(self.head_dim, dim=-1)
        query, gate = fused_qk_rmsnorm_rope_cache(
            q_gate,
            key,
            q_weight,
            k_weight,
            self.rotary_emb.cos_sin_cache,
            positions[0] if positions.ndim == 2 else positions,
            self.q_norm.variance_epsilon,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.rotary_emb.rotary_dim,
            value,
            key_cache,
            value_cache,
            slots,
        )
        logger.info_once("Using Iluvatar fused RoPE and BF16 cache write.")
        attention_output = self.attn(query, None, None) * torch.sigmoid(gate)
        output, _ = self.o_proj(attention_output)
        return output

    module.forward = MethodType(forward, module)


@torch.no_grad()
def install_fused_rope_cache(model, model_config) -> None:
    multimodal = model_config.multimodal_config
    if multimodal is not None and not multimodal.language_model_only:
        return
    for module in model.modules():
        if (
            type(module) is Qwen3NextAttention
            and module.attn_output_gate
            and module.dual_chunk_attention_config is None
            and module.attn.attn_backend is IluvatarPagedAttentionBackend
            and module.attn.impl._fl_layer_ok
            and module.attn.kv_sharing_target_layer_name is None
            and isinstance(module.q_norm, GemmaRMSNorm)
            and isinstance(module.k_norm, GemmaRMSNorm)
            and module.q_norm.variance_epsilon == module.k_norm.variance_epsilon
            and getattr(module.rotary_emb, "is_neox_style", False)
            and 0 < module.rotary_emb.rotary_dim <= module.head_dim
            and module.rotary_emb.rotary_dim % 2 == 0
            and module.rotary_emb.cos_sin_cache.stride(-1) == 1
        ):
            _install_on_layer(module)
