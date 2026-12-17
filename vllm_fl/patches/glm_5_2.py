# Copyright (c) 2026 BAAI. All rights reserved.
"""GLM-5.2 compatibility for vLLM 0.24."""

import contextvars
import functools
import inspect

import torch


def uses_shared_glm_indexer(vllm_config):
    hf = getattr(getattr(vllm_config, "model_config", None), "hf_config", None)
    return getattr(hf, "model_type", None) == "glm_moe_dsa" and (
        (getattr(hf, "index_topk_freq", None) or 1) > 1
        or "shared" in (getattr(hf, "indexer_types", None) or ())
        or getattr(hf, "index_share_for_mtp_iteration", False)
    )


def patch_glm5_2_sparse_mla_no_prefill():
    # v0.24 constructs a dense prefill backend even when all rows use sparse MQA.
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.attention import mla_attention as mla

    from vllm_fl.attention.sparse_mla import (
        SparseMLAFLBackend,
        SparseMLAFLIndexerBackend,
    )

    init = mla.MLAAttention.__init__
    if getattr(init, "_fl_sparse_prefill", False):
        return
    signature = inspect.signature(init)
    sparse_init = contextvars.ContextVar("glm52_sparse_init", default=False)
    select = mla.get_mla_prefill_backend

    class _SparsePrefill:
        # Sparse rows are executed by forward_mqa. v0.24 only consults this
        # object for fused output quantization, which this backend cannot serve.
        def __init__(self, **kwargs):
            pass

        @staticmethod
        def supports_quant_output(quant_key):
            raise NotImplementedError(
                "GLM sparse MLA requires unquantized attention output"
            )

    @functools.wraps(select)
    def select_prefill(config):
        if sparse_init.get() and uses_shared_glm_indexer(config):
            return _SparsePrefill
        return select(config)

    @functools.wraps(init)
    def init_attention(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        config = get_current_vllm_config_or_none()
        cache = bound.arguments.get("cache_config")
        use_fl = (
            bound.arguments.get("use_sparse", False)
            and bound.arguments.get("attn_backend") is None
            and uses_shared_glm_indexer(config)
            and getattr(config.attention_config, "backend", None) is None
            and getattr(cache, "cache_dtype", "auto")
            in SparseMLAFLBackend.supported_kv_cache_dtypes
        )
        if use_fl:
            bound.arguments["attn_backend"] = SparseMLAFLBackend
            indexer = bound.arguments.get("indexer")
            if indexer is not None:
                # The dispatched RoPE returns rotated tensors, including on HIP.
                indexer.is_inplace_rope = False
                indexer.k_cache.get_attn_backend = lambda: SparseMLAFLIndexerBackend
        token = sparse_init.set(use_fl)
        try:
            init(*bound.args, **bound.kwargs)
        finally:
            sparse_init.reset(token)

    init_attention._fl_sparse_prefill = True
    mla.MLAAttention.__init__ = init_attention
    mla.get_mla_prefill_backend = select_prefill


def _get_moe_router_dtype(config, torch_module):
    """Mirror vLLM PR #47410's router-dtype resolution."""
    router_dtype = getattr(config, "moe_router_dtype", None)
    if getattr(config, "model_type", None) == "glm_moe_dsa":
        # Older GLM-5/5.2 configs require FP32 routing even when the field is
        # absent. New GLM-5.2 configs normally set it to ``"float32"``.
        return torch_module.float32
    if router_dtype == "float32":
        return torch_module.float32
    return None


def patch_glm5_2_router_fp32() -> None:
    """Backport vLLM PR #47410 for GLM-5.2 BF16 and INT4 models.

    The patch scopes GateLinear changes to a DeepseekV2MoE construction whose
    config resolves to an FP32 router. Expert weights continue to use the
    quantization method selected by vLLM.
    """
    from vllm.model_executor.layers.fused_moe.router.gate_linear import (
        GateLinear,
    )
    from vllm.model_executor.models import deepseek_v2

    # vLLM main/v0.25+ contains the upstream implementation. Do not wrap it
    # again after the plugin dependency is upgraded.
    if hasattr(deepseek_v2, "_get_moe_router_dtype"):
        return

    moe_class = deepseek_v2.DeepseekV2MoE
    if getattr(moe_class, "_fl_glm5_2_router_patched", False):
        return

    router_init = contextvars.ContextVar(
        "vllm_fl_glm5_2_router_init",
        default=None,
    )
    original_gate_init = GateLinear.__init__
    original_set_out_dtype = GateLinear.set_out_dtype
    original_moe_init = moe_class.__init__

    @functools.wraps(original_gate_init)
    def patched_gate_init(self, *args, **kwargs):
        router_dtype = router_init.get()
        if router_dtype is not None:
            kwargs["params_dtype"] = router_dtype
            kwargs["out_dtype"] = router_dtype
            kwargs["force_fp32_compute"] = router_dtype == torch.float32

        result = original_gate_init(self, *args, **kwargs)
        if router_dtype == torch.float32:
            # PR #47410 restricts the DSV3 router kernel to BF16 weights.
            # vLLM 0.24 lacks that guard, so disable it for this FP32 gate.
            self.allow_dsv3_router_gemm = False

        return result

    @functools.wraps(original_set_out_dtype)
    def patched_set_out_dtype(self, out_dtype):
        if router_init.get() is not None and self.out_dtype is not None:
            # The old ROCm/AITER branch sets the dtype a second time. PR
            # #47410 adds an ``out_dtype is None`` guard around that call.
            return None
        return original_set_out_dtype(self, out_dtype)

    @functools.wraps(original_moe_init)
    def patched_moe_init(self, config, *args, **kwargs):
        router_dtype = _get_moe_router_dtype(config, torch)
        token = router_init.set(router_dtype)
        try:
            result = original_moe_init(self, config, *args, **kwargs)
            self.router_dtype = router_dtype
            return result
        finally:
            router_init.reset(token)

    GateLinear.__init__ = patched_gate_init
    GateLinear.set_out_dtype = patched_set_out_dtype
    moe_class.__init__ = patched_moe_init
    moe_class._fl_glm5_2_router_patched = True


def patch_glm5_2_grammar_stop_tokens() -> None:
    """Keep GLM's turn terminators available to structured decoding."""
    from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend

    if getattr(XgrammarBackend, "_fl_glm5_2_stop_tokens_patched", False):
        return

    original_init = XgrammarBackend.__post_init__

    @functools.wraps(original_init)
    def grammar_init(self):
        original_init(self)
        if not uses_shared_glm_indexer(self.vllm_config):
            return

        eos_tokens = self.vllm_config.model_config.hf_config.eos_token_id
        if isinstance(eos_tokens, int):
            eos_tokens = [eos_tokens]
        if not eos_tokens:
            return

        import xgrammar as xgr

        import vllm.envs as envs

        # The tokenizer only declares endoftext, while GLM also ends turns
        # with user/observation tokens. Masking these forces repeated calls.
        stop_tokens = list(dict.fromkeys([self.tokenizer.eos_token_id, *eos_tokens]))
        tokenizer_info = xgr.TokenizerInfo.from_huggingface(
            self.tokenizer,
            vocab_size=self.vocab_size,
            stop_token_ids=stop_tokens,
        )
        self.compiler = xgr.GrammarCompiler(
            tokenizer_info,
            max_threads=8,
            cache_enabled=True,
            cache_limit_bytes=envs.VLLM_XGRAMMAR_CACHE_MB * 1024 * 1024,
        )

    XgrammarBackend.__post_init__ = grammar_init
    XgrammarBackend._fl_glm5_2_stop_tokens_patched = True


def register_glm_5_2() -> None:
    """Register the GLM model and its tokenizer compatibility on every FL platform."""
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "GlmMoeDsaForCausalLM", "vllm_fl.models.glm_5_2:GlmMoeDsaFLForCausalLM"
    )
    patch_glm5_2_grammar_stop_tokens()
