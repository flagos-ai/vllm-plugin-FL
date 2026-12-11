"""Portable MLA prefill backend for MUSA.

vLLM 0.32 selects MLA prefill implementations from a CUDA-oriented registry
(``FLASH_ATTN`` / ``FLASHINFER`` / ``TRTLLM_RAGGED`` / ``TOKENSPEED_MLA``).
None of them is importable on MUSA, so dense MLA layers abort during
construction::

    ValueError: No valid MLA prefill backend found with
    MLAPrefillSelectorConfig(...). Reasons: {FLASH_ATTN: [ImportError]}.

MLA decode already runs on MUSA through vLLM's ``TRITON_MLA`` backend; only the
prefill half is missing. This module fills that gap by registering vLLM's
device-agnostic PyTorch implementation (``CPUSDPAMLAPrefillBackend``) under a
MUSA name.

``F.scaled_dot_product_attention`` is deliberately not used: MLA keeps
``qk_head_dim = qk_nope_head_dim + qk_rope_head_dim`` (576 for DeepSeek-V2)
while ``v_head_dim = kv_lora_rank`` (512), and torch_musa 2.9.1 aborts on that
pair with ``RuntimeError: MuDNNMathSDPAFwd MUDNN failed in: Run SDPA Math FWD``
in both its flash and math engines. The inherited dense path handles arbitrary
``qk``/``v`` dimensions because it materialises the score matrix.

Remove this module once vLLM ships a portable/Triton MLA prefill backend that
runs on MUSA, or once flash-attn publishes a MUSA build.
"""

from vllm.v1.attention.backends.mla.prefill.cpu_sdpa import (
    CPUSDPAMLAPrefillBackend,
)


class MusaSDPAMLAPrefillBackend(CPUSDPAMLAPrefillBackend):
    """MLA prefill for MUSA built on vLLM's dense PyTorch implementation.

    The prefill pass is small relative to decode in production, so correctness
    and device portability take priority over kernel-level performance.
    """

    @staticmethod
    def get_name() -> str:
        return "MUSA_SDPA_MLA"
