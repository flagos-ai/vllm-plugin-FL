"""Portable MLA prefill backend for MUSA.

vLLM 0.32 selects MLA prefill implementations from a CUDA-oriented registry
(``FLASH_ATTN`` / ``FLASHINFER`` / ``TRTLLM_RAGGED`` / ``TOKENSPEED_MLA``).
None of them is importable on MUSA, so dense MLA layers abort during
construction::

    ValueError: No valid MLA prefill backend found with
    MLAPrefillSelectorConfig(...). Reasons: {FLASH_ATTN: [ImportError]}.

MLA decode already runs on MUSA through vLLM's ``TRITON_MLA`` backend; only the
prefill half is missing. This module fills that gap:

* ``run_prefill_new_tokens`` uses ``torch.nn.functional.scaled_dot_product_attention``
  per request (causal, memory-efficient), which avoids materialising the
  ``[heads, seq, seq]`` score matrix.
* Everything else is inherited from vLLM's device-agnostic PyTorch
  implementation (``CPUSDPAMLAPrefillBackend``); the context-chunk path needs
  softmax LSE, so it materialises the score matrix.

Remove this module once vLLM ships a portable/Triton MLA prefill backend that
runs on MUSA, or once flash-attn publishes a MUSA build.
"""

import torch
import torch.nn.functional as F

from vllm.v1.attention.backends.mla.prefill.cpu_sdpa import (
    CPUSDPAMLAPrefillBackend,
)


class MusaSDPAMLAPrefillBackend(CPUSDPAMLAPrefillBackend):
    """MLA prefill for MUSA built on PyTorch SDPA.

    The prefill pass is small relative to decode in production, so correctness
    and device portability take priority over kernel-level performance.
    """

    @staticmethod
    def get_name() -> str:
        return "MUSA_SDPA_MLA"

    def run_prefill_new_tokens(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        return_softmax_lse: bool,
        out: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_softmax_lse:
            # LSE is only requested by the chunked-context merge, which needs
            # the explicit softmax path.
            return super().run_prefill_new_tokens(
                q, k, v, return_softmax_lse, out=out, output_scale=output_scale
            )
        if output_scale is not None:
            raise NotImplementedError(
                "MUSA MLA prefill backend does not support fused quantized output"
            )

        query_start_loc = self._prefill_metadata.query_start_loc
        num_reqs = query_start_loc.numel() - 1
        chunks: list[torch.Tensor] = []
        for r in range(num_reqs):
            start = int(query_start_loc[r])
            end = int(query_start_loc[r + 1])
            # q/k/v are ragged and share the same row range for new tokens, so
            # a square causal mask per request is correct here. Run in float32
            # like the upstream CPU backend so fp16/bf16 follow the same
            # numerical path.
            q_r = q[start:end].transpose(0, 1).float().unsqueeze(0)
            k_r = k[start:end].transpose(0, 1).float().unsqueeze(0)
            v_r = v[start:end].transpose(0, 1).float().unsqueeze(0)
            o_r = F.scaled_dot_product_attention(q_r, k_r, v_r, is_causal=True)
            chunks.append(o_r.squeeze(0).transpose(0, 1).to(v.dtype))

        result = torch.cat(chunks, dim=0)
        if out is not None:
            out.copy_(result)
            return out
        return result
