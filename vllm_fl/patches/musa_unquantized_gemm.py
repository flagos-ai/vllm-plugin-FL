# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Route bias GEMMs through ``aten::addmm`` on MUSA.

Why this patch exists
---------------------
``vllm.model_executor.layers.utils.default_unquantized_gemm`` is
``F.linear(x, weight, bias)``. With a 3-D activation (tokens, hidden) it
decomposes into ``aten::mm`` followed by a full-size ``aten::add`` of the bias,
i.e. two kernels and one extra round trip over an ``[M, N]`` bf16 tensor.

Flattening the token dimensions turns the same computation into a single
``aten::addmm`` with the bias folded into the GEMM epilogue. The vendor image
already executes exactly that op, so this keeps S5000 output aligned with the
reference implementation while removing one kernel per bias GEMM (51 sites in
Qwen3-VL-Embedding-8B).

Scope
-----
MUSA only; idempotent; falls back to the original helper for every shape it
does not handle (no bias, non-2-D-flattenable input, non-fp16/bf16 dtypes).
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_installed = False


def apply_musa_unquantized_gemm_patch() -> bool:
    """Install the flatten+addmm helper. Idempotent and MUSA-scoped."""

    global _installed
    if _installed:
        return True

    try:
        import torch
        from vllm.platforms import current_platform

        if getattr(current_platform, "device_type", "") != "musa":
            return False

        from vllm.model_executor.layers import utils as layers_utils
    except ImportError as exc:  # pragma: no cover - vLLM always ships these
        logger.debug("unquantized gemm patch unavailable: %s", exc)
        return False

    original = getattr(layers_utils, "default_unquantized_gemm", None)
    if original is None or getattr(original, "_fl_bias_addmm", False):
        _installed = True
        return True

    def default_unquantized_gemm(layer, x, weight, bias=None):
        if (
            bias is not None
            and x.device.type == "musa"
            and x.dim() > 2
            and weight.dim() == 2
            and x.dtype in (torch.float16, torch.bfloat16)
            and x.dtype == weight.dtype
            and weight.device == x.device
            and x.shape[-1] == weight.shape[-1]
            and bias.device == x.device
            and bias.dtype == x.dtype
            and bias.dim() == 1
            and bias.shape[0] == weight.shape[0]
            and bias.is_contiguous()
        ):
            shape = x.shape
            flat = x.reshape(-1, shape[-1])
            out = torch.addmm(bias, flat, weight.t())
            return out.view(*shape[:-1], out.shape[-1])
        return original(layer, x, weight, bias)

    default_unquantized_gemm._fl_bias_addmm = True
    default_unquantized_gemm._fl_original = original
    layers_utils.default_unquantized_gemm = default_unquantized_gemm
    _installed = True
    logger.info("Bias GEMMs on MUSA now use aten::addmm")
    return True


def unapply_musa_unquantized_gemm_patch() -> bool:
    """Restore the upstream helper when a profile is no longer active."""
    global _installed
    try:
        from vllm.model_executor.layers import utils as layers_utils
    except ImportError:
        _installed = False
        return False

    current = getattr(layers_utils, "default_unquantized_gemm", None)
    original = getattr(current, "_fl_original", None)
    if not getattr(current, "_fl_bias_addmm", False) or original is None:
        _installed = False
        return False

    layers_utils.default_unquantized_gemm = original
    _installed = False
    logger.info("Restored vLLM default_unquantized_gemm on MUSA")
    return True


__all__ = [
    "apply_musa_unquantized_gemm_patch",
    "unapply_musa_unquantized_gemm_patch",
]
