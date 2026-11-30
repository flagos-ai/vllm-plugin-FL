# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BAAI. All rights reserved.

# Fuse SiLU-and-mul into the gate/up projection of Llama-style MLPs on MetaX.
#
# The traced layer runs gate_up_proj as an external GEMM and SiluAndMul as a separate
# inductor kernel that re-reads the [M, 2 * intermediate] GEMM output. LlamaMLP.forward is
# patched to call torch.ops.vllm.fl_gate_up_silu (one GEMM with the activation in its
# epilogue, bit-identical output, see impl/fused_gate_up.py). Only plain, unquantized,
# bias-free, single-rank SiLU MLPs take this path; everything else runs the original
# forward. VLLM_FL_METAX_FUSED_GATE_UP=0 disables it.

import os

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models import llama as _llama

from vllm_fl.dispatch.backends.vendor.metax.impl.fused_gate_up import register_fused_gate_up_ops

_ENABLED = os.environ.get("VLLM_FL_METAX_FUSED_GATE_UP", "1").lower() not in ("0", "false")
_orig_init = _llama.LlamaMLP.__init__
_orig_forward = _llama.LlamaMLP.forward
logger = init_logger(__name__)


def _fusion_conditions(mlp) -> dict:
    gate_up = mlp.gate_up_proj
    weight = getattr(gate_up, "weight", None)
    return {
        "silu_and_mul": isinstance(mlp.act_fn, SiluAndMul),
        "unquantized": isinstance(getattr(gate_up, "quant_method", None), UnquantizedLinearMethod),
        "no_bias": getattr(gate_up, "bias", None) is None,
        "single_rank": getattr(gate_up, "tp_size", 1) == 1,
        "two_equal_halves": list(getattr(gate_up, "output_sizes", [])) == [weight.shape[0] // 2] * 2
        if weight is not None else False,
    }


def _patched_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    conds = _fusion_conditions(self)
    # evaluated once at construction (outside tracing); forward only reads this flag
    self.fl_fused_gate_up = all(conds.values())
    if not self.fl_fused_gate_up:
        logger.info_once("MetaX fused gate/up SiLU disabled for LlamaMLP: %s",
                         str(sorted(k for k, v in conds.items() if not v)))
    else:
        logger.info_once("MetaX fused gate/up SiLU enabled for LlamaMLP")


def _fused_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not (self.fl_fused_gate_up and x.dim() == 2 and x.dtype in (torch.float16, torch.bfloat16)):
        return _orig_forward(self, x)
    x = torch.ops.vllm.fl_gate_up_silu(x, self.gate_up_proj.weight)
    x, _ = self.down_proj(x)
    return x


if _ENABLED:
    register_fused_gate_up_ops()
    _llama.LlamaMLP.__init__ = _patched_init
    _llama.LlamaMLP.forward = _fused_forward
