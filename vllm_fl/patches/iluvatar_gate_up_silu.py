"""Guarded LlamaMLP fusion prototype; not installed by importing this module."""
from vllm.logger import init_logger
import os

import torch
import triton

from .iluvatar_gate_up_silu_kernels import activation_reference, fused_gate_up

logger = init_logger("vllm.astra_gate_up_silu")
_ENABLED = os.environ.get('VLLM_FL_ILUVATAR_GATE_UP_SILU', '1') != '0'
_ORIGINAL_FORWARD = None
_LAYER_TYPE = None
_METHOD_TYPE = None
_ACTIVATION_TYPE = None


# ASTRA-S16: decode-size fused route, on by default (VLLM_FL_ILUVATAR_GATE_UP_DECODE=0 restores the S9 routing).
_DECODE_FUSED = os.environ.get('VLLM_FL_ILUVATAR_GATE_UP_DECODE', '1') == '1'


def _decode_config(m: int):
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps) for 17 <= m <= 128 from the gate_up_decode_20261101 sweep."""
    if m <= 32:
        return 32, 128, 32, 8
    if m <= 64:
        return 64, 128, 32, 4
    return 128, 64, 64, 8


def route_for_m(m: int) -> str:
    if 257 <= m <= 384:
        return 'fused_small'
    if 385 <= m <= 2048:
        return 'fused_large'
    return 's7_fallback'


def gate_up_silu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Runtime shape dispatch resides inside this op, not in the traced model."""
    assert x.ndim == 2 and x.shape[1] == 2048 and x.is_contiguous()
    assert x.dtype == weight.dtype == torch.bfloat16
    assert tuple(weight.shape) == (12288, 2048) and weight.is_contiguous()
    m = x.shape[0]
    out = torch.empty((m, 6144), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    if 257 <= m <= 2048:
        bm, warps = (128, 8) if m <= 384 else (256, 16)
        # The upper half is a view into the existing model weight, never a copy.
        b = weight.t()
        upper = weight[6144:].t()
        fused_gate_up[(triton.cdiv(m, bm) * 48,)](
            x, b, upper, out, m, 2048, 2048, 6144,
            bm, 128, 32, 4, num_warps=warps, num_stages=2)
    elif _DECODE_FUSED and 17 <= m <= 128:
        # ASTRA-S16: decode-size launch of the same fused kernel (gate_up_decode_20261101 / sampling_tp1d_20261101:
        # bitwise equal to the mm + activation fallback, 1.03-1.09x at M 17-128); M <= 16 and 129..256 keep the
        # fallback (equal or faster there).
        bm, bn, bk, warps = _decode_config(m)
        fused_gate_up[(triton.cdiv(m, bm) * triton.cdiv(6144, bn),)](
            x, weight.t(), weight[6144:].t(), out, m, 2048, 2048, 6144,
            bm, bn, bk, 4, num_warps=warps, num_stages=2)
    else:
        from flag_gems import mm
        merged = mm(x, weight.t())
        activation_reference[(triton.cdiv(m * 6144, 512),)](
            merged, out, m * 6144, 512, num_warps=4, num_stages=1)
    return out


def gate_up_silu_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.empty((x.shape[0], weight.shape[0] // 2), dtype=x.dtype, device=x.device)


def compatible(mlp, x) -> bool:
    layer = mlp.gate_up_proj
    from vllm import envs
    return (
        not envs.VLLM_BATCH_INVARIANT
        and type(layer) is _LAYER_TYPE
        and type(layer.quant_method) is _METHOD_TYPE
        and isinstance(mlp.act_fn, _ACTIVATION_TYPE)
        and layer.tp_size == 1 and layer.bias is None and layer.return_bias
        and not layer._forward_hooks and not layer._forward_pre_hooks
        and not mlp.act_fn._forward_hooks and not mlp.act_fn._forward_pre_hooks
        and x.device.type == 'cuda' and x.dtype == torch.bfloat16
        and x.ndim == 2 and x.shape[1] == 2048 and x.is_contiguous()
        and layer.weight.dtype == x.dtype
        and tuple(layer.weight.shape) == (12288, 2048)
        and layer.weight.is_contiguous()
    )


def patched_forward(self, x):
    if _ENABLED and compatible(self, x):
        activated = torch.ops.vllm.fl_iluvatar_gate_up_silu(x, self.gate_up_proj.weight)
        output, _ = self.down_proj(activated)
        return output
    return _ORIGINAL_FORWARD(self, x)


def install() -> bool:
    """Idempotent installation; a no-op (returns False) on non-Iluvatar platforms."""
    global _ORIGINAL_FORWARD, _LAYER_TYPE, _METHOD_TYPE, _ACTIVATION_TYPE
    from vllm.platforms import current_platform
    if getattr(current_platform, 'vendor_name', None) != 'iluvatar':
        return False
    from vllm.model_executor.models.llama import LlamaMLP
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear, UnquantizedLinearMethod
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.utils.torch_utils import direct_register_custom_op
    if hasattr(LlamaMLP, '_astra_gate_up_silu_original'):
        return True
    if not hasattr(torch.ops.vllm, 'fl_iluvatar_gate_up_silu'):
        direct_register_custom_op('fl_iluvatar_gate_up_silu', gate_up_silu,
                                  fake_impl=gate_up_silu_fake, mutates_args=[])
    _LAYER_TYPE = MergedColumnParallelLinear
    _METHOD_TYPE = UnquantizedLinearMethod
    _ACTIVATION_TYPE = SiluAndMul
    _ORIGINAL_FORWARD = LlamaMLP.forward
    LlamaMLP._astra_gate_up_silu_original = _ORIGINAL_FORWARD
    LlamaMLP.forward = patched_forward
    logger.info('Iluvatar guarded gate/up SiLU fusion patch installed')
    if _DECODE_FUSED:
        logger.info('Iluvatar gate/up SiLU decode-size fused route active (17 <= M <= 128)')
    return True
