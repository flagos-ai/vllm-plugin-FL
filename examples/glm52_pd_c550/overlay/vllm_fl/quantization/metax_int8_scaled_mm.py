# SPDX-License-Identifier: Apache-2.0
"""MetaX mctlass dispatch for GLM-5.2 decode INT8 scaled matrix multiply."""

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.scaled_mm.triton import (
    TritonInt8ScaledMMLinearKernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    is_weak_contiguous,
    scaled_mm_kernel,
)
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_MCTLLASS_SCALED_GEMM = None

_MCTLLASS_M25_SHAPES = {
    (6144, 2624),
    (2048, 1024),
    (1024, 6144),
    (2048, 4096),
    (6144, 256),
    (6144, 1536),
    (768, 6144),
}
_MCTLLASS_M64_SHAPES = {
    (6144, 2624),
    (6144, 256),
    (6144, 1536),
}
# GLM-5.2 linear shapes (K, N) at the M1/M7/M8/M14/M25 decode steps.
_GLM52_DECODE_SHAPES = {
    (6144, 2624),
    (2048, 1024),
    (1024, 6144),
    (2048, 4096),
    (6144, 256),
    (128, 6144),
    (6144, 1536),
    (768, 6144),
}


def _glm52_decode_launch(m, k, n):
    """Measured tile and launch options for M1/M7/M8/M14/M25, or None."""
    if m not in (1, 7, 8, 14, 25) or (k, n) not in _GLM52_DECODE_SHAPES:
        return None
    tile = (16, 32, 64)
    if m in (7, 8):
        if (m, k, n) in {(7, 1024, 6144), (8, 768, 6144)}:
            tile = (16, 64, 64)
        meta = {"num_warps": 2, "num_stages": 2}
        if m == 7 and (k, n) == (128, 6144):
            meta = {"num_warps": 1, "num_stages": 2}
        return tile, meta
    if m == 14 and (k, n) == (2048, 4096):
        tile = (16, 64, 64)
    elif m == 25 and (k, n) in {(1024, 6144), (128, 6144)}:
        tile = (32, 32, 64)
    elif m == 25 and (k, n) in {(6144, 2624), (768, 6144)}:
        tile = (16, 64, 64)
    meta = {"num_warps": 2, "num_stages": 2}
    if m == 25 and (k, n) in {(2048, 4096), (1024, 6144)}:
        meta = {"num_warps": 1, "num_stages": 2}
    elif m == 25 and (k, n) == (6144, 1536):
        meta = {"num_warps": 2, "num_stages": 3}
    return tile, meta


def _use_mctlass(input, weight, scale_b, out_dtype, bias):
    # mctlass ScaledGEMM takes per-channel (N, 1) weight scales and no bias.
    n = weight.shape[1]
    return (
        bias is None
        and out_dtype == torch.bfloat16
        and scale_b.shape == (n, 1)
        and (
            (input.shape[0] == 25 and tuple(weight.shape) in _MCTLLASS_M25_SHAPES)
            or (input.shape[0] == 64 and tuple(weight.shape) in _MCTLLASS_M64_SHAPES)
        )
    )


def metax_triton_scaled_mm(
    input: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k = input.shape
    n = weight.shape[1]
    scale_a = scale_a.reshape(-1, 1) if scale_a.dim() <= 1 else scale_a
    scale_b = scale_b.reshape(-1, 1) if scale_b.dim() <= 1 else scale_b

    assert input.dtype == weight.dtype
    assert weight.shape[0] == k
    assert is_weak_contiguous(input) and is_weak_contiguous(weight)

    result = torch.empty((m, n), dtype=out_dtype, device=input.device)
    if _use_mctlass(input, weight, scale_b, out_dtype, bias):
        global _MCTLLASS_SCALED_GEMM
        if _MCTLLASS_SCALED_GEMM is None:
            from mctlassEx import ScaledGEMM

            _MCTLLASS_SCALED_GEMM = ScaledGEMM()
        # mctlass pairs an (N, 1) scale_b with B given as (N, K); passing the
        # (K, N) view applies the per-channel scales to the wrong outputs.
        _MCTLLASS_SCALED_GEMM(
            [m, n, k], input, weight.t(), result, scale_a, scale_b, None
        )
        return result

    small_n = n < 8192
    m_power = max(32, triton.next_power_of_2(m))
    decode_launch = _glm52_decode_launch(m, k, n)
    execution_meta = {}
    if decode_launch is not None:
        tile, execution_meta = decode_launch
    elif m_power <= 32:
        tile = (16, 64, 64) if small_n else (64, 128, 256)
    elif m_power <= 64:
        if m == 64 and (k, n) in {
            (2048, 1024),
            (6144, 256),
            (6144, 1536),
        }:
            tile = (16, 64, 64)
        elif m == 64 and (k, n) in {
            (6144, 2624),
            (128, 6144),
        }:
            tile = (32, 64, 64)
        elif m == 64 and (k, n) in {
            (1024, 6144),
            (2048, 4096),
            (768, 6144),
        }:
            tile = (64, 64, 64)
        else:
            tile = (64, 64, 256)
    elif m_power <= 128:
        tile = (64, 128, 128)
    else:
        tile = (128, 128, 32 if k <= 2048 else 64)
    block_m, block_n, block_k = tile

    scalar = lambda value: value.shape == (1, 1)
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_SIZE_M"]) * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
    )
    scaled_mm_kernel[grid](
        input,
        weight,
        scale_a,
        scale_b,
        result,
        bias,
        m,
        n,
        k,
        input.stride(0),
        input.stride(1),
        weight.stride(0),
        weight.stride(1),
        result.stride(0),
        result.stride(1),
        tl.float32 if input.is_floating_point() else tl.int32,
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        BLOCK_SIZE_SCALE_A=1 if scalar(scale_a) else block_m,
        BLOCK_SIZE_SCALE_B=1 if scalar(scale_b) else block_n,
        **execution_meta,
    )
    return result


def _metax_triton_scaled_mm_fake(
    input: torch.Tensor,
    weight: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return input.new_empty((input.shape[0], weight.shape[1]), dtype=out_dtype)


direct_register_custom_op(
    op_name="metax_int8_scaled_mm",
    op_func=metax_triton_scaled_mm,
    fake_impl=_metax_triton_scaled_mm_fake,
)


class MetaXTritonInt8ScaledMMLinearKernel(TritonInt8ScaledMMLinearKernel):
    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)
        x_q, x_s, x_zp = ops.scaled_int8_quant(
            x.contiguous(), i_s, i_zp, symmetric=azp_adj is None
        )
        out = torch.ops.vllm.metax_int8_scaled_mm(x_q, w_q, x_s, w_s, x.dtype, bias)

        if azp_adj is not None:
            w_s_row = w_s.view(1, -1) if w_s.dim() > 0 else w_s
            if i_zp is None and x_zp is not None:
                out -= x_s * w_s_row * (x_zp * azp_adj).to(x.dtype)
            else:
                out -= (x_s * w_s_row * azp_adj).to(x.dtype)
        return out
