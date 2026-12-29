# SPDX-License-Identifier: Apache-2.0
"""Native C550 projections with the existing public FlagOS fallbacks."""

import torch

from vllm_fl.models.deepseek_v41.metax_tuning import (
    use_native_fp32_projection,
    use_native_grouped_projection,
)


def is_available():
    from vllm.platforms import current_platform

    return getattr(current_platform, "vendor_name", None) == "metax"


def _c550(inputs, weight):
    return (
        inputs.is_cuda
        and inputs.ndim == weight.ndim == 2
        and inputs.dtype == weight.dtype == torch.bfloat16
        and inputs.device == weight.device
        and inputs.is_contiguous()
        and weight.is_contiguous()
        and torch.cuda.get_device_name(inputs.device).replace(" ", "_") == "MetaX_C550"
    )


def grouped_bf16_linear(inputs, weight, groups):
    if _c550(inputs, weight) and use_native_grouped_projection(
        inputs.shape[0], inputs.shape[1], weight.shape, groups
    ):
        rows = inputs.shape[0]
        lhs = inputs.reshape(rows, groups, 4096).transpose(0, 1)
        rhs = weight.reshape(groups, 1024, 4096).transpose(1, 2)
        result = torch.bmm(lhs, rhs)
        return result.transpose(0, 1).contiguous().reshape(rows, 4096)
    from vllm_fl.dispatch.backends.flaggems.impl.deepseek_v41_linear import (
        grouped_bf16_linear as fallback,
    )

    return fallback(inputs, weight, groups)


def bf16_linear_fp32(inputs, weight, unit_scale):
    if (
        _c550(inputs, weight)
        and use_native_fp32_projection(
            inputs.shape[0], inputs.shape[1], weight.shape[0]
        )
        and weight.shape[1] == 5120
        and unit_scale.shape == (1,)
        and unit_scale.dtype == torch.float32
        and unit_scale.device == inputs.device
    ):
        # Native output is FP32; no BF16 materialization precedes the scores.
        # V41FP32Projection and V41FP32MergedProjection own this persistent
        # all-ones buffer; it is an interface operand, not a variable scale.
        return torch.mm(inputs, weight.t(), out_dtype=torch.float32)
    from vllm_fl.dispatch.backends.flaggems.impl.deepseek_v41_linear import (
        bf16_linear_fp32 as fallback,
    )

    return fallback(inputs, weight, unit_scale)
