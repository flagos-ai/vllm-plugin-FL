# SPDX-License-Identifier: Apache-2.0
"""Only preselected on TP8 text embeddings. Reuse the strided FlagGems public op."""
from typing import NamedTuple


class MaskLayout(NamedTuple):
    rows: int
    cols: int
    stride: tuple
    mask_shape: tuple
    mask_stride: tuple
    colocated: bool
    capture: bool
    aliased: bool
    input_bf16: bool
    mask_bool: bool


def supports(x):
    return (
        x.cols == 4096 and 1 <= x.rows <= 16384
        and x.stride == (4096, 1)
        and x.mask_shape == (x.rows, 1) and x.mask_stride == (1, 1)
        and x.colocated and x.input_bf16 and x.mask_bool
        and not x.aliased and not x.capture
    )


def select_backend(public, reference, spec):
    if supports(spec) and getattr(public, '__module__', '') == 'flag_gems.ops.masked_fill':
        return public
    return reference


def mask_parallel_embeddings_(out, row_mask):
    import torch
    from flag_gems.ops.masked_fill import masked_fill_ as strided_fill

    mask = row_mask.unsqueeze(-1)
    if out.ndim != 2 or row_mask.ndim != 1 or not out.is_cuda or out.device != mask.device:
        return out.masked_fill_(mask, 0)
    spec = MaskLayout(
        *out.shape, out.stride(), tuple(mask.shape), mask.stride(),
        out.device == mask.device, torch.cuda.is_current_stream_capturing(),
        out.untyped_storage().data_ptr() == mask.untyped_storage().data_ptr(),
        out.dtype == torch.bfloat16, mask.dtype == torch.bool
    )
    fn = select_backend(strided_fill, torch.Tensor.masked_fill_, spec)
    # Use the generic pointwise implementation only. The flat MetaX override
    # cannot read a broadcast view with stride zero along the feature axis.
    # Keep all BF16 payload bits unchanged when the mask is false. A zero
    # integer word is positive BF16 zero. No floating-point conversion.
    if fn is strided_fill:
        y = fn(out.view(torch.int16), mask, 0).view(torch.bfloat16)
    else:
        y = fn(out, mask, 0)
    if y.data_ptr() != out.data_ptr():
        raise RuntimeError("Lost in-place masked fill alias")
    return y
