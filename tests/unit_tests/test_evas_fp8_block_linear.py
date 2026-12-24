# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU probes for the block-scaled FP8 linear reference path.

The evas W8A8 kernel only takes 128x128 blocks; anything else falls back to
``_dequant_reference``.  These probes pin that the fallback expands the scale
grid with the checkpoint's own block shape (not a hardcoded 128) and returns
the configured output dtype.
"""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.impl.fp8_block_linear import (
    _dequant_reference,
)
from vllm_fl.dispatch.backends.vendor.evas.local.e4m3 import _encode_e4m3


def _ones_e4m3(shape):
    return _encode_e4m3(torch.ones(shape, dtype=torch.float32))


def test_dequant_reference_uses_checkpoint_block_shape():
    # 64x64 blocks over a 128x128 problem: every 64-wide slab must take its
    # own scale.  With a hardcoded 128 expansion both output halves would be
    # 128; the real block grid gives 192 for the first weight-row block and
    # 320 for the second.
    k = 128
    n = 128
    a_u8 = _ones_e4m3((1, k))
    b_u8 = _ones_e4m3((n, k))
    a_scale = torch.tensor([[1.0, 2.0]], dtype=torch.float32)  # 1 x (K/64)
    b_scale = torch.tensor(
        [[1.0, 1.0], [1.0, 2.0]], dtype=torch.float32
    )  # (N/64) x (K/64)
    out = _dequant_reference(a_u8, b_u8, a_scale, b_scale, (64, 64), torch.bfloat16)
    assert out.shape == (1, n)
    assert out.dtype == torch.bfloat16
    assert torch.all(out[:, :64] == 192.0)
    assert torch.all(out[:, 64:] == 320.0)


def test_dequant_reference_honours_out_dtype():
    a_u8 = _ones_e4m3((2, 64))
    b_u8 = _ones_e4m3((64, 64))
    a_scale = torch.ones((2, 1))
    b_scale = torch.ones((1, 1))
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        out = _dequant_reference(a_u8, b_u8, a_scale, b_scale, (64, 64), dtype)
        assert out.dtype == dtype


def test_dequant_reference_rejects_mismatched_weight_grid():
    a_u8 = _ones_e4m3((1, 128))
    b_u8 = _ones_e4m3((128, 128))
    a_scale = torch.ones((1, 2))
    # 128-expanded grid for a 64x64 block: cannot infer the real format.
    b_scale = torch.ones((1, 1))
    with pytest.raises(ValueError, match="weight scale grid"):
        _dequant_reference(a_u8, b_u8, a_scale, b_scale, (64, 64), torch.bfloat16)


def test_dequant_reference_rejects_mismatched_activation_grid():
    a_u8 = _ones_e4m3((1, 128))
    b_u8 = _ones_e4m3((128, 128))
    a_scale = torch.ones((1, 1))
    b_scale = torch.ones((2, 2))
    with pytest.raises(ValueError, match="activation scale grid"):
        _dequant_reference(a_u8, b_u8, a_scale, b_scale, (64, 64), torch.bfloat16)
