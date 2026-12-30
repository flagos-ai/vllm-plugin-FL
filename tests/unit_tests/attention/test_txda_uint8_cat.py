# Copyright (c) 2026 BAAI. All rights reserved.
"""The uint8 ``cat`` rewrite used by the DP-sharded vision path."""

import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
PATCH = ROOT / "vllm_fl/dispatch/backends/vendor/txda/patches/uint8_cat.py"


def load_patch():
    spec = importlib.util.spec_from_file_location("txda_uint8_cat_test", PATCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_contiguous_uint8_rows_concatenate_exactly():
    patch = load_patch()
    pixels = torch.randint(0, 255, (600, 1536), dtype=torch.uint8)
    result = patch._cat_uint8_flat([pixels[0:300], pixels[300:600]], 0)
    assert result.dtype == torch.uint8
    assert result.shape == pixels.shape
    assert torch.equal(result, pixels)


def test_odd_element_count_is_rejected():
    patch = load_patch()
    odd = torch.randint(0, 255, (3,), dtype=torch.uint8)
    with pytest.raises(TypeError):
        patch._cat_uint8_flat([odd, odd], 0)


def test_non_outer_dimension_is_rejected():
    patch = load_patch()
    values = torch.randint(0, 255, (3, 4), dtype=torch.uint8)
    with pytest.raises(TypeError):
        patch._cat_uint8_flat([values, values], 1)


def test_mismatched_non_cat_dimensions_are_rejected():
    """A flat rewrite must never paper over a shape the real cat rejects."""
    patch = load_patch()
    tensors = [
        torch.zeros(2, 2, dtype=torch.uint8),
        torch.zeros(2, 1, dtype=torch.uint8),
        torch.zeros(2, 3, dtype=torch.uint8),
    ]
    with pytest.raises(TypeError):
        patch._cat_uint8_flat(tensors, 0)


def test_mismatched_rank_is_rejected():
    patch = load_patch()
    with pytest.raises(TypeError):
        patch._cat_uint8_flat(
            [torch.zeros(2, 2, dtype=torch.uint8), torch.zeros(4, dtype=torch.uint8)]
        )


def test_odd_storage_offset_is_rejected():
    """``view(int16)`` raises RuntimeError here; the rewrite must pre-check."""
    patch = load_patch()
    odd = torch.arange(6, dtype=torch.uint8)[1:5]
    assert odd.storage_offset() % 2 == 1
    with pytest.raises(TypeError):
        patch._cat_uint8_flat([odd], 0)
    # The original operator is happy with it, so falling back is correct.
    assert torch.equal(torch.cat([odd]), odd)


def test_empty_slice_is_rejected():
    patch = load_patch()
    with pytest.raises(TypeError):
        patch._cat_uint8_flat([torch.zeros(0, 4, dtype=torch.uint8)])


def test_empty_list_is_rejected():
    patch = load_patch()
    with pytest.raises(TypeError):
        patch._cat_uint8_flat([])


def test_non_contiguous_is_rejected():
    patch = load_patch()
    base = torch.zeros(4, 4, dtype=torch.uint8)
    with pytest.raises(TypeError):
        patch._cat_uint8_flat([base[:, ::2]])


def test_negative_dim_is_normalised():
    """``dim=-1`` on this rank-1 case means dim 0 and is rewritten."""
    patch = load_patch()
    a = torch.arange(4, dtype=torch.uint8)
    b = torch.arange(4, 8, dtype=torch.uint8)
    result = patch._cat_uint8_flat([a, b], -1)
    assert torch.equal(result, torch.arange(8, dtype=torch.uint8))
