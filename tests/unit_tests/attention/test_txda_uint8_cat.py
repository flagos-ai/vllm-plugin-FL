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


def test_element_count_is_rejected():
    patch = load_patch()
    odd = torch.randint(0, 255, (3,), dtype=torch.uint8)
    with pytest.raises(TypeError):
        patch._cat_uint8_flat([odd, odd], 0)


def test_non_outer_dimension_is_rejected():
    patch = load_patch()
    values = torch.randint(0, 255, (3, 4), dtype=torch.uint8)
    with pytest.raises(TypeError):
        patch._cat_uint8_flat([values, values], 1)
