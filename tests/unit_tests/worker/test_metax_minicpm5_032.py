import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import torch

from vllm.config import get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionBackend, AttentionType, MultipleOf
from vllm.v1.kv_cache_interface import KVCacheLayout, KVCacheSpec


@pytest.fixture
def backend_contract():
    source = (
        Path(__file__).resolve().parents[3]
        / "vllm_fl/dispatch/backends/vendor/metax/impl/attention/minicpm5_flash_attn.py"
    )
    tree = ast.parse(source.read_text())
    backend = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MacaFlashAttentionBackend"
    )
    implementation = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "FlashAttentionImpl"
    )
    cache_views = next(
        node
        for node in implementation.body
        if isinstance(node, ast.FunctionDef) and node.name == "_unbind_kv_cache"
    )
    namespace = {
        "torch": torch,
        "Any": Any,
        "ClassVar": ClassVar,
        "get_current_vllm_config": get_current_vllm_config,
        "CacheDType": CacheDType,
        "AttentionBackend": AttentionBackend,
        "AttentionType": AttentionType,
        "MultipleOf": MultipleOf,
        "KVCacheLayout": KVCacheLayout,
        "KVCacheSpec": KVCacheSpec,
        "DeviceCapability": DeviceCapability,
    }
    exec(
        compile(
            ast.Module(body=[backend, cache_views], type_ignores=[]),
            str(source),
            "exec",
        ),
        namespace,
    )
    return namespace["MacaFlashAttentionBackend"], namespace[
        "_unbind_kv_cache"
    ].__func__


@pytest.mark.parametrize("use_mm_prefix", [False, True])
def test_backend_accepts_vllm032_selection_contract(backend_contract, use_mm_prefix):
    backend, _ = backend_contract
    reason = backend.supports_combination(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=None,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=use_mm_prefix,
        device_capability=DeviceCapability(9, 0),
    )
    assert (reason is not None) == use_mm_prefix
    assert backend.supported_kv_cache_layouts() == (KVCacheLayout.LBNHC,)


@pytest.mark.parametrize("num_heads", [1, 2, 8])
def test_packed_cache_views_write_through_without_kv_overlap(
    backend_contract, num_heads
):
    _, cache_views = backend_contract
    num_blocks, block_size, head_size = 3, 16, 64
    physical = torch.zeros(num_blocks, block_size, num_heads, 2 * head_size)
    cache = physical.transpose(1, 2)
    layer = SimpleNamespace()
    key, value, stride_block, stride_token, size = cache_views(layer, cache)
    assert key.shape == (num_blocks, block_size, num_heads, head_size)
    assert value.shape == key.shape
    assert size == block_size
    assert stride_block == physical.stride(0)
    assert stride_token == physical.stride(1)
    key.fill_(3)
    value.fill_(7)
    torch.testing.assert_close(physical[..., :head_size], torch.full_like(key, 3))
    torch.testing.assert_close(physical[..., head_size:], torch.full_like(value, 7))
    cached_key, cached_value, *_ = cache_views(layer, cache)
    assert cached_key is key
    assert cached_value is value
    replacement = torch.zeros_like(cache)
    new_key, new_value, *_ = cache_views(layer, replacement)
    assert new_key.data_ptr() != key.data_ptr()
    assert new_value.data_ptr() != value.data_ptr()
