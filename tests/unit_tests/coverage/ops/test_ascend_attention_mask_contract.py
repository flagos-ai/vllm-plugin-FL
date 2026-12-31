# Copyright (c) 2026 BAAI. All rights reserved.

"""Numerical contracts for the Ascend AttentionMaskBuilder mask factory.

The Ascend 910C coverage baseline left
``vllm_fl/dispatch/backends/vendor/ascend/impl/attention_mask.py`` at
20/55: the unit suite imports the module through the vendor ``impl``
package but never calls a builder method, so all four mask builders,
the class-level cache lifecycle (``clear_cache`` included), and the
module singleton ``get_attention_mask_builder`` ran zero times.
Asserted here, on a real NPU device: exact mask numerics for every mask
kind (``torch.equal`` against independently constructed references,
plus hand-derived counts and hand-listed small corner blocks), the
dtype-sensitive mask value contract (fp16 masks carry the float32-min
overflow sentinel -inf, other dtypes use 1), the cache identity
semantics (repeat calls return the cached tensor object, keyed per
mask kind), ``clear_cache`` dropping every cached tensor, and the
singleton rebuilding on device change.
"""

import os

import pytest

# Platform gating follows the vendor-scoped contract pattern:
# tests/run.py exports the active CI platform as FL_TEST_PLATFORM, and
# this module's run scope is the Ascend platform recorded in
# tests/platforms/ascend.yaml (device 910c) with its CI entry in
# .github/workflows/ci.yml (test-ascend). On any other recorded platform
# the module is skipped by platform name instead of probing torch_npu,
# so on Ascend itself a missing torch_npu surfaces while importing the
# vendor backend - a hard failure, not a skip. An unset variable means
# a direct pytest run, in which case the production import runs
# normally.
_platform = os.environ.get("FL_TEST_PLATFORM")
if _platform and _platform != "ascend":
    pytest.skip(
        "Ascend-only contract test; run scope recorded in "
        "tests/platforms/ascend.yaml and .github/workflows/ci.yml "
        f"test-ascend (active platform: {_platform})",
        allow_module_level=True,
    )

import torch

import vllm_fl.dispatch.backends.vendor.ascend.impl.attention_mask as attention_mask

# Hand-derived mask constants: the split-fuse mask is 2048x2048 with
# 2048*2047/2 == 2096128 strict-upper positions; every 512x512 mask has
# 512*511/2 == 130816 strict-upper positions and 512*513/2 == 131328
# others.
_SPLITFUSE_ONES = 2096128
_MLA_ONES = 130816
_MLA_ZEROS = 131328

# Hand-listed 4x4 corner blocks; identical at any aligned diagonal
# offset of a strict upper-triangular mask.
_UPPER_BLOCK = [[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]]
_UPPER_FP16_NEG_INF_BLOCK = [
    [0.0, float("-inf"), float("-inf"), float("-inf")],
    [0.0, 0.0, float("-inf"), float("-inf")],
    [0.0, 0.0, 0.0, float("-inf")],
    [0.0, 0.0, 0.0, 0.0],
]


def _npu_device() -> torch.device:
    return torch.device("npu:0")


@pytest.fixture(autouse=True)
def _isolated_mask_builder_state():
    """Reset the process-global cache state around every test.

    The builder caches live on the class plus a module-level singleton;
    no other unit test touches this module and each xdist worker is a
    separate process, so resetting here keeps every test's cache
    observations deterministic.
    """
    attention_mask.AttentionMaskBuilder.clear_cache()
    attention_mask._builder_instance = None
    attention_mask._builder_device = None
    yield
    attention_mask.AttentionMaskBuilder.clear_cache()
    attention_mask._builder_instance = None
    attention_mask._builder_device = None


@pytest.mark.gpu
def test_splitfuse_mask_matches_upper_triangular_reference():
    builder = attention_mask.AttentionMaskBuilder(_npu_device())
    mask = builder.get_splitfuse_attn_mask()

    assert mask.dtype == torch.int8
    assert mask.shape == (2048, 2048)
    assert mask.device.type == "npu"
    host = mask.cpu()
    expected = torch.triu(torch.ones(2048, 2048), diagonal=1).to(torch.int8)
    assert torch.equal(host, expected), "split-fuse mask must be triu int8"

    # Hand-derived invariants, independent of the torch reference.
    assert int((host == 1).sum()) == _SPLITFUSE_ONES
    assert bool((torch.diagonal(host) == 0).all())
    assert host[0:4, 0:4].tolist() == _UPPER_BLOCK
    assert host[2044:2048, 2044:2048].tolist() == _UPPER_BLOCK
    assert host[0].tolist() == [0] + [1] * 2047
    assert host[:, 2047].tolist() == [1] * 2047 + [0]


@pytest.mark.gpu
def test_splitfuse_mask_cache_is_device_keyed_object_identity():
    builder = attention_mask.AttentionMaskBuilder(_npu_device())
    first = builder.get_splitfuse_attn_mask()

    # Same builder: a cache hit returns the very same tensor object.
    assert builder.get_splitfuse_attn_mask() is first
    # The cache lives on the class: a fresh instance also hits it.
    assert (
        attention_mask.AttentionMaskBuilder(_npu_device()).get_splitfuse_attn_mask()
        is first
    )

    # A different device rebuilds (the cache key includes the device).
    cpu_mask = attention_mask.AttentionMaskBuilder(
        torch.device("cpu")
    ).get_splitfuse_attn_mask()
    assert cpu_mask is not first
    assert cpu_mask.device.type == "cpu"
    assert torch.equal(cpu_mask, first.cpu())

    # Switching back rebuilds on the NPU again with identical numerics.
    rebuilt = builder.get_splitfuse_attn_mask()
    assert rebuilt is not cpu_mask
    assert rebuilt.device.type == "npu"
    assert torch.equal(rebuilt.cpu(), first.cpu())


@pytest.mark.gpu
def test_mla_mask_fp16_uses_float32_min_overflow_sentinel():
    builder = attention_mask.AttentionMaskBuilder(_npu_device())
    mask = builder.get_mla_mask(torch.float16)

    assert mask.dtype == torch.float16
    assert mask.shape == (512, 512)
    assert mask.device.type == "npu"
    host = mask.cpu()
    prefill = torch.triu(torch.ones(512, 512, dtype=torch.float16), 1)
    expected = torch.where(prefill == 1, torch.finfo(torch.float32).min, 0).to(
        torch.float16
    )
    assert torch.equal(host, expected), "MLA fp16 mask must be -inf/0 triu"

    # The fp16 path masks with float32 min, which overflows fp16 to
    # exactly -inf on the strict upper triangle.
    assert int((host == float("-inf")).sum()) == _MLA_ONES
    assert int((host == 0).sum()) == _MLA_ZEROS
    assert host[0:4, 0:4].tolist() == _UPPER_FP16_NEG_INF_BLOCK
    assert host[508:512, 508:512].tolist() == _UPPER_FP16_NEG_INF_BLOCK
    assert host[0, 0].item() == 0.0
    assert host[0, 1].item() == float("-inf")
    assert host[510, 511].item() == float("-inf")
    assert host[511, 510].item() == 0.0
    assert host[511, 511].item() == 0.0


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_mla_mask_other_dtypes_use_one(dtype):
    builder = attention_mask.AttentionMaskBuilder(_npu_device())
    mask = builder.get_mla_mask(dtype)

    assert mask.dtype == dtype
    assert mask.shape == (512, 512)
    assert mask.device.type == "npu"
    host = mask.cpu()
    prefill = torch.triu(torch.ones(512, 512, dtype=dtype), 1)
    expected = torch.where(prefill == 1, 1, 0).to(dtype)
    assert torch.equal(host, expected), "non-fp16 MLA mask must be 1/0 triu"

    assert int((host == 1).sum()) == _MLA_ONES
    assert int((host == 0).sum()) == _MLA_ZEROS
    assert host[0, 1].item() == 1
    assert host[0, 0].item() == 0
    assert host[510, 511].item() == 1
    assert host[511, 510].item() == 0


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_pcp_mla_mask_matches_plain_triangular(dtype):
    builder = attention_mask.AttentionMaskBuilder(_npu_device())
    mask = builder.get_pcp_mla_mask(dtype)

    assert mask.dtype == dtype
    assert mask.shape == (512, 512)
    assert mask.device.type == "npu"
    host = mask.cpu()
    expected = torch.triu(torch.ones(512, 512), 1).to(dtype)
    assert torch.equal(host, expected), "PCP mask must be plain triu ones"

    assert int((host == 1).sum()) == _MLA_ONES
    assert int((host == 0).sum()) == _MLA_ZEROS
    assert host[0:4, 0:4].tolist() == _UPPER_BLOCK
    assert host[508:512, 508:512].tolist() == _UPPER_BLOCK
    assert host[0, 0].item() == 0
    assert host[0, 1].item() == 1
    assert host[510, 511].item() == 1
    assert host[511, 510].item() == 0


@pytest.mark.gpu
def test_mla_and_pcp_masks_are_dtype_keyed_class_cache():
    builder = attention_mask.AttentionMaskBuilder(_npu_device())
    mla_fp16 = builder.get_mla_mask(torch.float16)
    pcp_fp16 = builder.get_pcp_mla_mask(torch.float16)

    # Same dtype: a cache hit returns the same object, even from a
    # fresh builder instance (the caches live on the class).
    assert builder.get_mla_mask(torch.float16) is mla_fp16
    assert builder.get_pcp_mla_mask(torch.float16) is pcp_fp16
    fresh = attention_mask.AttentionMaskBuilder(_npu_device())
    assert fresh.get_mla_mask(torch.float16) is mla_fp16
    assert fresh.get_pcp_mla_mask(torch.float16) is pcp_fp16

    # Different dtype: rebuild, and the cache re-keys to the new dtype.
    mla_bf16 = builder.get_mla_mask(torch.bfloat16)
    pcp_bf16 = builder.get_pcp_mla_mask(torch.bfloat16)
    assert mla_bf16 is not mla_fp16
    assert pcp_bf16 is not pcp_fp16
    assert attention_mask.AttentionMaskBuilder._mla_mask is mla_bf16
    assert attention_mask.AttentionMaskBuilder._mla_mask_dtype == torch.bfloat16
    assert attention_mask.AttentionMaskBuilder._pcp_mla_mask is pcp_bf16
    assert attention_mask.AttentionMaskBuilder._pcp_mla_mask_dtype == torch.bfloat16


@pytest.mark.gpu
def test_get_attn_mask_matches_hand_listed_small_matrices():
    builder = attention_mask.AttentionMaskBuilder(_npu_device())

    # fp16: masked (strict upper) positions use -inf. Hand-listed 3x3.
    fp16_small = builder.get_attn_mask(3, torch.float16)
    assert fp16_small.dtype == torch.float16
    assert fp16_small.device.type == "npu"
    assert fp16_small.is_contiguous()
    assert torch.equal(
        fp16_small.cpu(),
        torch.tensor(
            [
                [0.0, float("-inf"), float("-inf")],
                [0.0, 0.0, float("-inf")],
                [0.0, 0.0, 0.0],
            ],
            dtype=torch.float16,
        ),
    )

    # Other dtypes: masked positions use 1. Hand-listed 4x4.
    bf16_small = builder.get_attn_mask(4, torch.bfloat16)
    assert bf16_small.dtype == torch.bfloat16
    assert bf16_small.device.type == "npu"
    assert torch.equal(
        bf16_small.cpu(),
        torch.tensor(
            [[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1], [0, 0, 0, 0]],
            dtype=torch.bfloat16,
        ),
    )

    # A larger size keeps the same causal structure (computed).
    mask8 = builder.get_attn_mask(8, torch.float16)
    flag = ~torch.ones(8, 8, dtype=torch.bool).tril_()
    expected8 = torch.zeros(8, 8, dtype=torch.float16).masked_fill_(flag, float("-inf"))
    assert torch.equal(mask8.cpu(), expected8)


@pytest.mark.gpu
def test_clear_cache_drops_every_cached_mask():
    builder = attention_mask.AttentionMaskBuilder(_npu_device())
    splitfuse = builder.get_splitfuse_attn_mask()
    mla = builder.get_mla_mask(torch.float16)
    pcp = builder.get_pcp_mla_mask(torch.float16)
    assert attention_mask.AttentionMaskBuilder._chunked_prefill_mask is splitfuse
    assert attention_mask.AttentionMaskBuilder._mla_mask is mla
    assert attention_mask.AttentionMaskBuilder._pcp_mla_mask is pcp

    attention_mask.AttentionMaskBuilder.clear_cache()

    assert attention_mask.AttentionMaskBuilder._chunked_prefill_mask is None
    assert attention_mask.AttentionMaskBuilder._chunked_prefill_mask_device is None
    assert attention_mask.AttentionMaskBuilder._mla_mask is None
    assert attention_mask.AttentionMaskBuilder._mla_mask_dtype is None
    assert attention_mask.AttentionMaskBuilder._pcp_mla_mask is None
    assert attention_mask.AttentionMaskBuilder._pcp_mla_mask_dtype is None

    # The next call builds a fresh tensor with identical numerics.
    rebuilt = builder.get_splitfuse_attn_mask()
    assert rebuilt is not splitfuse
    assert torch.equal(rebuilt.cpu(), splitfuse.cpu())


@pytest.mark.gpu
def test_builder_singleton_is_cached_per_device():
    npu_device = _npu_device()
    first = attention_mask.get_attention_mask_builder(npu_device)
    assert isinstance(first, attention_mask.AttentionMaskBuilder)
    assert first.device == npu_device

    # Same device: the module singleton is returned unchanged.
    assert attention_mask.get_attention_mask_builder(npu_device) is first

    # Different device: rebuilt, singleton re-keys to the new device.
    cpu_builder = attention_mask.get_attention_mask_builder(torch.device("cpu"))
    assert cpu_builder is not first
    assert cpu_builder.device == torch.device("cpu")
    assert attention_mask._builder_instance is cpu_builder
    assert attention_mask._builder_device == torch.device("cpu")

    # Switching back rebuilds yet again.
    third = attention_mask.get_attention_mask_builder(npu_device)
    assert third is not cpu_builder
    assert third is not first
    assert third.device == npu_device
    assert attention_mask._builder_instance is third
