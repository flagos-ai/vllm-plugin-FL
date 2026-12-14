"""Exercise the real 0.32 allocator and FlagGems kernels, including page moves."""

import pytest
import torch

from tests.utils.device_utils import get_backend
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheTensor,
    KVQuantMode,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


@pytest.fixture(autouse=True)
def _require_iluvatar():
    if get_backend() != "tianshu":
        pytest.skip("Requires the Iluvatar K8V4 backend and paired FlagGems kernels")


def allocate(layout, device, blocks=4, heads=2, dim=128):
    from vllm_fl.dispatch.backends.vendor.iluvatar.impl.attention import (
        IluvatarAttentionBackend,
    )

    spec = IluvatarAttentionBackend.customize_spec(
        FullAttentionSpec(
            block_size=16,
            num_kv_heads=heads,
            head_size=dim,
            dtype=torch.int8,
            kv_quant_mode=KVQuantMode.INT8_PER_TOKEN_HEAD,
        )
    )
    page = spec.page_size_bytes
    if layout == KVCacheLayout.LBHNC:
        ls, bs = page * blocks, page
    else:
        ls, bs = page, 2 * page
    raw = torch.zeros(2 * blocks * page + 128, dtype=torch.int8, device=device)
    tensor = KVCacheTensor(
        size=raw.numel(), layers=["a", "b"], layer_stride=ls, block_stride=bs, offset=64
    )
    return raw, create_kv_cache_views(raw, spec, blocks, layout, tensor), page


@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.BLHNC])
@pytest.mark.parametrize("dim", [64, 128, 256])
def test_page_copy_preserves_payload_scales_and_other_layers(layout, dim):
    from vllm_fl.dispatch.backends.vendor.iluvatar.patches.kv_cache_k8v4 import (
        carve_page_local_k8v4_views,
    )

    raw, views, page = allocate(layout, "cpu", dim=dim)
    view = views[1]
    key, value, ks, vs, packed = carve_page_local_k8v4_views(view, 2, dim)
    key[0].fill_(17)
    value[0].fill_(29)
    ks[0].fill_(0.5)
    vs[0].fill_(0.25)
    view[2].copy_(view[0])
    for t in (key, value, ks, vs, packed):
        torch.testing.assert_close(t[2], t[0], atol=0, rtol=0)
    before = packed.clone()
    rebound = carve_page_local_k8v4_views(view, 2, dim)
    torch.testing.assert_close(rebound[4], before, atol=0, rtol=0)
    assert not views[0].any()
    assert not raw[:64].any() and not raw[-64:].any()
    assert page == 16 * 2 * (dim + dim // 2) + 128


@pytest.mark.gpu
@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.BLHNC])
def test_cache_write_and_decode_match_legacy_layout_after_page_move(layout):
    from flag_gems.runtime.backend._iluvatar.deprecated.paged_gqa_attention import (
        carve_k8v4_kv_and_scale_views,
        paged_gqa_attention,
        reshape_and_cache_k8v4,
    )

    from vllm_fl.dispatch.backends.vendor.iluvatar.patches.kv_cache_k8v4 import (
        carve_page_local_k8v4_views,
    )

    torch.manual_seed(12)
    raw, views, page = allocate(layout, "cuda")
    cache = views[1]
    new = carve_page_local_k8v4_views(cache, 2, 128)
    legacy_raw = torch.zeros(4 * page, dtype=torch.int8, device="cuda")
    legacy_view = legacy_raw[: 4 * 3 * 16 * 2 * 64].view(4, 3, 16, 2, 64)
    old = carve_k8v4_kv_and_scale_views(legacy_view)
    key = torch.randn(34, 2, 128, dtype=torch.bfloat16, device="cuda")
    value = torch.randn_like(key)
    slots = torch.arange(34, device="cuda")
    for kc, vc, ks, vs, ps in (old, new):
        reshape_and_cache_k8v4(
            key, value, kc, vc, slots, k_scale_cache=ps, use_db_lsq=True
        )
    for a, b in zip(old, new):
        torch.testing.assert_close(
            a.flatten(0, 1)[:34], b.flatten(0, 1)[:34], atol=0, rtol=0
        )
    # The allocator copies opaque pages, including scales, without custom hooks.
    cache[3].copy_(cache[1])
    query = torch.randn(1, 16, 128, dtype=torch.bfloat16, device="cuda")
    offsets = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    lengths = torch.tensor([34], dtype=torch.int32, device="cuda")
    table = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
    moved = torch.tensor([[0, 3, 2]], dtype=torch.int32, device="cuda")

    def decode(bundle, table):
        return paged_gqa_attention(
            query,
            bundle[0],
            bundle[1],
            offsets,
            lengths,
            table,
            max_query_len=1,
            key_scale=bundle[4],
        )

    expected = decode(old, table)
    actual = decode(new, moved)
    assert actual.isfinite().all()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
