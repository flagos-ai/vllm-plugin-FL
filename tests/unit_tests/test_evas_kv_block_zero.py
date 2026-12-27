# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU probes for device-side KV block zeroing and backing ownership."""

from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches import kv_block_zero


def _zeroer(segments):
    return SimpleNamespace(_evas_kv_segments=segments)


def test_zeroes_only_target_pages_and_leaves_padding():
    flat = torch.ones(100, dtype=torch.int32)
    # block stride 10, page 6: [20:26) belongs to block 2, [26:30) is padding.
    segments = [(flat, 8, [(0, 10, 6)])]
    kv_block_zero._zero_block_ids(_zeroer(segments), [2])
    assert flat[20:26].eq(0).all()
    assert flat[26:30].eq(1).all()
    assert flat[:20].eq(1).all() and flat[30:].eq(1).all()


def test_two_independent_backings_are_zeroed_independently():
    a = torch.ones(40, dtype=torch.float32)
    b = torch.full((30,), 7.0, dtype=torch.float32)
    segments = [(a, 4, [(0, 10, 10)]), (b, 4, [(0, 8, 8)])]
    kv_block_zero._zero_block_ids(_zeroer(segments), [1])
    assert a[10:20].eq(0).all() and a[:10].eq(1).all() and a[20:].eq(1).all()
    assert b[8:16].eq(0).all() and b[:8].eq(7).all() and b[16:].eq(7).all()


def test_adjacent_blocks_merge_and_wide_pages_cover_tail():
    flat = torch.ones(60, dtype=torch.float32)
    segments = [(flat, 6, [(0, 8, 8)])]
    kv_block_zero._zero_block_ids(_zeroer(segments), [1, 2])
    # 1 -> [8,16), 2 -> [16,24): contiguous, both fully zeroed.
    assert flat[8:24].eq(0).all()
    assert flat[:8].eq(1).all() and flat[24:].eq(1).all()


def test_invalid_id_writes_nothing_anywhere():
    a = torch.ones(40, dtype=torch.float32)
    b = torch.ones(20, dtype=torch.float32)
    segments = [(a, 4, [(0, 10, 10)]), (b, 2, [(0, 10, 10)])]
    with pytest.raises(ValueError, match="outside"):
        kv_block_zero._zero_block_ids(_zeroer(segments), [1, 3])
    # The first backing is valid but must stay untouched: validation runs
    # before the first device write.
    assert a.eq(1).all()
    assert b.eq(1).all()


def test_page_beyond_backing_rejects_before_writing():
    flat = torch.ones(15, dtype=torch.float32)
    segments = [(flat, 3, [(0, 10, 10)])]
    with pytest.raises(ValueError, match="beyond"):
        kv_block_zero._zero_block_ids(_zeroer(segments), [2])
    assert flat.eq(1).all()


@pytest.mark.parametrize("manager_stride", [16, 32], ids=["dense", "shared"])
def test_zeroer_uses_its_bound_hybrid_allocation(monkeypatch, manager_stride):
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        KVCacheTensor,
        MambaSpec,
        ManagerConfig,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_fl.dispatch.backends.vendor.evas.patches import kv_cache_alloc

    monkeypatch.setattr(MambaBase, "bind_kv_cache", MambaBase.bind_kv_cache)
    kv_cache_alloc._install_mamba_bind()
    attention = AttentionSpec(
        block_size=1, num_kv_heads=1, head_size=2, dtype=torch.float32
    )
    mamba = MambaSpec(
        block_size=1, shapes=((2,), (2,)), dtypes=(torch.float32, torch.float32)
    )
    config = KVCacheConfig(
        3,
        [
            KVCacheTensor(
                3 * manager_stride, ["attn"], 3 * manager_stride, manager_stride
            ),
            KVCacheTensor(72, ["mamba"], 72, 24),
        ],
        [
            KVCacheGroup(
                {name: spec},
                ManagerConfig(manager, manager.Params()),
                spec.block_size,
                spec.dcp_sharded,
            )
            for name, spec, manager in (
                ("attn", attention, FullAttentionManager),
                ("mamba", mamba, MambaManager),
            )
        ],
    )
    groups = [
        SimpleNamespace(
            kv_cache_group_id=i,
            kv_cache_spec=group.kv_cache_specs[group.layer_names[0]],
            layer_names=group.layer_names,
            kernel_block_stride=0,
        )
        for i, group in enumerate(config.kv_cache_groups)
    ]
    device = torch.device("cpu")

    def allocate_and_bind(value):
        caches = kv_cache_alloc._allocate_kv_cache_native(
            config, device, KVCacheLayout.LBNHC, [1, 1]
        )
        attn_layer = SimpleNamespace(kv_cache=caches["attn"].fill_(value))
        mamba_layer = SimpleNamespace()
        MambaBase.bind_kv_cache(mamba_layer, caches["mamba"])
        for state in mamba_layer.kv_cache:
            state.fill_(value)
        return {"attn": attn_layer, "mamba": mamba_layer}

    first = allocate_and_bind(7)
    second = allocate_and_bind(9)
    zeroer = SimpleNamespace()
    kv_block_zero._init_kv_block_zeroer(zeroer, device, iter(groups), [1, 1], first, 3)
    kv_block_zero._zero_block_ids(zeroer, [1])

    assert first["attn"].kv_cache.flatten().tolist() == [7] * 4 + [0] * 4 + [7] * 4
    assert second["attn"].kv_cache.eq(9).all()
    for state in first["mamba"].kv_cache:
        assert state.tolist() == [[7, 7], [0, 0], [7, 7]]
    for state in second["mamba"].kv_cache:
        assert state.eq(9).all()


def test_owner_sources_must_agree_on_block_count(monkeypatch):
    flat = torch.ones(20, dtype=torch.float32)
    monkeypatch.setattr(
        kv_block_zero,
        "_collect_kv_segments",
        lambda *a, **k: [(flat, 4, [(0, 5, 5)]), (flat, 2, [(0, 5, 5)])],
    )
    with pytest.raises(ValueError, match="manager blocks"):
        kv_block_zero._init_kv_block_zeroer(
            SimpleNamespace(), torch.device("cpu"), [], [], {}, 4, set()
        )
