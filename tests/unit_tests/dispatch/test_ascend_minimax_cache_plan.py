# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.core.kv_cache_utils import get_kv_cache_config_from_groups
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_fl.kv_cache.ascend.hybrid import (
    allocate_ascend_kv_cache,
    copy_block_planes,
    minimax_worker_cache_plan,
    zero_block_planes,
)


@pytest.mark.parametrize("heads", [1, 2])
def test_mixed_cache_uses_the_planners_layer_slabs(heads, monkeypatch):
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    block, width = 128, 128
    common = dict(block_size=block, dtype=torch.bfloat16, head_size=width)
    dense = FullAttentionSpec(
        **common,
        num_kv_heads=heads,
        num_head_slots=2,
        state_content_bytes=heads * width * 2,
    )
    main = replace(
        dense, num_head_slots=1, state_content_bytes=2 * dense.state_content_bytes
    )
    index = MLAAttentionSpec(
        **common,
        num_kv_heads=1,
        cache_role=SparseCacheRole.INDEXER,
        page_size_padded=main.page_size_bytes,
    )
    specs = {"dense0": dense, "sparse": main, "index": index, "dense1": dense}
    grouped = UniformTypeKVCacheSpecs(block_size=block, kv_cache_specs=specs)
    groups = [KVCacheGroupSpec(list(specs), grouped)]
    cache = SimpleNamespace(
        kv_cache_layout=None,
        prefix_cache_retention_interval=None,
        num_gpu_blocks_override=None,
    )
    cache.get_resolved_kv_cache_layout = lambda: KVCacheLayout[cache.kv_cache_layout]
    config = SimpleNamespace(
        cache_config=cache,
        kv_transfer_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    with pytest.raises(ValueError, match="block-compact"):
        resolve_kv_cache_layout(config, [["LHBNC"]], specs.values())
    layout = resolve_kv_cache_layout(config, [["LBHNC"]], specs.values())
    logical = get_kv_cache_config_from_groups(
        config, groups, 3 * len(specs) * dense.page_size_bytes
    )
    local, physical = minimax_worker_cache_plan(logical, layout)
    assert physical == KVCacheLayout.LHBNC
    assert logical.num_blocks == local.num_blocks == 3
    assert local.kv_cache_groups is logical.kv_cache_groups
    assert cache.kv_cache_layout == "LBHNC"
    for orig, placement in zip(
        logical.kv_cache_tensors, local.kv_cache_tensors, strict=True
    ):
        assert replace(placement, block_stride=orig.block_stride) == orig
    assert (
        logical.kv_cache_tensors[0].block_stride
        == 2 * local.kv_cache_tensors[0].block_stride
    )
    bound, managers, planes = allocate_ascend_kv_cache(
        local, torch.device("cpu"), physical, [block], [], False
    )
    assert bound["dense0"].is_contiguous()
    assert bound["dense0"].shape == (2, 3, block, heads, width)
    assert bound["index"].stride(0) * 2 == dense.page_size_bytes
    assert len({view.untyped_storage().data_ptr() for view in managers.values()}) == 1
    for i, view in enumerate(managers.values()):
        for b in range(3):
            view[b].fill_(1 + i * 3 + b)
    snapshots = {name: value.clone() for name, value in managers.items()}
    copy_block_planes(planes, [(0, 2), (2, 0)])
    zero_block_planes(planes, [1])
    for name, view in managers.items():
        assert torch.equal(view[0], snapshots[name][2])
        assert torch.equal(view[2], snapshots[name][0])
        assert view[1].count_nonzero().item() == 0

    overlapping = [
        logical.kv_cache_tensors[0],
        replace(logical.kv_cache_tensors[1], offset=0),
    ]
    with pytest.raises(ValueError, match="disjoint"):
        minimax_worker_cache_plan(
            replace(logical, kv_cache_tensors=overlapping), layout
        )
    with pytest.raises(ValueError, match="single"):
        minimax_worker_cache_plan(replace(logical, kv_cache_groups=groups * 2), layout)
