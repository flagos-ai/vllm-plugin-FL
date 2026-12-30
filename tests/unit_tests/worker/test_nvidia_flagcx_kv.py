# Copyright (c) 2026 BAAI. All rights reserved.
"""Exercise the native factory and page allocator without a remote transport."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.utils.device_utils import get_backend

pytestmark = pytest.mark.skipif(get_backend() != "nvidia", reason="NVIDIA only")


def test_native_flagcx_transfer_groups(monkeypatch):
    import torch

    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        KVCacheTensor,
        ManagerConfig,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout
    from vllm.v1.worker.utils import allocate_kv_cache

    import vllm_fl

    vllm_fl._register_flagcx_connector()
    load = KVConnectorFactory.get_connector_class_by_name
    cls = load("FlagCXConnector")
    assert load("FlagcxConnector") is cls
    from vllm_fl.distributed.kv_transfer import flagcx_connector as fc

    names = [f"model.layers.{i}.self_attn.attn" for i in range(3)]
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    full = ManagerConfig(FullAttentionManager, FullAttentionManager.Params())
    window = ManagerConfig(
        SlidingWindowManager, SlidingWindowManager.Params(sliding_window=17)
    )
    groups = [
        KVCacheGroup(
            kv_cache_specs={name: spec},
            manager_config=manager,
            block_size=16,
            enable_kv_transfer=i != 1,
        )
        for i, (name, manager) in enumerate(zip(names, (full, full, window)))
    ]
    page = spec.page_size_bytes
    # Place each layer in its own section of a shared, padded allocation.
    stride = page + 128
    section = 8 * stride
    config = KVCacheConfig(
        num_blocks=8,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(
                size=3 * section,
                layers=[name],
                layer_stride=section,
                block_stride=stride,
                offset=i * section,
            )
            for i, name in enumerate(names)
        ],
    )
    layout = KVCacheLayout.LBHNC
    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            engine_id="decode", kv_role="kv_consumer", kv_connector_extra_config={}
        ),
        cache_config=SimpleNamespace(
            block_size=16, get_resolved_kv_cache_layout=lambda: layout
        ),
        model_config=SimpleNamespace(use_mla=False, get_total_num_kv_heads=lambda: 2),
        parallel_config=SimpleNamespace(data_parallel_rank=0, tensor_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(fc, "get_ip", lambda: "127.0.0.1")
    assert cls.get_required_kvcache_layout(cfg) == layout.name
    scheduler = cls(cfg, KVConnectorRole.SCHEDULER, config)
    assert scheduler.get_loaded_kv_cache_group_ids(Mock()) == (0, 2)
    assert scheduler.connector_scheduler.get_sw_clipped_blocks(
        [[1, 2], [5], [1, 2, 3, 4]]
    ) == [[1, 2], [2, 3, 4]]

    monkeypatch.setattr(fc, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(fc, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        fc, "get_current_attn_backends", lambda cfg: [FlashAttentionBackend]
    )
    lib = Mock()
    monkeypatch.setattr(fc, "FLAGCXLibrary", lambda path: lib)
    connector = cls(cfg, KVConnectorRole.WORKER, config)
    worker = connector.connector_worker
    try:
        device = torch.device("cuda")
        src = torch.arange(3 * section, device=device).to(torch.uint8)
        dst = torch.zeros_like(src)
        views = allocate_kv_cache(config, device, layout, allocate=lambda size: src)
        connector.register_kv_caches(views)
        lib.flagcxP2pRegister.assert_called_once_with(
            worker.engine, src.data_ptr(), src.numel()
        )
        assert worker.registered_layer_names == [names[0], names[2]]
        assert worker.registered_group_indices == [0, 1]
        assert worker.kv_block_len_per_layer == [page, page]

        def regions(storage):
            return worker._get_transfer_regions(
                [storage.data_ptr() + i * section for i in (0, 2)],
                worker.block_len_per_layer,
                worker.kv_block_len_per_layer,
                worker.registered_layer_names,
                worker.registered_layer_indices,
                worker.registered_group_indices,
            )

        send = SimpleNamespace(local_block_ids=[[1, 2], [3]])
        peer = SimpleNamespace(
            remote_tp_rank=0, remote_tp_size=1, req_blocks={"d": ("t", [[4, 5], [6]])}
        )
        sources, targets, lengths = worker._build_transfer_params(
            [("d", send)], peer, regions(src), regions(dst)
        )
        expected = torch.zeros_like(src)
        for layer, i, j in [(0, 1, 4), (0, 2, 5), (2, 3, 6)]:
            a = layer * section + i * stride
            b = layer * section + j * stride
            expected[b : b + page].copy_(src[a : a + page])
        assert lengths == [page] * 3
        for a, b, n in zip(sources, targets, lengths, strict=True):
            i = a - src.data_ptr()
            j = b - dst.data_ptr()
            assert 0 <= i <= src.numel() - n and 0 <= j <= dst.numel() - n
            dst[j : j + n].copy_(src[i : i + n])
        assert torch.equal(dst, expected)
    finally:
        connector.shutdown()
    lib.flagcxP2pEngineDestroy.assert_called_once()
