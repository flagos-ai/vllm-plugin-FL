# Copyright (c) 2026 BAAI. All rights reserved.
"""Contracts for APIs removed in upstream vLLM 0.36."""

from types import SimpleNamespace

import torch

from vllm.v1.worker.block_table import BlockTable, SlotMappingMode

from vllm_fl.dispatch.backends.vendor.kunlunxin.patch import (
    patch_block_table_slot_mapping,
)


def test_slot_mapping_respects_dcp_and_skips_recurrent_groups(monkeypatch):
    monkeypatch.setattr(
        BlockTable, "compute_slot_mapping", BlockTable.compute_slot_mapping
    )
    patch_block_table_slot_mapping()

    slots = torch.full((8,), 99, dtype=torch.int64)
    table = SimpleNamespace(
        block_size=4,
        dcp_world_size=2,
        dcp_rank=1,
        pcp_world_size=2,
        pcp_rank=1,
        cp_kv_cache_interleave_size=1,
        slot_mapping_mode=SlotMappingMode.NONE,
        block_table=SimpleNamespace(gpu=torch.tensor([[12, 13], [20, 21]])),
        slot_mapping=SimpleNamespace(gpu=slots),
    )
    starts = torch.tensor([0, 3, 5], dtype=torch.int32)
    positions = torch.tensor([0, 1, 3, 8, 9])
    BlockTable.compute_slot_mapping(table, 2, starts, positions)
    assert slots.tolist() == [99] * 8

    table.slot_mapping_mode = SlotMappingMode.TOKEN_TO_KV_SLOT
    BlockTable.compute_slot_mapping(table, 2, starts, positions)
    assert slots.tolist() == [-1, 48, 49, -1, 84, -1, -1, -1]


def test_evas_qwen2_moe_gate_patch():
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP

    from vllm_fl.dispatch.backends.vendor.evas.patches.qwen2_moe_gate import (
        patch_qwen2_moe_gate,
    )

    patch_qwen2_moe_gate()
    assert getattr(Qwen2MoeMLP.forward, "_lpu_moe_gate_patched", False)


def test_gcu_worker_constructs_legacy_runner(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    # Importing the shared v0.28 runner imports the graph adapter. On a
    # CPU-only test host, use PyTorch's always-importable CUDA graph class
    # for this factory-only contract; no graph or device operation is run.
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "device_type", "cuda", raising=False)
    from vllm_fl.dispatch.backends.vendor.gcu.worker.worker import WorkerGCU
    from vllm_fl.worker import model_runner

    factory = Mock(return_value=object())
    monkeypatch.setattr(model_runner, "ModelRunnerFL", factory)
    config, device = object(), object()
    worker = SimpleNamespace(
        use_v2_model_runner=False, vllm_config=config, device=device
    )
    result = WorkerGCU._make_model_runner(worker)
    assert result is factory.return_value
    factory.assert_called_once_with(config, device)
