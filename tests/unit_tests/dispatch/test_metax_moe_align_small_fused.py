"""MetaX small-route MoE alignment dispatch tests."""

import sys
import types

import pytest
import torch

from vllm_fl.dispatch.backends.flaggems.impl import fused_moe as fused_moe_impl


def _install_fake_flag_gems(monkeypatch):
    calls = []

    def fake_moe_align_block_size_triton(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_pad,
    ):
        calls.append(
            (
                topk_ids,
                num_experts,
                block_size,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_pad,
            )
        )

    module = types.ModuleType("flag_gems")
    module.moe_align_block_size_triton = fake_moe_align_block_size_triton
    monkeypatch.setitem(sys.modules, "flag_gems", module)
    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_VLLM", "0")
    return calls


def _install_fake_flaggems_vllm(monkeypatch, func):
    module = types.ModuleType("flaggems_vllm")
    extensions = types.ModuleType("flaggems_vllm.extensions")
    if func is not None:
        extensions.moe_align_block_size_small_fused = func
    module.extensions = extensions
    monkeypatch.setitem(sys.modules, "flaggems_vllm", module)
    monkeypatch.setitem(sys.modules, "flaggems_vllm.extensions", extensions)
    return module


def test_metax_small_fused_calls_public_api_and_remaps_experts(monkeypatch):
    calls = []
    sorted_ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    expert_ids = torch.tensor([0, 1, 2], dtype=torch.int32)
    num_tokens_post_pad = torch.tensor([32], dtype=torch.int32)

    def fake_small_fused(topk_ids, num_experts, block_size, *args, **kwargs):
        calls.append((topk_ids, num_experts, block_size, args, kwargs))
        return sorted_ids.clone(), expert_ids.clone(), num_tokens_post_pad.clone()

    _install_fake_flaggems_vllm(monkeypatch, fake_small_fused)
    monkeypatch.setattr(fused_moe_impl, "_MOE_ALIGN_SMALL_FUSED", True)
    monkeypatch.setattr(fused_moe_impl, "_is_metax_platform", lambda: True)
    topk_ids = torch.arange(32, dtype=torch.int32).reshape(8, 4) % 64
    expert_map = torch.tensor([100, 101, 102], dtype=torch.int32)

    actual_sorted, actual_expert, actual_num = (
        fused_moe_impl.moe_align_block_size_flaggems(
            topk_ids,
            16,
            64,
            expert_map=expert_map,
        )
    )

    assert len(calls) == 1
    called_topk, called_experts, called_block, args, kwargs = calls[0]
    assert called_topk is topk_ids
    assert (called_experts, called_block) == (64, 16)
    assert (args, kwargs) == ((), {})
    assert torch.equal(actual_sorted, sorted_ids)
    assert torch.equal(actual_expert, expert_map[expert_ids])
    assert torch.equal(actual_num, num_tokens_post_pad)


@pytest.mark.parametrize(
    ("metax", "block_size", "num_experts", "num_routes", "pad_sorted_ids", "dtype"),
    [
        (False, 16, 64, 32, False, torch.int32),
        (True, 8, 64, 32, False, torch.int32),
        (True, 16, 65, 32, False, torch.int32),
        (True, 16, 64, 33, False, torch.int32),
        (True, 16, 64, 32, True, torch.int32),
        (True, 16, 64, 32, False, torch.int64),
    ],
)
def test_metax_small_fused_guard_falls_back_to_triton(
    monkeypatch,
    metax,
    block_size,
    num_experts,
    num_routes,
    pad_sorted_ids,
    dtype,
):
    triton_calls = _install_fake_flag_gems(monkeypatch)
    public_calls = []

    def fake_small_fused(*args, **kwargs):
        public_calls.append((args, kwargs))
        raise AssertionError("public API must not run")

    _install_fake_flaggems_vllm(monkeypatch, fake_small_fused)
    monkeypatch.setattr(fused_moe_impl, "_MOE_ALIGN_SMALL_FUSED", True)
    monkeypatch.setattr(fused_moe_impl, "_is_metax_platform", lambda: metax)
    topk_ids = torch.zeros(num_routes, dtype=dtype)

    sorted_ids, expert_ids, num_tokens_post_pad = (
        fused_moe_impl.moe_align_block_size_flaggems(
            topk_ids,
            block_size,
            num_experts,
            pad_sorted_ids=pad_sorted_ids,
        )
    )

    assert public_calls == []
    assert len(triton_calls) == 1
    called_topk, called_experts, called_block = triton_calls[0][:3]
    assert called_topk is topk_ids
    assert (called_experts, called_block) == (num_experts, block_size)
    assert sorted_ids.dtype == torch.int32
    assert expert_ids.dtype == torch.int32
    assert num_tokens_post_pad.dtype == torch.int32


def test_metax_small_fused_rollback_disables_public_api(monkeypatch):
    triton_calls = _install_fake_flag_gems(monkeypatch)

    def fail_small_fused(*args, **kwargs):
        raise AssertionError("public API must not run when rolled back")

    _install_fake_flaggems_vllm(monkeypatch, fail_small_fused)
    monkeypatch.setattr(fused_moe_impl, "_MOE_ALIGN_SMALL_FUSED", False)
    monkeypatch.setattr(fused_moe_impl, "_is_metax_platform", lambda: True)
    topk_ids = torch.zeros((8, 4), dtype=torch.int32)

    fused_moe_impl.moe_align_block_size_flaggems(topk_ids, 16, 64)

    assert len(triton_calls) == 1


def test_metax_small_fused_falls_back_when_public_api_missing(monkeypatch):
    triton_calls = _install_fake_flag_gems(monkeypatch)
    _install_fake_flaggems_vllm(monkeypatch, None)
    monkeypatch.setattr(fused_moe_impl, "_MOE_ALIGN_SMALL_FUSED", True)
    monkeypatch.setattr(fused_moe_impl, "_is_metax_platform", lambda: True)
    topk_ids = torch.zeros((8, 4), dtype=torch.int32)

    fused_moe_impl.moe_align_block_size_flaggems(topk_ids, 16, 64)

    assert len(triton_calls) == 1
