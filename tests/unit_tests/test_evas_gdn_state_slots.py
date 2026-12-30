# Copyright (c) 2026 BAAI. All rights reserved.
"""Contract tests for the LPU GDN decode adapter.

The LPU path delegates to the public ``flaggems_vllm`` EVAS kernels; these
CPU tests pin slot and argument forwarding plus fail-fast behavior when the
provider or an LPU tensor is missing, and cover the aligned Mamba state-index
replacement.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches import _patch_utils, gdn_fused_update
from vllm_fl.dispatch.backends.vendor.evas.patches.gdn_fused_update import (
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_sigmoid_gating_delta_rule_update,
    patch_gdn_fused_update,
)
from vllm_fl.dispatch.backends.vendor.evas.patches.mamba_precopy import (
    _compute_aligned_indices_torch,
    _compute_aligned_state_indices,
)


def _inputs(num_slots, num_tokens, hv=2, h=1, k_dim=3, v_dim=4):
    torch.manual_seed(0)
    # Distinct per-slot state so using the wrong slot changes the output.
    state = torch.zeros(num_slots, hv, v_dim, k_dim)
    for slot in range(1, num_slots):
        state[slot] = float(slot)
    return dict(
        A_log=torch.zeros(hv),
        a=torch.randn(1, num_tokens, hv),
        b=torch.randn(1, num_tokens, hv),
        dt_bias=torch.zeros(hv),
        q=torch.randn(1, num_tokens, h, k_dim),
        k=torch.randn(1, num_tokens, h, k_dim),
        v=torch.randn(1, num_tokens, hv, v_dim),
        initial_state=state,
    )


def _run(args, indices):
    return fused_sigmoid_gating_delta_rule_update(
        cu_seqlens=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        ssm_state_indices=torch.tensor(indices),
        **args,
    )


def test_patch_binds_the_production_call_site(monkeypatch):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
    from vllm.third_party.flash_linear_attention.ops import fused_sigmoid_gating

    mark = _patch_utils.undo_mark()
    monkeypatch.setattr(gdn_fused_update, "_PATCHED", False)
    monkeypatch.setattr(
        qwen_gdn_linear_attn,
        "fused_sigmoid_gating_delta_rule_update",
        fused_sigmoid_gating.fused_sigmoid_gating_delta_rule_update,
    )
    try:
        patch_gdn_fused_update()
        assert (
            qwen_gdn_linear_attn.fused_sigmoid_gating_delta_rule_update
            is fused_sigmoid_gating_delta_rule_update
        )
    finally:
        _patch_utils.undo_to(mark)


@pytest.fixture
def evas_inputs(monkeypatch):
    args = _inputs(num_slots=4, num_tokens=3)
    # Only the device check is needed before tensor normalization.
    args["q"] = SimpleNamespace(
        device=SimpleNamespace(type="lpu"), shape=args["q"].shape
    )
    monkeypatch.setattr(gdn_fused_update, "dense_lpu_tensor", lambda tensor: tensor)
    return args


def test_mixed_batch_preserves_extra_slot_for_provider(monkeypatch, evas_inputs):
    calls = []

    def evas_update(**kwargs):
        calls.append(kwargs)
        return kwargs["v"], kwargs["initial_state"]

    monkeypatch.setattr(gdn_fused_update, "_evas_gdn_ops", lambda: (evas_update, None))
    out, state = _run(evas_inputs, [1, 2, 3, 4])
    assert calls[-1]["ssm_state_indices"].tolist() == [1, 2, 3, 4]
    assert calls[-1]["cu_seqlens"].tolist() == [0, 1, 2, 3]
    assert out is evas_inputs["v"]
    assert state is evas_inputs["initial_state"]


def test_non_lpu_update_fails_fast():
    args = _inputs(num_slots=4, num_tokens=3)
    with pytest.raises(RuntimeError, match="requires LPU tensors"):
        _run(args, [1, 2, 3])


def test_missing_provider_update_fails_fast(monkeypatch, evas_inputs):
    monkeypatch.setattr(gdn_fused_update, "_evas_gdn_ops", lambda: (None, None))
    with pytest.raises(
        RuntimeError,
        match="flaggems_vllm.fused_sigmoid_gating_delta_rule_update",
    ):
        _run(evas_inputs, [1, 2, 3])


def test_evas_public_update_is_called_once_with_state_and_args(
    monkeypatch, evas_inputs
):
    calls = []

    def evas_update(**kwargs):
        calls.append(kwargs)
        return kwargs["v"], kwargs["initial_state"]

    monkeypatch.setattr(gdn_fused_update, "_evas_gdn_ops", lambda: (evas_update, None))
    for expected_calls in (1, 2):
        out, state = _run(evas_inputs, [1, 2, 3])
        assert len(calls) == expected_calls
        assert out is evas_inputs["v"]
        assert state is calls[-1]["initial_state"] is evas_inputs["initial_state"]
    kwargs = calls[-1]
    assert kwargs["inplace_final_state"] is True
    assert kwargs["num_accepted_tokens"] is None
    assert kwargs["is_kda"] is False
    assert kwargs["beta"] == 1.0
    assert kwargs["threshold"] == 20.0
    assert kwargs["scale"] is None
    assert kwargs["ssm_state_indices"].tolist() == [1, 2, 3]
    assert kwargs["cu_seqlens"].tolist() == [0, 1, 2, 3]
    assert kwargs["use_qk_l2norm_in_kernel"] is False


def test_evas_public_update_passes_l2norm_and_scale(monkeypatch, evas_inputs):
    calls = []

    def evas_update(**kwargs):
        calls.append(kwargs)
        return kwargs["v"], kwargs["initial_state"]

    monkeypatch.setattr(gdn_fused_update, "_evas_gdn_ops", lambda: (evas_update, None))
    evas_inputs["use_qk_l2norm_in_kernel"] = True
    evas_inputs["scale"] = 0.25
    _run(evas_inputs, [1, 2, 3])
    assert calls[-1]["use_qk_l2norm_in_kernel"] is True
    assert calls[-1]["scale"] == 0.25


def test_evas_type_error_after_write_propagates_without_retry(monkeypatch, evas_inputs):
    error = TypeError("fault after state write")
    calls = []

    def evas_update(**kwargs):
        calls.append(kwargs)
        kwargs["initial_state"].add_(1)
        raise error

    monkeypatch.setattr(gdn_fused_update, "_evas_gdn_ops", lambda: (evas_update, None))
    state = evas_inputs["initial_state"]
    expected = state + 1

    with pytest.raises(TypeError) as exc:
        _run(evas_inputs, [1, 2, 3])

    assert exc.value is error
    assert len(calls) == 1
    torch.testing.assert_close(state, expected)


def test_packed_decode_routes_to_provider(monkeypatch):
    calls = []

    def evas_packed(**kwargs):
        calls.append(kwargs)
        return kwargs["out"], kwargs["initial_state"]

    monkeypatch.setattr(gdn_fused_update, "_evas_gdn_ops", lambda: (None, evas_packed))
    monkeypatch.setattr(gdn_fused_update, "dense_lpu_tensor", lambda tensor: tensor)
    mixed = SimpleNamespace(device=SimpleNamespace(type="lpu"))
    out = torch.zeros(2, 3)
    state = torch.zeros(2, 3, 4, 5)
    res_out, res_state = fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed,
        a=1,
        b=2,
        A_log=3,
        dt_bias=4,
        scale=0.5,
        initial_state=state,
        out=out,
        ssm_state_indices=5,
        use_qk_l2norm_in_kernel=True,
    )
    assert res_out is out
    assert res_state is state
    kwargs = calls[-1]
    assert kwargs["mixed_qkv"] is mixed
    assert kwargs["scale"] == 0.5
    assert kwargs["ssm_state_indices"] == 5
    assert kwargs["use_qk_l2norm_in_kernel"] is True


def test_packed_decode_fails_fast_without_lpu_or_provider(monkeypatch):
    call = dict(
        mixed_qkv=SimpleNamespace(device=SimpleNamespace(type="cpu")),
        a=None,
        b=None,
        A_log=None,
        dt_bias=None,
        scale=1.0,
        initial_state=None,
        out=None,
        ssm_state_indices=None,
    )
    with pytest.raises(RuntimeError, match="requires LPU tensors"):
        fused_recurrent_gated_delta_rule_packed_decode(**call)

    call["mixed_qkv"] = SimpleNamespace(device=SimpleNamespace(type="lpu"))
    monkeypatch.setattr(gdn_fused_update, "_evas_gdn_ops", lambda: (None, None))
    with pytest.raises(
        RuntimeError,
        match="flaggems_vllm.fused_recurrent_gated_delta_rule_packed_decode",
    ):
        fused_recurrent_gated_delta_rule_packed_decode(**call)


def _tables():
    return [torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.int32)]


def test_aligned_indices_follow_first_cached_block():
    out = torch.full((1, 2, 2), -1, dtype=torch.int32)
    result = _compute_aligned_indices_torch(
        torch.tensor([3, 1], dtype=torch.int32), 2, _tables(), 2, out
    )
    # seq_len 3 -> first block (3-1)//2 = 1 -> slots [11, 12]
    # seq_len 1 -> first block 0            -> slots [20, 21]
    assert result.tolist() == [[[11, 12], [20, 21]]]


def test_aligned_indices_empty_batch():
    out = torch.zeros((1, 3, 2), dtype=torch.int32)
    result = _compute_aligned_indices_torch(
        torch.tensor([5, 5, 5], dtype=torch.int32), 0, _tables(), 2, out
    )
    assert result.shape == (1, 0, 2)


def test_aligned_indices_reject_table_without_room():
    out = torch.zeros((1, 1, 2), dtype=torch.int32)
    narrow = [torch.tensor([[7]], dtype=torch.int32)]
    try:
        _compute_aligned_indices_torch(
            torch.tensor([5], dtype=torch.int32), 1, narrow, 2, out
        )
    except ValueError as exc:
        assert "reaches slot" in str(exc)
    else:  # pragma: no cover - the call must fail
        raise AssertionError("expected ValueError for a too-narrow table")


def test_aligned_indices_reject_capacity_mismatch():
    out = torch.zeros((2, 1, 2), dtype=torch.int32)
    try:
        _compute_aligned_indices_torch(
            torch.tensor([1], dtype=torch.int32), 1, _tables(), 2, out
        )
    except ValueError as exc:
        assert "mamba groups" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for a group mismatch")


def test_dispatcher_keeps_upstream_path_off_lpu():
    class _Fake:
        def _evas_original_compute_aligned(self, lens, n):
            return "cuda"

        block_size = 2
        aligned_state_indices = torch.zeros((1, 1, 1), dtype=torch.int32)

    assert (
        _compute_aligned_state_indices(_Fake(), torch.tensor([1], dtype=torch.int32), 1)
        == "cuda"
    )
