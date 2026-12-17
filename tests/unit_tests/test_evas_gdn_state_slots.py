# Copyright (c) 2026 BAAI. All rights reserved.
"""State-slot bookkeeping in the LPU GDN decode update.

The mixed-batch path (decode requests plus a prefill request) is not reachable
from the single-request e2e matrix, so these tests are its primary guard: they
pin which cache slot each sequence writes, not merely that the call runs.
"""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches import gdn_fused_update
from vllm_fl.dispatch.backends.vendor.evas.patches.gdn_fused_update import (
    fused_sigmoid_gating_delta_rule_update,
    patch_gdn_fused_update,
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


def test_mixed_batch_uses_the_same_slots_as_a_decode_only_batch():
    # Three decode sequences, then a prefill request's slot appended by the
    # metadata builder. The slot mapping must be identical to the decode-only
    # run: same slots, same order, bit-identical output and next state.
    args_deco = _inputs(num_slots=5, num_tokens=3)
    args_mixed = _inputs(num_slots=5, num_tokens=3)
    decode_only = _run(args_deco, [1, 2, 3])
    mixed = _run(args_mixed, [1, 2, 3, 4])

    assert torch.equal(decode_only[0], mixed[0])
    assert torch.equal(decode_only[1][1:4], mixed[1][1:4])
    # The prefill request's slot is not part of this call and stays untouched.
    assert torch.equal(mixed[1][4], args_mixed["initial_state"][4])


def test_each_sequence_writes_its_own_slot():
    # Swap the slot order: sequence i must now see another slot's initial
    # state, so both outputs and the written states must differ.
    canonical = _run(_inputs(num_slots=4, num_tokens=3), [1, 2, 3])
    swapped = _run(_inputs(num_slots=4, num_tokens=3), [3, 2, 1])

    assert not torch.equal(canonical[0], swapped[0])
    assert not torch.equal(canonical[1][1], swapped[1][1])
    assert torch.equal(canonical[1][0], swapped[1][0])  # slot 0 untouched


def test_patch_binds_the_production_call_site():
    patch_gdn_fused_update()
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn

    assert (
        qwen_gdn_linear_attn.fused_sigmoid_gating_delta_rule_update
        is fused_sigmoid_gating_delta_rule_update
    )


@pytest.fixture
def evas_inputs(monkeypatch):
    args = _inputs(num_slots=4, num_tokens=3)
    # Only the device check and q.shape are needed before tensor normalization.
    args["q"] = SimpleNamespace(
        device=SimpleNamespace(type="lpu"), shape=args["q"].shape
    )
    monkeypatch.setattr(gdn_fused_update, "_dense_lpu_tensor", lambda tensor: tensor)
    monkeypatch.setattr(
        gdn_fused_update,
        "_compute_gdn_gating_lpu",
        lambda *args, **kwargs: (None, None),
    )
    return args


def test_evas_legacy_signature_is_called_once_and_probe_is_cached(
    monkeypatch, evas_inputs
):
    calls = []

    def evas_fwd(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        *,
        inplace_final_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        use_qk_l2norm_in_kernel,
    ):
        calls.append(initial_state)
        return v, None

    probe = Mock(wraps=inspect.signature)
    monkeypatch.setattr(
        gdn_fused_update,
        "inspect",
        SimpleNamespace(signature=probe, Parameter=inspect.Parameter),
    )
    monkeypatch.setattr(
        gdn_fused_update, "_evas_gdn_decode_ops", lambda: (evas_fwd, None)
    )
    for expected_calls in (1, 2):
        out, state = _run(evas_inputs, [1, 2, 3])
        assert len(calls) == expected_calls
        assert out is evas_inputs["v"]
        assert state is calls[-1] is evas_inputs["initial_state"]
    probe.assert_called_once_with(evas_fwd)


@pytest.mark.parametrize("signature_kind", ["explicit", "kwargs", "opaque"])
def test_evas_unique_slots_keyword(monkeypatch, evas_inputs, signature_kind):
    calls = []

    def explicit(
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        *,
        inplace_final_state,
        cu_seqlens,
        ssm_state_indices,
        num_accepted_tokens,
        use_qk_l2norm_in_kernel,
        assume_unique_slots=None,
    ):
        calls.append(assume_unique_slots)
        return v, None

    def variadic(*args, **kwargs):
        calls.append(kwargs.get("assume_unique_slots"))
        return args[2], None

    evas_fwd = explicit if signature_kind == "explicit" else variadic
    if signature_kind == "opaque":
        evas_fwd.__signature__ = "unavailable"
    monkeypatch.setattr(
        gdn_fused_update, "_evas_gdn_decode_ops", lambda: (evas_fwd, None)
    )

    _run(evas_inputs, [1, 2, 3])

    assert calls == [None if signature_kind == "opaque" else True]


def test_evas_type_error_after_write_propagates_without_retry(monkeypatch, evas_inputs):
    error = TypeError("fault after state write")
    calls = []

    def evas_fwd(q, k, v, g, beta, scale, initial_state, **kwargs):
        calls.append(kwargs.get("assume_unique_slots"))
        initial_state.add_(1)
        raise error

    monkeypatch.setattr(
        gdn_fused_update, "_evas_gdn_decode_ops", lambda: (evas_fwd, None)
    )
    state = evas_inputs["initial_state"]
    expected = state + 1

    with pytest.raises(TypeError) as exc:
        _run(evas_inputs, [1, 2, 3])

    assert exc.value is error
    assert calls == [True]
    torch.testing.assert_close(state, expected)
