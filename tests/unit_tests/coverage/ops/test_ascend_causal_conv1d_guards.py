# Copyright (c) 2026 BAAI. All rights reserved.

"""Guard and completion contracts for the Ascend causal-conv1d ops.

``causal_conv1d_ref`` and ``causal_conv1d_fn``
(vllm_fl/dispatch/backends/vendor/ascend/impl/causal_conv1d.py) are the
pure-PyTorch prefill path of the Ascend mamba convolution. The numerical
happy paths already run on the NPU in tests/unit_tests/dispatch/
test_ascend_conv.py; what never runs there are the misconfiguration
guards (prefix-caching arguments, multi-dimensional state indices,
unknown activations), the legacy ``activation=True`` spelling, the
reference's buffer-less final-state return, and ``causal_conv1d_update_
npu``'s ``out``-tensor validation. Each is pinned here.
"""

import os

import pytest
import torch
import torch.nn.functional as F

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

from vllm_fl.dispatch.backends.vendor.ascend.impl.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_ref,
    causal_conv1d_update_npu,
)


def _prefill_inputs(tokens=5, dim=6, width=4, seed=3):
    generator = torch.Generator().manual_seed(seed)
    return {
        "x": (torch.randn(tokens, dim, generator=generator) * 0.25).to(torch.bfloat16),
        "weight": (torch.randn(dim, width, generator=generator) * 0.25).to(
            torch.bfloat16
        ),
        "bias": (torch.randn(dim, generator=generator) * 0.1).to(torch.bfloat16),
    }


def test_ref_rejects_unknown_activation():
    inputs = _prefill_inputs()
    with pytest.raises(NotImplementedError, match="activation must be"):
        causal_conv1d_ref(
            inputs["x"].T, inputs["weight"], inputs["bias"], activation="gelu"
        )


@pytest.mark.parametrize(
    "extra",
    [
        {"block_idx_first_scheduled_token": 1},
        {"block_idx_last_scheduled_token": 1},
        {"initial_state_idx": 1},
        {"num_computed_tokens": 1},
        {"block_size_to_align": 8},
    ],
)
def test_prefill_requires_prefix_caching_disabled(extra):
    inputs = _prefill_inputs()
    states = torch.zeros(2, 6, 3, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="prefix caching disabled"):
        causal_conv1d_fn(
            inputs["x"].T,
            inputs["weight"],
            inputs["bias"],
            states,
            torch.tensor([0, 5], dtype=torch.int32),
            cache_indices=torch.tensor([0], dtype=torch.int32),
            **extra,
        )


def test_prefill_requires_one_state_per_sequence():
    inputs = _prefill_inputs()
    states = torch.zeros(2, 6, 3, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="one state per sequence"):
        causal_conv1d_fn(
            inputs["x"].T,
            inputs["weight"],
            inputs["bias"],
            states,
            torch.tensor([0, 5], dtype=torch.int32),
            cache_indices=torch.tensor([[0]], dtype=torch.int32),
        )


def test_prefill_rejects_unknown_activation():
    inputs = _prefill_inputs()
    states = torch.zeros(2, 6, 3, dtype=torch.bfloat16)
    with pytest.raises(NotImplementedError, match="activation must be"):
        causal_conv1d_fn(
            inputs["x"].T,
            inputs["weight"],
            inputs["bias"],
            states,
            torch.tensor([0, 5], dtype=torch.int32),
            activation="gelu",
        )


def test_prefill_bool_activation_true_maps_to_silu():
    """The legacy ``activation=True`` spelling must behave like "silu"."""
    inputs = _prefill_inputs()
    kwargs = dict(
        bias=inputs["bias"],
        query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        cache_indices=torch.tensor([0], dtype=torch.int32),
    )
    as_bool = causal_conv1d_fn(
        inputs["x"].T,
        inputs["weight"],
        activation=True,
        conv_states=torch.zeros(2, 6, 3, dtype=torch.bfloat16),
        **kwargs,
    )
    as_silu = causal_conv1d_fn(
        inputs["x"].T,
        inputs["weight"],
        activation="silu",
        conv_states=torch.zeros(2, 6, 3, dtype=torch.bfloat16),
        **kwargs,
    )
    torch.testing.assert_close(as_bool, as_silu, rtol=0, atol=0)


def test_ref_returns_final_states_when_no_buffer_given():
    """Without an output buffer the reference allocates the final window."""
    inputs = _prefill_inputs(tokens=6)
    # The production prefill path always feeds the reference batched
    # (batch, dim, seqlen) tensors with initial states matching the
    # conv-state dtype, so the contract is pinned on the same layout.
    x = inputs["x"].T.unsqueeze(0)
    weight = inputs["weight"]
    bias = inputs["bias"]

    out, final_states = causal_conv1d_ref(
        x,
        weight,
        bias,
        initial_states=(
            torch.randn(1, 6, 3, generator=torch.Generator().manual_seed(7)) * 0.25
        ).to(torch.bfloat16),
        return_final_states=True,
        activation="silu",
    )

    assert out.shape == x.shape
    assert final_states.shape == (1, 6, 3)
    # The window is the last width-1 columns of the padded sequence.
    assert torch.allclose(final_states[0], x[0, :, -3:])


def test_update_rejects_mismatched_out_shape():
    inputs = _prefill_inputs(tokens=4)
    x = inputs["x"]
    conv_state = torch.zeros(4, 6, 3, dtype=torch.bfloat16)
    out = torch.zeros(3, 6, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must match"):
        causal_conv1d_update_npu(
            x,
            conv_state,
            inputs["weight"],
            inputs["bias"],
            activation=None,
            out=out,
        )


def test_update_rejects_mismatched_out_dtype():
    inputs = _prefill_inputs(tokens=4)
    x = inputs["x"]
    conv_state = torch.zeros(4, 6, 3, dtype=torch.bfloat16)
    out = torch.zeros(4, 6, dtype=torch.float32)
    with pytest.raises(ValueError, match="same dtype and device"):
        causal_conv1d_update_npu(
            x,
            conv_state,
            inputs["weight"],
            inputs["bias"],
            activation=None,
            out=out,
        )


def test_update_rejects_mismatched_out_device():
    inputs = _prefill_inputs(tokens=4)
    x = inputs["x"]
    conv_state = torch.zeros(4, 6, 3, dtype=torch.bfloat16)
    out = torch.zeros(4, 6, dtype=torch.bfloat16, device="meta")
    with pytest.raises(ValueError, match="same dtype and device"):
        causal_conv1d_update_npu(
            x,
            conv_state,
            inputs["weight"],
            inputs["bias"],
            activation=None,
            out=out,
        )


@pytest.mark.gpu
def test_update_bool_activation_maps_to_string_forms():
    """``activation=True`` maps to "silu"; ``False`` maps to None."""
    generator = torch.Generator().manual_seed(67)
    batch, dim, width, lines = 2, 8, 4, 4
    x = (torch.randn(batch, dim, generator=generator) * 0.25).to(torch.bfloat16)
    weight = (torch.randn(dim, width, generator=generator) * 0.25).to(torch.bfloat16)
    bias = (torch.randn(dim, generator=generator) * 0.1).to(torch.bfloat16)
    base_state = (torch.randn(lines, width - 1, dim, generator=generator) * 0.25).to(
        torch.bfloat16
    )
    indices = torch.tensor([1, 2], dtype=torch.int32, device="npu")

    def run(activation):
        local_x = x.clone().npu()
        states = base_state.clone().npu().transpose(1, 2)
        causal_conv1d_update_npu(
            local_x,
            states,
            weight.npu(),
            bias.npu(),
            activation=activation,
            conv_state_indices=indices,
            validate_data=True,
        )
        return local_x.cpu(), states.cpu()

    true_out, true_states = run(True)
    silu_out, silu_states = run("silu")
    torch.testing.assert_close(true_out, silu_out, rtol=0, atol=0)
    torch.testing.assert_close(true_states, silu_states, rtol=0, atol=0)

    false_out, false_states = run(False)
    none_out, none_states = run(None)
    torch.testing.assert_close(false_out, none_out, rtol=0, atol=0)
    torch.testing.assert_close(false_states, none_states, rtol=0, atol=0)
    # silu must differ from the identity activation on generic inputs.
    assert not torch.allclose(silu_out, none_out, rtol=0, atol=0)


def test_ref_without_initial_states_zero_pads_history():
    inputs = _prefill_inputs(tokens=5)
    # The reference consumes batched (batch, dim, seqlen) tensors, matching
    # how the production prefill path calls it.
    x = inputs["x"].T.unsqueeze(0)
    # Without initial states the reference zero-pads the missing history and
    # returns (out, None) when final states are not requested.
    out, final_states = causal_conv1d_ref(
        x, inputs["weight"], inputs["bias"], activation=None
    )
    assert final_states is None
    expected = F.conv1d(
        x.float(),
        inputs["weight"].float().unsqueeze(1),
        inputs["bias"].float(),
        padding=3,
        groups=6,
    )[..., : x.shape[-1]]
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-2)
