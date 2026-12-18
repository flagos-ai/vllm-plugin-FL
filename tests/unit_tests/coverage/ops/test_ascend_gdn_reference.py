# Copyright (c) 2026 BAAI. All rights reserved.

"""Numerical contracts for the Ascend GDN reference operators.

``gdn_decode`` and ``gdn_prefill``
(vllm_fl/dispatch/backends/vendor/ascend/impl/gdn_reference.py) are the
explicit-weight, in-place-state reference implementations behind the
Ascend GDN kernels: decode updates one token per lane (padded lanes have
indices <= 0), prefill updates one sequence and its supplied recurrent
row. Both own numerical computation only. Asserted here, against
hand-written float64 oracles: the gated-delta recurrence (including the
GQA key/query repeat expansion and the packed-beta dtype round trip),
the causal-conv window and state slide, in-place state write-back,
padding-lane preservation, and prefill numerics for both initial-state
modes.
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

from vllm_fl.dispatch.backends.vendor.ascend.impl.gdn_reference import (
    gdn_decode,
    gdn_prefill,
)


def _l2norm(vec):
    return vec * torch.rsqrt(vec.square().sum(-1, keepdim=True) + 1e-6)


def _gating_reference(a_row, b_row, A_log, dt_bias, dtype, packed_beta):
    g = -A_log.double().exp() * F.softplus(
        a_row.double() + dt_bias.double(), threshold=20
    )
    beta = b_row.double().sigmoid()
    if packed_beta:
        beta = beta.to(dtype).double()
    return g, beta


def _decode_lane_reference(
    x_row,
    a_row,
    b_row,
    conv_row,
    state_row,
    *,
    conv_weight,
    conv_bias,
    activation,
    A_log,
    dt_bias,
    key_heads,
    value_heads,
    head_k_dim,
    head_v_dim,
    dtype,
    packed_beta,
):
    """Float64 oracle for one gdn_decode lane.

    Mirrors gdn_reference.gdn_decode: the causal conv slides the state
    window and silu-activates the output, q/k are l2-normalized with
    the in-source epsilon, the GQA repeat expansion aligns key heads to
    value heads, and the gated delta rule updates the recurrent state.
    """
    window = torch.cat([conv_row.double(), x_row.double().unsqueeze(-1)], dim=-1)
    conv_out = (window * conv_weight.double()).sum(-1)
    if conv_bias is not None:
        conv_out = conv_out + conv_bias.double()
    if activation == "silu":
        conv_out = F.silu(conv_out)
    new_conv = window[..., 1:]

    q, k, v = torch.split(
        conv_out,
        [
            key_heads * head_k_dim,
            key_heads * head_k_dim,
            value_heads * head_v_dim,
        ],
        dim=-1,
    )
    q = _l2norm(q.reshape(-1, key_heads, head_k_dim))
    k = _l2norm(k.reshape(-1, key_heads, head_k_dim))
    v = v.reshape(-1, value_heads, head_v_dim)
    repeats = value_heads // key_heads
    if repeats != 1:
        q = q.repeat_interleave(repeats, dim=1)
        k = k.repeat_interleave(repeats, dim=1)

    g, beta = _gating_reference(a_row, b_row, A_log, dt_bias, dtype, packed_beta)
    state = state_row.double() * g.exp()[:, None, None]
    delta = (v - (state * k.unsqueeze(-2)).sum(-1)) * beta[:, None]
    state = state + delta.unsqueeze(-1) * k.unsqueeze(-2)
    result = (state * (q * head_k_dim**-0.5).unsqueeze(-2)).sum(-1)
    return result, new_conv, state


def _make_inputs(
    *,
    lanes,
    key_heads,
    value_heads,
    head_k_dim,
    head_v_dim,
    width=4,
    dtype=torch.float32,
    seed=11,
):
    generator = torch.Generator().manual_seed(seed)
    channels = 2 * key_heads * head_k_dim + value_heads * head_v_dim
    scale = 0.25
    return {
        "x": (torch.randn(lanes, channels, generator=generator) * scale).to(dtype),
        "a": (torch.randn(lanes, value_heads, generator=generator) * scale).to(dtype),
        "b": (torch.randn(lanes, value_heads, generator=generator) * scale).to(dtype),
        "conv_weight": (torch.randn(channels, width, generator=generator) * scale).to(
            dtype
        ),
        "conv_bias": (torch.randn(channels, generator=generator) * 0.1).to(dtype),
        "A_log": torch.randn(value_heads, generator=generator) - 1.0,
        "dt_bias": torch.randn(value_heads, generator=generator) * 0.1,
        "conv": (torch.randn(4, channels, width - 1, generator=generator) * scale).to(
            dtype
        ),
        "ssm": (
            torch.randn(4, value_heads, head_v_dim, head_k_dim, generator=generator)
            * scale
        ).float(),
        "channels": channels,
        "key_heads": key_heads,
        "value_heads": value_heads,
        "head_k_dim": head_k_dim,
        "head_v_dim": head_v_dim,
        "width": width,
    }


def _decode_kwargs(inputs, device=None):
    def place(tensor):
        return tensor if device is None else tensor.to(device)

    return dict(
        conv_weights=place(inputs["conv_weight"]),
        conv_bias=place(inputs["conv_bias"]),
        activation="silu",
        A_log=place(inputs["A_log"]),
        dt_bias=place(inputs["dt_bias"]),
        num_key_heads=inputs["key_heads"],
        num_value_heads=inputs["value_heads"],
        head_k_dim=inputs["head_k_dim"],
        head_v_dim=inputs["head_v_dim"],
    )


def _expected_decode(inputs, indices, key_heads, value_heads, dtype, packed_beta):
    expected_output = torch.empty(
        len(indices), value_heads, inputs["head_v_dim"], dtype=torch.float64
    )
    expected_conv = inputs["conv"].double().clone()
    expected_ssm = inputs["ssm"].double().clone()
    for lane, slot in enumerate(indices.tolist()):
        result, new_conv, state = _decode_lane_reference(
            inputs["x"][lane],
            inputs["a"][lane],
            inputs["b"][lane],
            inputs["conv"][slot],
            inputs["ssm"][slot],
            conv_weight=inputs["conv_weight"],
            conv_bias=inputs["conv_bias"],
            activation="silu",
            A_log=inputs["A_log"],
            dt_bias=inputs["dt_bias"],
            key_heads=key_heads,
            value_heads=value_heads,
            head_k_dim=inputs["head_k_dim"],
            head_v_dim=inputs["head_v_dim"],
            dtype=dtype,
            packed_beta=packed_beta,
        )
        expected_output[lane] = result
        expected_conv[slot] = new_conv
        expected_ssm[slot] = state
    return expected_output, expected_conv, expected_ssm


@pytest.mark.parametrize("key_heads,value_heads", [(1, 2), (2, 2), (2, 4), (4, 8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gdn_decode_matches_recurrence_reference(key_heads, value_heads, dtype):
    inputs = _make_inputs(
        lanes=3,
        key_heads=key_heads,
        value_heads=value_heads,
        head_k_dim=8,
        head_v_dim=8,
        dtype=dtype,
    )
    indices = torch.tensor([1, 3, 2], dtype=torch.int32)
    conv = inputs["conv"].clone()
    ssm = inputs["ssm"].clone()
    output = torch.empty(3, value_heads, inputs["head_v_dim"], dtype=dtype)

    gdn_decode(
        inputs["x"],
        inputs["a"],
        inputs["b"],
        indices,
        conv,
        ssm,
        output,
        packed_beta=False,
        **_decode_kwargs(inputs),
    )

    expected_output, expected_conv, expected_ssm = _expected_decode(
        inputs, indices, key_heads, value_heads, dtype, packed_beta=False
    )
    torch.testing.assert_close(output.double(), expected_output, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(conv.double(), expected_conv, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ssm.double(), expected_ssm, rtol=1e-2, atol=1e-2)


def test_gdn_decode_packed_beta_roundtrips_through_input_dtype():
    """packed_beta=True quantizes the sigmoid gate through the input dtype.

    The bf16 round trip must be part of the computed contract: the
    implementation may not silently keep the full-precision sigmoid.
    """
    inputs = _make_inputs(
        lanes=2,
        key_heads=1,
        value_heads=2,
        head_k_dim=8,
        head_v_dim=8,
        dtype=torch.bfloat16,
        seed=5,
    )
    indices = torch.tensor([1, 2], dtype=torch.int32)
    conv = inputs["conv"].clone()
    ssm = inputs["ssm"].clone()
    output = torch.empty(2, 2, 8, dtype=torch.bfloat16)

    gdn_decode(
        inputs["x"],
        inputs["a"],
        inputs["b"],
        indices,
        conv,
        ssm,
        output,
        packed_beta=True,
        **_decode_kwargs(inputs),
    )

    expected_output, _, _ = _expected_decode(
        inputs, indices, 1, 2, torch.bfloat16, packed_beta=True
    )
    torch.testing.assert_close(output.double(), expected_output, rtol=1e-2, atol=1e-2)

    # The quantization is observable: at least one gate value must move
    # through the bf16 round trip for this fixed seed, pinning that the
    # oracle really models the packed path.
    beta_raw = inputs["b"].double().sigmoid()
    beta_packed = beta_raw.to(torch.bfloat16).double()
    assert not torch.allclose(beta_raw, beta_packed, rtol=0, atol=0)


def test_gdn_decode_padding_lanes_preserve_state_and_emit_zero():
    inputs = _make_inputs(
        lanes=3, key_heads=2, value_heads=2, head_k_dim=8, head_v_dim=8
    )
    indices = torch.tensor([2, -1, 0], dtype=torch.int32)
    conv = inputs["conv"].clone()
    ssm = inputs["ssm"].clone()
    conv_before = conv.clone()
    ssm_before = ssm.clone()
    output = torch.full((3, 2, 8), -5.0, dtype=torch.float32)

    gdn_decode(
        inputs["x"],
        inputs["a"],
        inputs["b"],
        indices,
        conv,
        ssm,
        output,
        packed_beta=False,
        **_decode_kwargs(inputs),
    )

    # Padding lanes (indices <= 0) emit zeros and keep every state row.
    assert torch.count_nonzero(output[1]) == 0
    assert torch.count_nonzero(output[2]) == 0
    torch.testing.assert_close(conv[0], conv_before[0], rtol=0, atol=0)
    torch.testing.assert_close(conv[3], conv_before[3], rtol=0, atol=0)
    torch.testing.assert_close(ssm[0], ssm_before[0], rtol=0, atol=0)
    torch.testing.assert_close(ssm[3], ssm_before[3], rtol=0, atol=0)
    # The live lane updates its rows (slot 2).
    assert not torch.allclose(conv[2], conv_before[2], rtol=0, atol=0)
    assert not torch.allclose(ssm[2], ssm_before[2], rtol=0, atol=0)
    assert torch.count_nonzero(output[0]) > 0


def _prefill_expected(inputs, tokens, has_initial, key_heads, value_heads):
    """Float64 oracle for gdn_prefill on a single sequence."""
    width = inputs["width"]
    channels = inputs["channels"]
    head_k_dim = inputs["head_k_dim"]
    head_v_dim = inputs["head_v_dim"]
    x = inputs["x"][:tokens].double()
    conv_row = inputs["conv"][1].double()
    sequence = torch.cat([conv_row, x.T], dim=-1) if has_initial else x.T
    conv_out = F.conv1d(
        sequence.unsqueeze(0),
        inputs["conv_weight"].double().unsqueeze(1),
        inputs["conv_bias"].double(),
        padding=0 if has_initial else width - 1,
        groups=channels,
    )[..., :tokens]
    conv_out = F.silu(conv_out).squeeze(0).T  # (tokens, channels)

    q, k, v = torch.split(
        conv_out,
        [
            key_heads * head_k_dim,
            key_heads * head_k_dim,
            value_heads * head_v_dim,
        ],
        dim=-1,
    )
    q = _l2norm(q.reshape(tokens, key_heads, head_k_dim))
    k = _l2norm(k.reshape(tokens, key_heads, head_k_dim))
    v = v.reshape(tokens, value_heads, head_v_dim)
    repeats = value_heads // key_heads
    if repeats != 1:
        q = q.repeat_interleave(repeats, dim=1)
        k = k.repeat_interleave(repeats, dim=1)

    state = (
        inputs["ssm"][1].double()
        if has_initial
        else torch.zeros(value_heads, head_v_dim, head_k_dim, dtype=torch.float64)
    )
    expected = torch.empty(tokens, value_heads, head_v_dim, dtype=torch.float64)
    for token in range(tokens):
        g, beta = _gating_reference(
            inputs["a"][token],
            inputs["b"][token],
            inputs["A_log"],
            inputs["dt_bias"],
            torch.float32,
            packed_beta=False,
        )
        state = state * g.exp()[:, None, None]
        delta = (v[token] - (state * k[token].unsqueeze(-2)).sum(-1)) * beta[:, None]
        state = state + delta.unsqueeze(-1) * k[token].unsqueeze(-2)
        expected[token] = (state * (q[token] * head_k_dim**-0.5).unsqueeze(-2)).sum(-1)
    final_conv = sequence[:, -(width - 1) :]
    return expected, final_conv, state


@pytest.mark.parametrize("has_initial", [False, True])
@pytest.mark.parametrize("key_heads,value_heads", [(1, 2), (2, 4)])
def test_gdn_prefill_matches_recurrence_reference(has_initial, key_heads, value_heads):
    inputs = _make_inputs(
        lanes=7,
        key_heads=key_heads,
        value_heads=value_heads,
        head_k_dim=8,
        head_v_dim=8,
        seed=17,
    )
    tokens = 7
    conv = inputs["conv"].clone()
    ssm = inputs["ssm"][1].clone()
    output = torch.empty(tokens, value_heads, inputs["head_v_dim"], dtype=torch.float32)

    gdn_prefill(
        inputs["x"][:tokens],
        inputs["a"][:tokens],
        inputs["b"][:tokens],
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([has_initial]),
        conv,
        ssm,
        output,
        **_decode_kwargs(inputs),
    )

    expected, final_conv, final_state = _prefill_expected(
        inputs, tokens, has_initial, key_heads, value_heads
    )
    torch.testing.assert_close(output.double(), expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(ssm.double(), final_state, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(conv[1].double(), final_conv, rtol=1e-2, atol=1e-2)
    # Untouched conv slots keep their rows.
    torch.testing.assert_close(conv[0], inputs["conv"][0], rtol=0, atol=0)


def test_gdn_prefill_without_initial_state_starts_from_zero_history():
    """Without initial state the conv history is zero-padded, not the slot row."""
    inputs = _make_inputs(
        lanes=6, key_heads=1, value_heads=2, head_k_dim=8, head_v_dim=8, seed=29
    )
    tokens = 6
    conv = inputs["conv"].clone()
    ssm = inputs["ssm"][1].clone()
    output = torch.empty(tokens, 2, inputs["head_v_dim"], dtype=torch.float32)

    gdn_prefill(
        inputs["x"][:tokens],
        inputs["a"][:tokens],
        inputs["b"][:tokens],
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([False]),
        conv,
        ssm,
        output,
        **_decode_kwargs(inputs),
    )

    expected, final_conv, _ = _prefill_expected(inputs, tokens, False, 1, 2)
    # The slot's pre-existing conv row must NOT leak into the sequence:
    # the oracle history starts from zeros, so agreement means no leak.
    torch.testing.assert_close(output.double(), expected, rtol=1e-2, atol=1e-2)
    assert not torch.allclose(
        final_conv, inputs["conv"][1].double(), rtol=1e-2, atol=1e-2
    )


@pytest.mark.gpu
def test_gdn_decode_on_npu_matches_cpu_reference():
    """The production device path reproduces the CPU reference numerics."""
    inputs = _make_inputs(
        lanes=2,
        key_heads=2,
        value_heads=4,
        head_k_dim=8,
        head_v_dim=8,
        dtype=torch.bfloat16,
        seed=43,
    )
    indices = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    conv = inputs["conv"].npu()
    ssm = inputs["ssm"].npu()
    output = torch.empty(2, 4, 8, dtype=torch.bfloat16, device="npu")

    gdn_decode(
        inputs["x"].npu(),
        inputs["a"].npu(),
        inputs["b"].npu(),
        indices,
        conv,
        ssm,
        output,
        packed_beta=True,
        **_decode_kwargs(inputs, device="npu"),
    )
    torch.npu.synchronize()

    expected_output, _, _ = _expected_decode(
        inputs, indices.cpu(), 2, 4, torch.bfloat16, packed_beta=True
    )
    torch.testing.assert_close(
        output.cpu().double(), expected_output, rtol=5e-2, atol=5e-2
    )
