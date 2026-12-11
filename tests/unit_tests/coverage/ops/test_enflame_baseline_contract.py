# Copyright (c) 2026 BAAI. All rights reserved.

"""Enflame S60 baseline contracts for the GCU packed-decode launcher.

``fused_recurrent_gated_delta_rule_packed_decode_gcu`` replaces the upstream
FLA packed-decode launcher because GCU hardware caps ``grid.y``/``grid.z``
at 255 while decode needs one program per ``(batch, value head)`` pair.  The
enflame unit baseline leaves this launcher and its kernel uncovered, so
these contracts lock, with real GCU tensors and an independent CPU
recurrence:

* the business return — the caller's own ``out``/``initial_state`` buffers,
  with the recurrent state updated in place;
* the cache sentinels — ``ssm_state_indices <= 0`` rows write zero outputs
  and touch neither the unselected state slots nor the padded storage tail;
* the input-validation errors and the GCU grid remap.

Vendor scope: enflame-only increment under ``tests/unit_tests/coverage/``.
flagos-ai/vllm-plugin-FL#809 tracks the multi-platform vendor coverage and
the symmetric non-applicable-vendor rule; #799 tracks the shared scope.
"""

import os

import pytest
import torch

# Vendor-scope gate, following tests/unit_tests/dispatch/test_gcu_fla.py:
# every vendor CI job runs the whole ``tests/unit_tests`` tree on hardware
# without a GCU runtime, so non-enflame platforms must skip this module
# before its vendor import.  The ``tests/unit_tests/coverage/`` tree and the
# non-applicable-vendor filtering are tracked in
# flagos-ai/vllm-plugin-FL#809.
_test_platform = os.environ.get("FL_TEST_PLATFORM")
if _test_platform and _test_platform != "enflame":
    pytest.skip("GCU-specific unit tests only run on Enflame", allow_module_level=True)

from vllm_fl.dispatch.backends.vendor.gcu.impl.fused_recurrent_packed_decode import (
    GCU_MAX_GRID_X,
    GCU_MAX_GRID_YZ,
    _gcu_grid,
    fused_recurrent_gated_delta_rule_packed_decode_gcu,
)


def _cpu_case(
    batch,
    slots,
    heads,
    value_heads,
    key_dim,
    value_dim,
    indices,
    seed,
    initial_state=None,
):
    """Build one small packed-decode case on the CPU from a fixed RNG stream."""
    generator = torch.Generator().manual_seed(seed)
    if initial_state is None:
        initial_state = (
            torch.randn(slots, value_heads, value_dim, key_dim, generator=generator)
            * 0.1
        )
    return {
        "mixed_qkv": torch.randn(
            batch, 2 * heads * key_dim + value_heads * value_dim, generator=generator
        ),
        "a": torch.randn(batch, value_heads, generator=generator),
        "b": torch.randn(batch, value_heads, generator=generator),
        "A_log": torch.linspace(-1.0, -0.5, value_heads),
        "dt_bias": torch.linspace(0.1, -0.2, value_heads),
        "initial_state": initial_state,
        "ssm_state_indices": torch.tensor(indices, dtype=torch.int32),
    }


def _cpu_recurrence(case, heads, value_heads, key_dim, value_dim, scale, l2norm):
    """Independent fp32 CPU recurrence for one packed decode step."""
    mixed_qkv = case["mixed_qkv"]
    state = case["initial_state"].clone()
    expected_out = torch.zeros(mixed_qkv.shape[0], 1, value_heads, value_dim)
    repeats = value_heads // heads
    for row, slot in enumerate(case["ssm_state_indices"].tolist()):
        if slot <= 0:
            continue
        query = mixed_qkv[row, : heads * key_dim].view(heads, key_dim)
        key = mixed_qkv[row, heads * key_dim : 2 * heads * key_dim].view(heads, key_dim)
        value = mixed_qkv[row, 2 * heads * key_dim :].view(value_heads, value_dim)
        if l2norm:
            query = query / torch.sqrt((query * query).sum(-1, keepdim=True) + 1e-6)
            key = key / torch.sqrt((key * key).sum(-1, keepdim=True) + 1e-6)
        query = (query * scale).repeat_interleave(repeats, dim=0)
        key = key.repeat_interleave(repeats, dim=0)
        gate = case["a"][row] + case["dt_bias"]
        softplus = torch.where(gate <= 20.0, torch.log(1.0 + torch.exp(gate)), gate)
        decay = torch.exp(-case["A_log"].exp() * softplus)
        beta = torch.sigmoid(case["b"][row])
        head_state = state[slot] * decay[:, None, None]
        residual = (value - torch.einsum("hvk,hk->hv", head_state, key)) * beta[:, None]
        head_state = head_state + torch.einsum("hv,hk->hvk", residual, key)
        state[slot] = head_state
        expected_out[row, 0] = torch.einsum("hvk,hk->hv", head_state, query)
    return expected_out, state


def _launch(case, key_dim, value_heads, value_dim, out=None, l2norm=True):
    """Run the real GCU launcher on an already device-resident case."""
    batch = case["mixed_qkv"].shape[0]
    if out is None:
        out = torch.full(
            (batch, 1, value_heads, value_dim),
            float("nan"),
            device=case["mixed_qkv"].device,
        )
    returned_out, returned_state = fused_recurrent_gated_delta_rule_packed_decode_gcu(
        mixed_qkv=case["mixed_qkv"],
        a=case["a"],
        b=case["b"],
        A_log=case["A_log"],
        dt_bias=case["dt_bias"],
        scale=key_dim**-0.5,
        initial_state=case["initial_state"],
        out=out,
        ssm_state_indices=case["ssm_state_indices"],
        use_qk_l2norm_in_kernel=l2norm,
    )
    return out, returned_out, returned_state


@pytest.mark.gpu
def test_packed_decode_returns_caller_buffers_and_matches_cpu_recurrence():
    heads, value_heads, key_dim, value_dim = 2, 4, 16, 32
    case = _cpu_case(2, 4, heads, value_heads, key_dim, value_dim, [1, 3], 71)
    expected_out, expected_state = _cpu_recurrence(
        case, heads, value_heads, key_dim, value_dim, key_dim**-0.5, True
    )
    device_case = {name: tensor.to("gcu") for name, tensor in case.items()}

    out, returned_out, returned_state = _launch(
        device_case, key_dim, value_heads, value_dim
    )

    # The business return is the caller's own buffers, state updated in place.
    assert returned_out is out
    assert returned_state is device_case["initial_state"]
    # Every output row was written (the buffer starts as NaN).
    assert not torch.isnan(out.cpu()).any()
    torch.testing.assert_close(out.cpu(), expected_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        device_case["initial_state"].cpu(), expected_state, rtol=1e-4, atol=1e-4
    )


@pytest.mark.gpu
def test_packed_decode_sentinel_indices_write_zero_output_and_keep_state():
    heads, value_heads, key_dim, value_dim = 1, 2, 8, 20
    slots, tail = 4, 8
    indices = [2, 0, 3, -1]
    generator = torch.Generator().manual_seed(72)
    cpu_storage = (
        torch.randn(
            slots, value_heads * value_dim * key_dim + tail, generator=generator
        )
        * 0.1
    )
    cpu_case = _cpu_case(
        len(indices),
        slots,
        heads,
        value_heads,
        key_dim,
        value_dim,
        indices,
        73,
        initial_state=cpu_storage[:, :-tail].view(
            slots, value_heads, value_dim, key_dim
        ),
    )
    expected_out, expected_state = _cpu_recurrence(
        cpu_case, heads, value_heads, key_dim, value_dim, key_dim**-0.5, True
    )

    device_storage = cpu_storage.to("gcu")
    device_case = {name: tensor.to("gcu") for name, tensor in cpu_case.items()}
    device_case["initial_state"] = device_storage[:, :-tail].view(
        slots, value_heads, value_dim, key_dim
    )

    out, _, returned_state = _launch(device_case, key_dim, value_heads, value_dim)

    assert returned_state is device_case["initial_state"]
    actual_out = out.cpu()
    actual_storage = device_storage.cpu()
    # Sentinel rows are explicitly zero-written, not leftover buffer memory.
    for row in (1, 3):
        assert torch.equal(actual_out[row], torch.zeros_like(actual_out[row]))
    torch.testing.assert_close(
        actual_out[[0, 2]], expected_out[[0, 2]], rtol=1e-4, atol=1e-4
    )
    # Unselected slots and every padded tail column are untouched.
    torch.testing.assert_close(
        actual_storage[[0, 1]], cpu_storage[[0, 1]], rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual_storage[:, -tail:], cpu_storage[:, -tail:], rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual_storage[[2, 3], :-tail].view(2, value_heads, value_dim, key_dim),
        expected_state[[2, 3]],
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        ("mixed_qkv", "`mixed_qkv` must be a 2D tensor"),
        ("a", "Mismatched batch sizes"),
        ("initial_state", "`initial_state` must be a 4D tensor"),
        ("out", "`out` must have shape"),
    ],
)
def test_packed_decode_rejects_malformed_inputs(corrupt, message):
    heads, value_heads, key_dim, value_dim = 2, 4, 16, 32
    case = _cpu_case(2, 4, heads, value_heads, key_dim, value_dim, [1, 2], 74)
    device_case = {name: tensor.to("gcu") for name, tensor in case.items()}
    out = torch.empty(2, 1, value_heads, value_dim, device="gcu")
    if corrupt == "mixed_qkv":
        device_case["mixed_qkv"] = device_case["mixed_qkv"].unsqueeze(1)
    elif corrupt == "a":
        device_case["a"] = torch.randn(3, value_heads, device="gcu")
    elif corrupt == "initial_state":
        device_case["initial_state"] = device_case["initial_state"][0]
    elif corrupt == "out":
        out = torch.empty(2, 2, value_heads, value_dim, device="gcu")

    with pytest.raises(ValueError, match=message):
        _launch(device_case, key_dim, value_heads, value_dim, out=out)


@pytest.mark.parametrize(
    "programs_per_head,batch_value_heads",
    [
        # Decode batch 512 with one value head is the fix's motivating case:
        # the upstream grid puts all 512 programs on the 255-capped axis.
        (1, 512),
        # Production geometry: batch 512 with 32 value heads and V=256.
        (2, 16384),
        # Crossing grid.x's cap forces the two-axis split.
        (1, 65536),
    ],
)
def test_packed_decode_grid_covers_decode_workloads_within_gcu_limits(
    programs_per_head, batch_value_heads
):
    grid_x, grid_y = _gcu_grid(programs_per_head, batch_value_heads)

    assert grid_x <= GCU_MAX_GRID_X
    assert grid_y <= GCU_MAX_GRID_YZ
    assert grid_x * grid_y >= programs_per_head * batch_value_heads


def test_packed_decode_grid_saturates_axes_beyond_representable_programs():
    # Beyond GCU_MAX_GRID_X * GCU_MAX_GRID_YZ programs no 2D GCU grid can
    # represent the whole workload: the launcher saturates both axes, so
    # programs above the 65535*255 ceiling would be skipped entirely.  Real
    # decode batches never reach this size; this pins the defensive
    # saturation behavior.
    grid_x, grid_y = _gcu_grid(4, 5_000_000)

    assert grid_x == GCU_MAX_GRID_X
    assert grid_y == GCU_MAX_GRID_YZ
