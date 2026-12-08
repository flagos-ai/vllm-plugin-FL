# Copyright (c) 2026 BAAI. All rights reserved.

"""Enflame contracts for the fused sigmoid-gating delta-rule launcher.

The GCU launcher uses a flattened two-dimensional grid and selects masks
for partial key and value tiles. Host tests capture launch arguments without
running the kernel. Device tests compare outputs and recurrent states with
an independent float64 CPU recurrence and check continuous-batching writes.
"""

import math
import os

import pytest
import torch

# Other vendor CI jobs collect this tree without an Enflame runtime.
_test_platform = os.environ.get("FL_TEST_PLATFORM")
if _test_platform and _test_platform != "enflame":
    pytest.skip("GCU-specific unit tests only run on Enflame", allow_module_level=True)

from vllm_fl.dispatch.backends.vendor.gcu.impl import fused_sigmoid_gating
from vllm_fl.dispatch.backends.vendor.gcu.impl.fused_sigmoid_gating import (
    fused_sigmoid_gating_delta_rule_update_gcu,
)


def _recurrence(query, key, value, a, b, A_log, dt_bias, initial_state, scale):
    """Independent fp64 CPU recurrence for one (sequence, value-head) pair.

    Mirrors the kernel math: ``x = a + dt_bias``
    through the thresholded softplus gives the decay ``exp(-exp(A_log) *
    softplus)``; the gated delta rule then runs ``h <- h * decay``,
    ``v' = (v - h k) * sigmoid(b)``, ``h <- h + v' (x) k`` and
    ``o = h (q * scale)``.  The state is ``(V, K)``, inputs per token.
    """
    state = initial_state.to(torch.float64).clone()
    outputs = []
    states = []
    for t in range(query.shape[0]):
        q = query[t].to(torch.float64) * scale
        k = key[t].to(torch.float64)
        v = value[t].to(torch.float64)
        x = a[t].to(torch.float64) + dt_bias.to(torch.float64)
        # Kernel softplus with the launcher defaults beta=1.0, threshold=20.
        softplus = torch.log1p(torch.exp(x)) if x <= 20.0 else x
        decay = torch.exp(-torch.exp(A_log.to(torch.float64)) * softplus)
        gate = torch.sigmoid(b[t].to(torch.float64))
        state = state * decay
        residual = (v - state @ k) * gate
        state = state + residual[:, None] * k[None, :]
        outputs.append(state @ q)
        states.append(state.clone())
    return torch.stack(outputs), torch.stack(states)


@pytest.mark.gpu
def test_sigmoid_gating_matches_cpu_recurrence_with_state_trajectory():
    # Fixed two-token recurrence: expected
    # o[0] = [0.1778630163, 0.3732674889], o[1] = [0.0565902272, 0.2201900378]
    # and the trajectory states [[0.16169365, 0.32338730], ...] /
    # [[0.25150665, 0.15370124], ...] were derived by hand before this test.
    q = torch.tensor([[[[0.60, 0.80]], [[-0.10, 0.90]]]])  # (B,T,H,K)
    k = torch.tensor([[[[0.20, 0.40]], [[0.50, -0.30]]]])
    v = torch.tensor([[[[1.00, 2.00]], [[0.70, -0.40]]]])  # (B,T,HV,V)
    a = torch.tensor([[[0.30], [-0.20]]])  # (B,T,HV)
    b = torch.tensor([[[0.10], [-0.50]]])
    A_log = torch.tensor([math.log(0.5)])
    dt_bias = torch.tensor([0.10])
    initial_state = torch.tensor([[[[0.10, 0.20], [0.30, 0.40]]]])  # (B,HV,V,K)
    scale = 0.5
    expected_o, expected_trace = _recurrence(
        q[0, :, 0],
        k[0, :, 0],
        v[0, :, 0],
        a[0, :, 0],
        b[0, :, 0],
        A_log[0],
        dt_bias[0],
        initial_state[0, 0],
        scale,
    )
    device = {
        name: tensor.to("gcu")
        for name, tensor in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("a", a),
            ("b", b),
            ("A_log", A_log),
            ("dt_bias", dt_bias),
            ("initial_state", initial_state),
        )
    }

    o, final_state = fused_sigmoid_gating_delta_rule_update_gcu(
        A_log=device["A_log"],
        a=device["a"],
        b=device["b"],
        dt_bias=device["dt_bias"],
        q=device["q"],
        k=device["k"],
        v=device["v"],
        scale=scale,
        initial_state=device["initial_state"],
        inplace_final_state=False,
    )

    assert o.shape == (1, 2, 1, 2)
    # Without continuous batching the kernel writes a per-token trajectory
    # buffer instead of updating the pool in place.
    assert final_state.shape == (2, 1, 2, 2)
    assert final_state is not device["initial_state"]
    torch.testing.assert_close(
        o[0, :, 0].cpu(), expected_o.to(torch.float32), rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        final_state[:, 0].cpu(),
        expected_trace.to(torch.float32),
        rtol=1e-4,
        atol=1e-4,
    )


@pytest.mark.gpu
def test_sigmoid_gating_varlen_sentinel_updates_only_selected_slot(monkeypatch):
    # Varlen token stream cu_seqlens=[0, 2, 5] over a six-slot pool: seq0
    # (tokens 0-1) owns slot 3, seq1 (tokens 2-4) is the sentinel.  The 2-D
    # state indices carry one slot column per token because the kernel
    # addresses indices[i_n, i_t] (flat ``i_n * stride_indices_seq + i_t``),
    # so seq0 stores both tokens back into slot 3 and the sentinel's leading
    # 0 makes its program return before reading the pool or writing output.
    value_heads, value_dim, key_dim = 2, 2, 2
    q = torch.tensor(
        [
            [
                [[0.60, 0.80]],
                [[-0.10, 0.90]],
                [[9.9, 9.9]],
                [[9.9, 9.9]],
                [[9.9, 9.9]],
            ],
        ]
    )  # (B,T,H,K)
    k = torch.tensor(
        [
            [
                [[0.20, 0.40]],
                [[0.50, -0.30]],
                [[9.9, 9.9]],
                [[9.9, 9.9]],
                [[9.9, 9.9]],
            ],
        ]
    )
    v = torch.tensor(
        [
            [
                [[1.00, 2.00], [1.00, 2.00]],
                [[0.70, -0.40], [0.70, -0.40]],
                [[9.9, 9.9], [9.9, 9.9]],
                [[9.9, 9.9], [9.9, 9.9]],
                [[9.9, 9.9], [9.9, 9.9]],
            ],
        ]
    )  # (B,T,HV,V)
    a = torch.tensor(
        [
            [
                [0.30, 0.00],
                [-0.20, 1.00],
                [1.5, 1.5],
                [1.5, 1.5],
                [1.5, 1.5],
            ],
        ]
    )  # (B,T,HV)
    b = torch.tensor(
        [
            [
                [0.10, -0.30],
                [-0.50, 0.40],
                [0.7, 0.7],
                [0.7, 0.7],
                [0.7, 0.7],
            ],
        ]
    )
    A_log = torch.tensor([math.log(0.5), math.log(0.25)])
    dt_bias = torch.tensor([0.10, -0.20])
    cu_seqlens = torch.tensor([0, 2, 5], dtype=torch.int32)
    ssm_state_indices = torch.tensor([[3, 3, 3], [0, 0, 0]], dtype=torch.int32)
    cpu_pool = (
        torch.arange(
            6 * value_heads * value_dim * key_dim, dtype=torch.float32
        ).reshape(6, value_heads, value_dim, key_dim)
        * 0.05
    )
    cpu_pool[3, 0] = torch.tensor([[0.10, 0.20], [0.30, 0.40]])
    cpu_pool[3, 1] = torch.tensor([[-0.10, 0.05], [0.25, -0.15]])
    # Slot 0 doubles as the sentinel-skip witness: a broken sentinel check
    # would load it as seq1's initial state.  The other unselected slots keep
    # non-zero values so any stray kernel write breaks the bit-for-bit
    # comparison below.
    cpu_pool[0] = torch.tensor(
        [[[0.30, -0.20], [0.10, 0.50]], [[0.15, 0.05], [-0.25, 0.35]]]
    )
    # scale=None keeps the launcher default K**-0.5.
    expected_scale = key_dim**-0.5
    expected_seq0_o = torch.zeros(2, value_heads, value_dim, dtype=torch.float64)
    expected_slot3 = cpu_pool[3].to(torch.float64).clone()
    for hv in range(value_heads):
        outs, trace = _recurrence(
            q[0, :2, 0],
            k[0, :2, 0],
            v[0, :2, hv],
            a[0, :2, hv],
            b[0, :2, hv],
            A_log[hv],
            dt_bias[hv],
            cpu_pool[3, hv],
            expected_scale,
        )
        expected_seq0_o[:, hv] = outs
        expected_slot3[hv] = trace[-1]
    device = {
        name: tensor.to("gcu")
        for name, tensor in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("a", a),
            ("b", b),
            ("A_log", A_log),
            ("dt_bias", dt_bias),
            ("initial_state", cpu_pool),
            ("cu_seqlens", cu_seqlens),
            ("ssm_state_indices", ssm_state_indices),
        )
    }

    # Seed the output allocation so the skipped rows can be checked exactly.
    allocate_output = device["q"].new_empty
    sentinel_output = -123.0

    def new_empty(*shape, **kwargs):
        return allocate_output(*shape, **kwargs).fill_(sentinel_output)

    monkeypatch.setattr(device["q"], "new_empty", new_empty)

    o, final_state = fused_sigmoid_gating_delta_rule_update_gcu(
        A_log=device["A_log"],
        a=device["a"],
        b=device["b"],
        dt_bias=device["dt_bias"],
        q=device["q"],
        k=device["k"],
        v=device["v"],
        initial_state=device["initial_state"],
        cu_seqlens=device["cu_seqlens"],
        ssm_state_indices=device["ssm_state_indices"],
    )

    assert o.shape == (1, 5, value_heads, value_dim)
    # Continuous batching updates the caller's pool in place.
    assert final_state is device["initial_state"]
    actual_o = o[0].cpu()
    torch.testing.assert_close(
        actual_o[:2], expected_seq0_o.to(torch.float32), rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        actual_o[2:], torch.full_like(actual_o[2:], sentinel_output), rtol=0, atol=0
    )
    actual_pool = final_state.cpu()
    torch.testing.assert_close(
        actual_pool[3], expected_slot3.to(torch.float32), rtol=1e-4, atol=1e-4
    )
    untouched = [0, 1, 2, 4, 5]
    torch.testing.assert_close(
        actual_pool[untouched], cpu_pool[untouched], rtol=0, atol=0
    )


@pytest.mark.gpu
def test_sigmoid_gating_1d_state_indices_map_batch_to_slots():
    # Non-varlen continuous batching with one token per sequence: the flat
    # kernel address ``i_n * stride_indices_seq + i_t`` resolves to exactly
    # indices[i_n] for the 1-D form, mapping each batch entry to its pool
    # slot.  (Sequences longer than one token would make the address drift
    # into neighbouring entries; that combination is left to the upstream
    # owner, and production prefill passes the 2-D per-token form.)
    q = torch.tensor([[[[0.60, 0.80]]], [[[-0.10, 0.90]]]])  # (B,T,H,K)
    k = torch.tensor([[[[0.20, 0.40]]], [[[-0.30, 0.50]]]])
    v = torch.tensor([[[[1.00, 2.00]]], [[[0.70, -0.40]]]])  # (B,T,HV,V)
    a = torch.tensor([[[0.30]], [[-0.20]]])  # (B,T,HV)
    b = torch.tensor([[[0.10]], [[-0.50]]])
    A_log = torch.tensor([math.log(0.5)])
    dt_bias = torch.tensor([0.10])
    ssm_state_indices = torch.tensor([2, 4], dtype=torch.int32)
    cpu_pool = (
        torch.arange(6 * 1 * 2 * 2, dtype=torch.float32).reshape(6, 1, 2, 2) * 0.05
    )
    cpu_pool[2, 0] = torch.tensor([[0.10, 0.20], [0.30, 0.40]])
    cpu_pool[4, 0] = torch.tensor([[-0.10, 0.05], [0.25, -0.15]])
    expected_scale = 2**-0.5
    expected_o = torch.zeros(2, 1, 2, dtype=torch.float64)
    expected_pool = cpu_pool.to(torch.float64).clone()
    for row, slot in enumerate((2, 4)):
        outs, trace = _recurrence(
            q[row, :, 0],
            k[row, :, 0],
            v[row, :, 0],
            a[row, :, 0],
            b[row, :, 0],
            A_log[0],
            dt_bias[0],
            cpu_pool[slot, 0],
            expected_scale,
        )
        expected_o[row, 0] = outs[0]
        expected_pool[slot, 0] = trace[-1]
    device = {
        name: tensor.to("gcu")
        for name, tensor in (
            ("q", q),
            ("k", k),
            ("v", v),
            ("a", a),
            ("b", b),
            ("A_log", A_log),
            ("dt_bias", dt_bias),
            ("initial_state", cpu_pool),
            ("ssm_state_indices", ssm_state_indices),
        )
    }

    o, final_state = fused_sigmoid_gating_delta_rule_update_gcu(
        A_log=device["A_log"],
        a=device["a"],
        b=device["b"],
        dt_bias=device["dt_bias"],
        q=device["q"],
        k=device["k"],
        v=device["v"],
        initial_state=device["initial_state"],
        ssm_state_indices=device["ssm_state_indices"],
    )

    assert o.shape == (2, 1, 1, 2)
    assert final_state is device["initial_state"]
    torch.testing.assert_close(
        o[:, :, 0].cpu(), expected_o.to(torch.float32), rtol=1e-4, atol=1e-4
    )
    actual_pool = final_state.cpu()
    torch.testing.assert_close(
        actual_pool[[2, 4]],
        expected_pool[[2, 4]].to(torch.float32),
        rtol=1e-4,
        atol=1e-4,
    )
    untouched = [0, 1, 3, 5]
    torch.testing.assert_close(
        actual_pool[untouched], cpu_pool[untouched], rtol=0, atol=0
    )


def test_sigmoid_gating_rejects_unflattened_varlen_batch():
    # cu_seqlens requires the token stream flattened under batch 1; the
    # launcher raises before touching the device or launching the kernel.
    q = torch.zeros(2, 3, 1, 2)
    k = torch.zeros(2, 3, 1, 2)
    v = torch.zeros(2, 3, 1, 2)
    a = torch.zeros(2, 3, 1)
    b = torch.zeros(2, 3, 1)

    with pytest.raises(ValueError, match="expected to be 1"):
        fused_sigmoid_gating_delta_rule_update_gcu(
            A_log=torch.zeros(1),
            a=a,
            b=b,
            dt_bias=torch.zeros(1),
            q=q,
            k=k,
            v=v,
            initial_state=torch.zeros(4, 1, 2, 2),
            cu_seqlens=torch.tensor([0, 3, 5], dtype=torch.int32),
        )


@pytest.mark.parametrize("scale", [0.0, -1.0])
def test_sigmoid_gating_rejects_non_positive_scale(scale):
    q = torch.zeros(1, 2, 1, 2)
    k = torch.zeros(1, 2, 1, 2)
    v = torch.zeros(1, 2, 1, 2)

    with pytest.raises(AssertionError, match="scale must be positive"):
        fused_sigmoid_gating_delta_rule_update_gcu(
            A_log=torch.zeros(1),
            a=torch.zeros(1, 2, 1),
            b=torch.zeros(1, 2, 1),
            dt_bias=torch.zeros(1),
            q=q,
            k=k,
            v=v,
            scale=scale,
            initial_state=torch.zeros(1, 1, 2, 2),
        )


@pytest.mark.parametrize(
    ("batch", "key_dim", "value_dim", "expected_grid", "expected_tiles"),
    [
        (256, 2, 2, (256, 1), (2, 2, 1, False, False)),
        (2, 3, 33, (4, 1), (4, 32, 2, True, True)),
    ],
)
def test_sigmoid_gating_passes_grid_and_tile_masks(
    monkeypatch, batch, key_dim, value_dim, expected_grid, expected_tiles
):
    launch = {}

    class RecordingKernel:
        def __getitem__(self, grid):
            launch["grid"] = grid
            return self.record

        def record(self, **kwargs):
            launch.update(kwargs)

    monkeypatch.setattr(fused_sigmoid_gating, "_kernel_gcu", RecordingKernel())
    q = torch.zeros(batch, 1, 1, 2 * key_dim)[..., ::2]
    k = torch.zeros(batch, 1, 1, key_dim)
    v = torch.zeros(batch, 1, 1, value_dim)
    initial_state = torch.zeros(batch + 1, 1, value_dim, key_dim)
    output, final_state = fused_sigmoid_gating_delta_rule_update_gcu(
        A_log=torch.zeros(1),
        a=torch.zeros(batch, 1, 1),
        b=torch.zeros(batch, 1, 1),
        dt_bias=torch.zeros(1),
        q=q,
        k=k,
        v=v,
        initial_state=initial_state,
        ssm_state_indices=torch.arange(1, batch + 1, dtype=torch.int32),
    )

    assert launch["grid"] == expected_grid
    tile_args = tuple(launch[key] for key in ("BK", "BV", "NV", "MASK_K", "MASK_V"))
    assert tile_args == expected_tiles
    assert launch["q"].is_contiguous()
    torch.testing.assert_close(launch["q"], q)
    assert launch["k"] is k
    assert launch["scale"] == key_dim**-0.5
    assert output.shape == v.shape
    assert final_state is initial_state


@pytest.mark.parametrize(
    ("work_items", "expected_grid"),
    [(65536, (65535, 2)), (65535 * 255, (65535, 255))],
)
def test_sigmoid_gating_grid_respects_gcu_axis_limits(work_items, expected_grid):
    assert fused_sigmoid_gating._gcu_grid(work_items) == expected_grid
