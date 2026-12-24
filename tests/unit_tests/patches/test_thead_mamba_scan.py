# Copyright (c) 2026 BAAI. All rights reserved.

"""Unit tests for the T-Head ``_C::selective_scan_fwd`` fallback."""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.thead.patches import mamba_scan


@pytest.fixture(autouse=True)
def require_thead_ppu():
    """The Triton fallback is only installed on T-Head PPU."""

    if not torch.cuda.is_available():
        pytest.skip("THead PPU accelerator required")
    vllm_platforms = pytest.importorskip("vllm.platforms")
    if getattr(vllm_platforms.current_platform, "vendor_name", None) != "thead":
        pytest.skip(
            "T-Head PPU selective_scan_fwd fallback test; "
            "other backends use the native kernel or a different device"
        )


def _reference_selective_scan(u, delta, A, B, C, D, z, delta_bias, delta_softplus):
    """Sequential Mamba-1 selective scan in pure PyTorch."""
    batch, dim, seqlen = u.shape
    dstate = A.shape[1]
    ngroups = B.shape[1]
    ratio = dim // ngroups
    B_exp = B.repeat_interleave(ratio, dim=1).float()
    C_exp = C.repeat_interleave(ratio, dim=1).float()

    state = torch.zeros(batch, dim, dstate, dtype=torch.float32, device=u.device)
    out = torch.empty(batch, dim, seqlen, dtype=torch.float32, device=u.device)
    z_out = (
        torch.empty(batch, dim, seqlen, dtype=torch.float32, device=u.device)
        if z is not None
        else None
    )
    for t in range(seqlen):
        u_t = u[:, :, t].float()
        dt_t = delta[:, :, t].float()
        if delta_bias is not None:
            dt_t = dt_t + delta_bias.float()[None, :]
        if delta_softplus:
            dt_t = torch.where(dt_t <= 20.0, torch.log(torch.exp(dt_t) + 1.0), dt_t)
        decay = torch.exp(dt_t[:, :, None] * A.float()[None, :, :])
        state = decay * state + (dt_t * u_t)[:, :, None] * B_exp[:, :, :, t]
        y = (state * C_exp[:, :, :, t]).sum(-1)
        if D is not None:
            y = y + D.float()[None, :] * u_t
        out[:, :, t] = y
        if z is not None:
            z_t = z[:, :, t].float()
            z_out[:, :, t] = y * z_t * torch.sigmoid(z_t)
    return out, z_out, state


@pytest.mark.gpu
def test_selective_scan_fwd_fallback_matches_reference(device):
    from vllm_fl.ops._C_ops_registry import register_op_schemas

    register_op_schemas()
    assert mamba_scan.install_thead_mamba_scan()

    torch.manual_seed(0)
    batch, dim, dstate, seqlen, ngroups = 2, 4, 8, 5, 2
    u = torch.randn(batch, dim, seqlen, device=device, dtype=torch.bfloat16)
    delta = torch.rand(batch, dim, seqlen, device=device, dtype=torch.float32)
    A = -torch.rand(dim, dstate, device=device, dtype=torch.float32) - 0.1
    B = torch.randn(batch, ngroups, dstate, seqlen, device=device)
    C = torch.randn_like(B)
    D = torch.randn(dim, device=device)
    z = torch.randn(batch, dim, seqlen, device=device, dtype=torch.bfloat16)
    bias = torch.randn(dim, device=device)
    # Slot 0 is vLLM's NULL_BLOCK_ID; cache indices reference slots 1..batch.
    states = torch.zeros(batch + 1, dim, dstate, device=device, dtype=torch.float32)
    cache_indices = torch.arange(1, batch + 1, device=device, dtype=torch.int32)

    expected_out, expected_z, expected_state = _reference_selective_scan(
        u, delta, A, B, C, D, z, bias, True
    )

    delta_actual = delta.clone()
    z_actual = z.clone()
    torch.ops._C.selective_scan_fwd(
        u,
        delta_actual,
        A,
        B,
        C,
        D,
        z_actual,
        bias,
        True,
        None,
        cache_indices,
        None,
        states,
        0,
        1024,
        None,
        None,
        None,
        None,
        None,
    )

    assert torch.allclose(delta_actual, expected_out, atol=2e-2, rtol=2e-2)
    assert torch.allclose(z_actual.float(), expected_z, atol=2e-2, rtol=2e-2)
    assert torch.allclose(states[1:], expected_state, atol=2e-2, rtol=2e-2)
