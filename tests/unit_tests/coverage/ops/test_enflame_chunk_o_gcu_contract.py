# Copyright (c) 2026 BAAI. All rights reserved.

"""Enflame S60 contracts for the GCU chunked attention-output launcher.

``chunk_fwd_o`` (vllm_fl/dispatch/backends/vendor/gcu/impl/chunk_o_gcu.py:151)
is the FLA chunked output projection patched onto the upstream op by
``gcu/impl/fla_grid.py``.  The upstream launcher maps every
``(chunk, batch, head, value-tile)`` program onto the single capped ``grid.x``
axis; the GCU variant flattens the same logical program IDs through
``gcu_flat_grid`` so the launch stays inside the hardware limits.  The
enflame unit baseline leaves the launcher uncovered, so these contracts lock,
with real GCU tensors and an independent fp64 CPU reference:

* the chunked state contribution ``scale * q @ h^T`` plus the causal
  intra-chunk attention term ``scale * (q k^T) v``;
* the optional cumulative log-decay factor ``g`` on both terms;
* the caller-provided ``core_attn_out`` buffer and its size guard, and the
  varlen path where chunk indices come from ``cu_seqlens``.

Vendor scope: enflame-only increment under ``tests/unit_tests/coverage/``.
"""

import os

import pytest
import torch

# Vendor-scope gate, following tests/unit_tests/dispatch/test_gcu_fla.py: every
# vendor CI job runs the whole ``tests/unit_tests`` tree on hardware without a
# GCU runtime, so non-enflame platforms must skip this module before its vendor
# import.
_test_platform = os.environ.get("FL_TEST_PLATFORM")
if _test_platform and _test_platform != "enflame":
    pytest.skip("GCU-specific unit tests only run on Enflame", allow_module_level=True)

from vllm_fl.dispatch.backends.vendor.gcu.impl.chunk_o_gcu import chunk_fwd_o


def _sequence_ranges(cu_seqlens, batch, tokens):
    """Return the flat ``(bos, eos)`` token ranges of every sequence."""
    if cu_seqlens is None:
        return [(index * tokens, (index + 1) * tokens) for index in range(batch)]
    bounds = cu_seqlens.cpu().tolist()
    return list(zip(bounds[:-1], bounds[1:]))


def _cpu_chunk_o(q, k, v, h, g, scale, cu_seqlens, chunk_size):
    """Independent fp64 reference for the chunked attention-output math.

    Mirrors the kernel: every chunk owns one ``(V, K)`` recurrent state, the
    output is ``scale * (q @ h^T) * exp(g_t)`` for the inter-chunk part and
    ``scale * sum_{s<=t} (q k_s) * exp(g_t - g_s) * v_s`` for the causal
    intra-chunk part (source lines 100-148).
    """
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    h64 = h.to(torch.float64)
    g64 = None if g is None else g.to(torch.float64)
    out = torch.zeros_like(v64)
    chunk_id = 0
    for bos, eos in _sequence_ranges(cu_seqlens, q.shape[0], q.shape[1]):
        num_tokens = eos - bos
        num_chunks = -(-num_tokens // chunk_size)
        for chunk in range(num_chunks):
            start = bos + chunk * chunk_size
            end = min(start + chunk_size, eos)
            state = h64[chunk_id]
            for token in range(start, end):
                query = q64[0, token, 0]
                acc = scale * (state @ query)
                if g64 is not None:
                    acc = acc * torch.exp(g64[0, token, 0])
                for source in range(start, token + 1):
                    weight = torch.dot(query, k64[0, source, 0])
                    if g64 is not None:
                        weight = weight * torch.exp(
                            g64[0, token, 0] - g64[0, source, 0]
                        )
                    acc = acc + scale * weight * v64[0, source, 0]
                out[0, token, 0] = acc
            chunk_id += 1
    return out


def _chunk_case(batch, tokens, heads, key_dim, value_dim, chunks, seed):
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, tokens, 1, key_dim, generator=generator) * 0.5
    k = torch.randn(batch, tokens, 1, key_dim, generator=generator) * 0.5
    v = torch.randn(batch, tokens, heads, value_dim, generator=generator) * 0.5
    h = torch.randn(chunks * heads, value_dim, key_dim, generator=generator) * 0.5
    return q, k, v, h


def _run_gcu(case, scale, g=None, cu_seqlens=None, chunk_size=16, buffer=None):
    q, k, v, h = (tensor.to("gcu") for tensor in case)
    return chunk_fwd_o(
        q,
        k,
        v,
        h,
        g=None if g is None else g.to("gcu"),
        scale=scale,
        cu_seqlens=None if cu_seqlens is None else cu_seqlens.to("gcu"),
        chunk_size=chunk_size,
        core_attn_out=buffer,
    )


@pytest.mark.gpu
def test_chunk_o_single_chunk_matches_cpu_reference():
    case = _chunk_case(1, 8, 1, 16, 16, 1, 81)
    q, k, v, h = case
    expected = _cpu_chunk_o(q, k, v, h, None, 0.5, None, 16)

    out = _run_gcu(case, scale=0.5)

    assert out.shape == v.shape
    torch.testing.assert_close(out.cpu().double(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_chunk_o_multi_chunk_decay_matches_cpu_reference():
    # T=40 with BT=16 spans three chunks; ``g`` exercises the cumulative
    # log-decay factor on the state and causal terms (kernel USE_G branch).
    case = _chunk_case(1, 40, 1, 16, 16, 3, 82)
    q, k, v, h = case
    generator = torch.Generator().manual_seed(83)
    g = torch.randn(1, 40, 1, generator=generator) * 0.25
    expected = _cpu_chunk_o(q, k, v, h, g, 1.0 / 4.0, None, 16)

    out = _run_gcu(case, scale=1.0 / 4.0, g=g)

    torch.testing.assert_close(out.cpu().double(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_chunk_o_varlen_matches_cpu_reference_and_default_scale():
    # cu_seqlens=[0, 3, 8] with BT=16 gives one chunk per sequence; the
    # launcher derives chunk_indices and the default scale K**-0.5.
    case = _chunk_case(1, 8, 1, 16, 16, 2, 84)
    q, k, v, h = case
    cu_seqlens = torch.tensor([0, 3, 8], dtype=torch.int32)
    expected = _cpu_chunk_o(q, k, v, h, None, 16**-0.5, cu_seqlens, 16)

    out = _run_gcu(case, scale=None, cu_seqlens=cu_seqlens)

    torch.testing.assert_close(out.cpu().double(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_chunk_o_writes_into_caller_output_buffer():
    case = _chunk_case(1, 8, 1, 16, 16, 1, 85)
    q, k, v, h = case
    expected = _cpu_chunk_o(q, k, v, h, None, 0.5, None, 16)
    buffer = torch.full((v.numel() + 8,), float("nan"), dtype=v.dtype, device="gcu")

    out = _run_gcu(case, scale=0.5, buffer=buffer)

    assert out.data_ptr() == buffer.data_ptr()
    assert out.shape == v.shape
    torch.testing.assert_close(out.cpu().double(), expected, rtol=1e-4, atol=1e-4)
    assert torch.isnan(buffer[v.numel() :]).all()


@pytest.mark.gpu
def test_chunk_o_rejects_too_small_output_buffer():
    case = _chunk_case(1, 8, 1, 16, 16, 1, 86)
    buffer = torch.empty(case[2].numel() - 1, dtype=torch.float32, device="gcu")

    with pytest.raises(AssertionError, match="core_attn_out too small"):
        _run_gcu(case, scale=0.5, buffer=buffer)
