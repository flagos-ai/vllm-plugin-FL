# Copyright (c) 2026 BAAI. All rights reserved.

"""Compatibility tests for the MUSA FlagGems boundary helpers."""

import sys
import types

import torch


def test_silu_and_mul_falls_back_when_fused_symbol_is_missing(monkeypatch):
    """A present module without the symbol must use the deprecated import."""
    from vllm_fl.dispatch.backends.flaggems.impl import musa_ops

    calls = []
    fused = types.ModuleType("flag_gems.fused.silu_and_mul")
    deprecated = types.ModuleType("flag_gems.deprecated.silu_and_mul")

    def fake_silu_and_mul_out(gate, up, out):
        calls.append((gate, up, out))

    deprecated.silu_and_mul_out = fake_silu_and_mul_out
    monkeypatch.setitem(sys.modules, "flag_gems.fused.silu_and_mul", fused)
    monkeypatch.setitem(sys.modules, "flag_gems.deprecated.silu_and_mul", deprecated)

    x = torch.arange(16, dtype=torch.float32).reshape(2, 8)
    out = torch.empty((2, 4), dtype=torch.float32)

    musa_ops._silu_and_mul(out, x)

    assert len(calls) == 1
    assert calls[0][0].data_ptr() == x[:, :4].data_ptr()
    assert calls[0][1].data_ptr() == x[:, 4:].data_ptr()
    assert calls[0][2] is out
