# Copyright (c) 2026 BAAI. All rights reserved.
"""The GCU mm-encoder attention adapter with a fake Enflame varlen provider."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

from tests.unit_tests.coverage.attention.test_attention_utils_vendors import (  # noqa: E402
    _view_to_4d,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum  # noqa: E402

import vllm_fl.attention.utils as au  # noqa: E402


@pytest.fixture
def fake_flash(monkeypatch):
    """A fake vllm_flash_attn varlen provider recording the call."""
    calls = {}

    def fake_varlen(q, k, v, **kw):
        calls["q"] = q
        calls["k"] = k
        calls["v"] = v
        calls.update(kw)
        # Per-request attention in the flattened (varlen) layout: each
        # request attends over its own keys only.
        scale = kw.get("softmax_scale", 1.0)
        q_len_r, kv_len_r = (
            q.shape[0] // max(k.shape[0] // q.shape[0], 1) or 1,
            k.shape[0],
        )
        rows = q.shape[0]
        per_req = k.shape[0]  # keys per request when cu_seqlens splits evenly
        out_rows = []
        for r in range(rows):
            ki = (r % per_req) if per_req else 0
            scores = (q[r] @ k[ki].t()) * scale
            out_rows.append(torch.softmax(scores, dim=-1) @ v[ki])
        return torch.stack(out_rows)

    provider = ModuleType("vllm_flash_attn")
    provider.flash_attn_varlen_func = fake_varlen
    vllm_pkg = ModuleType("vllm")
    monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", provider)
    # The adapter does `from flash_attn.vllm_flash_attn import flash_attn_varlen_func`
    flash_attn = ModuleType("flash_attn")
    flash_attn.vllm_flash_attn = provider
    monkeypatch.setitem(sys.modules, "flash_attn", flash_attn)
    monkeypatch.setitem(sys.modules, "flash_attn.vllm_flash_attn", provider)
    return calls


def _gcu_encoder(num_heads=4, num_kv_heads=2, head_dim=8):
    def _view(query, key, value, bsz, q_len, kv_len):
        return _view_to_4d(
            query,
            key,
            value,
            bsz,
            q_len,
            kv_len,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )

    return SimpleNamespace(
        attn_backend=AttentionBackendEnum.FLASH_ATTN,
        scale=0.25,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        view_qkv_to_4d=_view,
        _fl_gcu_original_forward_native=lambda *a, **k: "native-fallback",
    )


class TestGcuForwardMmAttention:
    def test_non_flash_backend_falls_back_to_native(self):
        self_ = _gcu_encoder()
        self_.attn_backend = AttentionBackendEnum.TRITON_ATTN
        out = au._gcu_forward_mm_attention(
            self_, torch.zeros(1, 2, 16), torch.zeros(1, 2, 16), torch.zeros(1, 2, 16)
        )
        assert out == "native-fallback"

    def test_dense_batch_routes_through_varlen(self, fake_flash):
        torch.manual_seed(0)
        bsz, q_len, kv_len, heads, kv_heads, hd = 2, 4, 4, 4, 4, 8
        self_ = _gcu_encoder(heads, kv_heads, hd)

        q3 = torch.randn(bsz, q_len, heads * hd)
        k3 = torch.randn(bsz, kv_len, kv_heads * hd)
        v3 = torch.randn(bsz, kv_len, kv_heads * hd)

        out = au._gcu_forward_mm_attention(self_, q3, k3, v3)
        assert out.shape == (bsz, q_len, heads * hd)

        # Routing contract: the provider saw the flattened layout and the
        # production scale, and the output is reshaped back to 3D.
        assert fake_flash["softmax_scale"] == 0.25
        assert fake_flash["q"].shape[0] == bsz * q_len
        assert fake_flash["causal"] is False
        assert fake_flash["fa_version"] == 2

    def test_cu_seqlens_path_reads_max_seqlen(self, fake_flash):
        torch.manual_seed(1)
        bsz, q_len, kv_len, heads, hd = 1, 3, 3, 2, 8
        self_ = _gcu_encoder(heads, heads, hd)

        q3 = torch.randn(bsz, q_len, heads * hd)
        k3 = torch.randn(bsz, kv_len, heads * hd)
        v3 = torch.randn(bsz, kv_len, heads * hd)
        cu = torch.tensor([0, q_len], dtype=torch.int32)

        out = au._gcu_forward_mm_attention(
            self_, q3, k3, v3, cu_seqlens=cu, max_seqlen=torch.tensor(q_len)
        )
        assert out.shape == (bsz, q_len, heads * hd)
        assert fake_flash["max_seqlen_q"] == q_len

    def test_4d_inputs_pass_through_view(self, fake_flash):
        torch.manual_seed(2)
        bsz, q_len, kv_len, heads, hd = 1, 3, 3, 2, 4
        self_ = _gcu_encoder(heads, heads, hd)
        q4 = torch.randn(bsz, q_len, heads, hd)
        k4 = torch.randn(bsz, kv_len, heads, hd)
        v4 = torch.randn(bsz, kv_len, heads, hd)

        out = au._gcu_forward_mm_attention(self_, q4, k4, v4)
        # 4D callers get the 4D layout back (is_reshaped is False).
        assert out.shape == (bsz, q_len, heads, hd)
