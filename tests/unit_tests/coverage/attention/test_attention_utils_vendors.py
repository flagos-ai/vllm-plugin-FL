# Copyright (c) 2026 BAAI. All rights reserved.
"""TXDA and GCU mm-encoder attention adapters on CPU tensors.

The adapters are plain functions taking a ``self``-shaped namespace, so
they run unchanged against CPU tensors with an independent explicit-softmax
oracle, and the dispatcher is driven through fake vllm module trees.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

ROOT = Path(__file__).resolve().parents[4]


def _load_module(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "vllm_fl/attention/utils.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


au = _load_module("_fl_attention_utils_cov_test")


def _oracle_sdpa(query, key, value, scale):
    """Dense scaled-dot-product attention with plain PyTorch ops."""
    scores = torch.matmul(query, key.transpose(-2, -1)) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, value)


def _make_encoder(num_heads=8, num_kv_heads=4, head_dim=16, scale=0.25):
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
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        scale=scale,
        attn_backend=SimpleNamespace(),  # unused by _txda_forward_sdpa
        view_qkv_to_4d=_view,
    )


def _view_to_4d(
    query,
    key,
    value,
    bsz,
    q_len,
    kv_len,
    num_heads=None,
    num_kv_heads=None,
    head_dim=None,
):
    """Match MMEncoderAttention.view_qkv_to_4d on CPU BSHD inputs.

    3D inputs carry (bsz, seq, heads*head_dim); 4D inputs already carry
    (bsz, seq, heads, head_dim) and pass through unchanged.
    """
    if query.dim() == 3:
        hd = head_dim or (query.shape[2] // num_heads if num_heads else None)
        heads = num_heads or (query.shape[2] // hd if hd else 1)
        kv_heads = num_kv_heads or (key.shape[2] // hd if hd else 1)
        return (
            query.view(bsz, q_len, heads, hd),
            key.view(bsz, kv_len, kv_heads, hd),
            value.view(bsz, kv_len, kv_heads, hd),
        )
    return query, key, value


class TestTxdaForwardSdpa:
    """Numeric contract of the TXDA matmul+softmax replacement."""

    def _self(self, num_heads, num_kv_heads):
        return _make_encoder(num_heads=num_heads, num_kv_heads=num_kv_heads)

    @pytest.mark.parametrize("bsz,q_len,kv_len", [(1, 5, 5), (2, 7, 7), (3, 12, 12)])
    def test_matches_sdpa_oracle(self, bsz, q_len, kv_len):
        torch.manual_seed(0)
        hd, heads, kv_heads = 16, 8, 8
        self_ = self._self(heads, kv_heads)
        query = torch.randn(bsz, q_len, heads * hd)
        key = torch.randn(bsz, kv_len, kv_heads * hd)
        value = torch.randn(bsz, kv_len, kv_heads * hd)

        out = au._txda_forward_sdpa(self_, query, key, value, cu_seqlens=[0, q_len])

        q4, k4, v4 = self_.view_qkv_to_4d(query, key, value, bsz, q_len, kv_len)
        expected = _oracle_sdpa(
            q4.transpose(1, 2), k4.transpose(1, 2), v4.transpose(1, 2), 0.25
        )
        expected = expected.transpose(1, 2).reshape(bsz, q_len, -1)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    def test_grouped_query_attention_repeats_kv_heads(self):
        torch.manual_seed(1)
        bsz, q_len, kv_len, hd = 1, 6, 6, 16
        self_ = self._self(num_heads=8, num_kv_heads=2)
        query = torch.randn(bsz, q_len, 8 * hd)
        key = torch.randn(bsz, kv_len, 2 * hd)
        value = torch.randn(bsz, kv_len, 2 * hd)

        out = au._txda_forward_sdpa(self_, query, key, value, cu_seqlens=[0, q_len])

        q4, k4, v4 = self_.view_qkv_to_4d(query, key, value, bsz, q_len, kv_len)
        # Oracle expands the KV heads to the full GQA width.
        rep = 8 // 2
        k4 = k4.repeat_interleave(rep, dim=2)
        v4 = v4.repeat_interleave(rep, dim=2)
        expected = _oracle_sdpa(
            q4.transpose(1, 2), k4.transpose(1, 2), v4.transpose(1, 2), 0.25
        )
        expected = expected.transpose(1, 2).reshape(bsz, q_len, -1)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    def test_query_chunking_path_crosses_boundaries(self, monkeypatch):
        """Force the chunked branch and verify it still matches the oracle."""
        monkeypatch.setattr(au, "_TXDA_VIT_ATTENTION_CHUNK", 3)
        torch.manual_seed(2)
        bsz, q_len, kv_len, hd = 2, 10, 10, 16
        self_ = self._self(8, 8)
        query = torch.randn(bsz, q_len, 8 * hd)
        key = torch.randn(bsz, kv_len, 8 * hd)
        value = torch.randn(bsz, kv_len, 8 * hd)

        out = au._txda_forward_sdpa(self_, query, key, value, cu_seqlens=[0, q_len])

        q4, k4, v4 = self_.view_qkv_to_4d(query, key, value, bsz, q_len, kv_len)
        expected = _oracle_sdpa(
            q4.transpose(1, 2), k4.transpose(1, 2), v4.transpose(1, 2), 0.25
        )
        expected = expected.transpose(1, 2).reshape(bsz, q_len, -1)
        torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    def test_4d_inputs_round_trip_without_reshape(self):
        torch.manual_seed(3)
        bsz, q_len, kv_len, heads, hd = 1, 5, 5, 4, 8
        self_ = self._self(heads, heads)
        query = torch.randn(bsz, q_len, heads, hd)
        key = torch.randn(bsz, kv_len, heads, hd)
        value = torch.randn(bsz, kv_len, heads, hd)

        out = au._txda_forward_sdpa(self_, query, key, value, cu_seqlens=[0, q_len])
        assert out.shape == (bsz, q_len, heads, hd)

        expected = _oracle_sdpa(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), 0.25
        )
        torch.testing.assert_close(out, expected.transpose(1, 2), rtol=1e-4, atol=1e-4)

    def test_default_scale_when_none(self):
        torch.manual_seed(4)
        bsz, q_len, kv_len, heads, hd = 1, 4, 4, 4, 8
        self_ = self._self(heads, heads)
        self_.scale = None
        query = torch.randn(bsz, q_len, heads, hd)
        key = torch.randn(bsz, kv_len, heads, hd)
        value = torch.randn(bsz, kv_len, heads, hd)

        out = au._txda_forward_sdpa(self_, query, key, value, cu_seqlens=[0, q_len])
        expected = _oracle_sdpa(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), hd**-0.5
        )
        torch.testing.assert_close(out, expected.transpose(1, 2), rtol=1e-4, atol=1e-4)


class TestPatchMmEncoderAttention:
    """The vendor dispatcher installs the right adapter per platform."""

    @pytest.fixture
    def mm_tree(self, monkeypatch):
        """A fake vllm mm_encoder_attention module tree."""
        originals = {k: v for k, v in sys.modules.items() if k.startswith("vllm")}

        def put(name, **attrs):
            module = ModuleType(name)
            for key, value in attrs.items():
                setattr(module, key, value)
            monkeypatch.setitem(sys.modules, name, module)
            return module

        class _MMEncoderAttention:
            def forward_native(self, *a, **k):
                return "native"

            def forward_cuda(self, *a, **k):
                return "cuda"

            def _forward_sdpa(self, *a, **k):
                return "sdpa"

        mm = put(
            "vllm.model_executor.layers.attention.mm_encoder_attention",
            MMEncoderAttention=_MMEncoderAttention,
        )
        put("vllm")
        put("vllm.model_executor")
        put("vllm.model_executor.layers")
        put("vllm.model_executor.layers.attention")
        put(
            "vllm.platforms",
            current_platform=SimpleNamespace(
                vendor_name=None, device_type=None, is_cuda=lambda: False
            ),
        )
        put(
            "vllm.v1.attention.backends.registry",
            AttentionBackendEnum=SimpleNamespace(FLASH_ATTN="flash"),
        )
        yield mm, sys.modules["vllm.platforms"]
        # Restore every vllm entry this fake tree installed.
        for name in [n for n in sys.modules if n.startswith("vllm")]:
            sys.modules.pop(name, None)
        for name, module in originals.items():
            sys.modules[name] = module

    def test_gcu_installs_varlen_adapter(self, mm_tree, monkeypatch):
        mm, platforms = mm_tree
        platforms.current_platform = SimpleNamespace(
            vendor_name="gcu", device_type="gcu", is_cuda=lambda: False
        )
        au.patch_mm_encoder_attention()
        cls = mm.MMEncoderAttention
        assert hasattr(cls, "_fl_gcu_original_forward_native")
        assert cls.forward_native is au._gcu_forward_mm_attention
        assert cls.forward_oot is au._gcu_forward_mm_attention

    def test_gcu_is_idempotent(self, mm_tree, monkeypatch):
        mm, platforms = mm_tree
        platforms.current_platform = SimpleNamespace(
            vendor_name="enflame", device_type="gcu", is_cuda=lambda: False
        )
        au.patch_mm_encoder_attention()
        saved = mm.MMEncoderAttention._fl_gcu_original_forward_native
        au.patch_mm_encoder_attention()
        assert mm.MMEncoderAttention._fl_gcu_original_forward_native is saved

    def test_txda_installs_sdpa_replacement(self, mm_tree):
        mm, platforms = mm_tree
        platforms.current_platform = SimpleNamespace(
            vendor_name="tsingmicro", device_type="txda", is_cuda=lambda: False
        )
        au.patch_mm_encoder_attention()
        cls = mm.MMEncoderAttention
        assert hasattr(cls, "_fl_txda_original_forward_sdpa")
        assert cls._forward_sdpa is au._txda_forward_sdpa

    def test_txda_returns_early_before_later_vendors(self, mm_tree):
        mm, platforms = mm_tree
        platforms.current_platform = SimpleNamespace(
            vendor_name=None, device_type="txda", is_cuda=lambda: False
        )
        au.patch_mm_encoder_attention()
        # The kunlunxin branch below must not have run.
        assert not hasattr(mm.MMEncoderAttention, "forward_native") or (
            mm.MMEncoderAttention.forward_native is not au._gcu_forward_mm_attention
        )

    def test_unknown_platform_installs_nothing(self, mm_tree):
        mm, platforms = mm_tree
        platforms.current_platform = SimpleNamespace(
            vendor_name="nvidia", device_type="cuda", is_cuda=lambda: True
        )
        au.patch_mm_encoder_attention()
        cls = mm.MMEncoderAttention
        assert not hasattr(cls, "_fl_gcu_original_forward_native")
        assert not hasattr(cls, "_fl_txda_original_forward_sdpa")
        # NVIDIA keeps the CUDA dispatch for the OOT slot.
        assert cls.forward_oot is cls.forward_cuda
