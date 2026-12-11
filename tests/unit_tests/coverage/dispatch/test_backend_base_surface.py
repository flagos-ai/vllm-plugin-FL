# Copyright (c) 2026 BAAI. All rights reserved.
"""The abstract VLLMFLBackendBase surface exercised through a minimal subclass."""

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

from vllm_fl.dispatch.ops import VLLMFLBackendBase  # noqa: E402


class _MinimalBackend(VLLMFLBackendBase):
    """Concrete subclass so every abstract pass-body becomes reachable."""

    def is_available(self):
        return True

    @property
    def name(self):
        return "minimal"

    def dynamic_per_token_quant_int8(self, x):
        return x.to(torch.int8), torch.ones(x.shape[0])

    def silu_and_mul(self, x):
        d = x.shape[-1] // 2
        return torch.nn.functional.silu(x[..., :d]) * x[..., d:]

    def gelu_and_mul(self, x, approximate="none"):
        d = x.shape[-1] // 2
        return torch.nn.functional.gelu(x[..., :d]) * x[..., d:]

    def rms_norm(self, x, residual=None, weight=None, epsilon=1e-6):
        return x if residual is None else (x, residual)

    def rotary_embedding(
        self, query, key, cos, sin, position_ids, rotary_interleaved=False, inplace=True
    ):
        return query, key

    def attention_backend(self, use_mla=False, use_sparse=False):
        return "minimal.backend.Attention"


class TestBackendBaseSurface:
    def test_vendor_defaults_to_none(self):
        assert _MinimalBackend().vendor is None

    def test_is_available_and_name(self):
        backend = _MinimalBackend()
        assert backend.is_available() is True
        assert backend.name == "minimal"

    def test_abstract_pass_bodies_run_through_subclass(self):
        backend = _MinimalBackend()
        x = torch.randn(4, 8)
        out, scales = backend.dynamic_per_token_quant_int8(x)
        assert out.dtype == torch.int8
        assert scales.shape == (4,)
        assert backend.silu_and_mul(torch.randn(4, 8)).shape == (4, 4)
        assert backend.gelu_and_mul(torch.randn(4, 8)).shape == (4, 4)
        assert backend.rms_norm(x) is x
        assert backend.rms_norm(x, residual=x) == (x, x)
        q, k = backend.rotary_embedding(None, None, None, None, None)
        assert q is None and k is None
        assert backend.attention_backend() == "minimal.backend.Attention"

    def test_base_cannot_be_instantiated_directly(self):
        with pytest.raises(TypeError):
            VLLMFLBackendBase()
