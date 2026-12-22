# Copyright (c) 2025 BAAI. All rights reserved.

"""
Tests for layernorm ops.
"""

from unittest.mock import patch

import pytest
import torch


class TestRMSNormFL:
    """Test RMSNormFL class behavior."""

    @pytest.fixture(autouse=True)
    def current_vllm_config(self):
        from vllm.config import VllmConfig, set_current_vllm_config

        config = VllmConfig()
        config.compilation_config.custom_ops = ["all"]
        with set_current_vllm_config(config):
            yield

    @pytest.fixture
    def mock_cached_op(self):
        with patch("vllm_fl.ops.layernorm._rms_norm") as mock:
            yield mock

    def test_init_creates_weight_parameter(self):
        """Test that initialization creates weight parameter with correct shape."""
        from vllm_fl.ops.layernorm import RMSNormFL

        hidden_size = 1024
        eps = 1e-5
        layer = RMSNormFL(hidden_size=hidden_size, eps=eps)

        assert layer.variance_epsilon == eps
        assert layer.weight.shape == (hidden_size,)

    def test_forward_oot_dispatches_without_residual(self, mock_cached_op):
        """Test forward_oot calls dispatch system correctly without residual."""
        from vllm_fl.ops.layernorm import RMSNormFL

        hidden_size = 1024
        mock_cached_op.return_value = torch.randn(2, hidden_size)

        layer = RMSNormFL(hidden_size=hidden_size)
        x = torch.randn(2, hidden_size)

        layer.forward_oot(x)

        mock_cached_op.assert_called_once()
        call_args = mock_cached_op.call_args
        assert call_args[0][0] is layer  # self
        assert torch.equal(call_args[0][1], x)
        assert call_args[0][2] is None  # residual should be None

    def test_forward_oot_dispatches_with_residual(self, mock_cached_op):
        """Test forward_oot passes residual to dispatch system."""
        from vllm_fl.ops.layernorm import RMSNormFL

        hidden_size = 1024
        mock_cached_op.return_value = (
            torch.randn(2, hidden_size),
            torch.randn(2, hidden_size),
        )

        layer = RMSNormFL(hidden_size=hidden_size)
        x = torch.randn(2, hidden_size)
        residual = torch.randn(2, hidden_size)

        layer.forward_oot(x, residual=residual)

        mock_cached_op.assert_called_once()
        call_args = mock_cached_op.call_args
        assert call_args[0][0] is layer  # self
        assert torch.equal(call_args[0][1], x)
        assert torch.equal(call_args[0][2], residual)

    def test_cuda_layer_call_dispatches_to_cached_op(self, mock_cached_op):
        """The normal ``layer(...)`` path must use FL dispatch on CUDA."""
        from vllm.platforms import current_platform

        from vllm_fl.ops.layernorm import RMSNormFL

        if not current_platform.is_cuda():
            pytest.skip("CUDA dispatch test requires the NVIDIA test environment")

        hidden_size = 1024
        expected = torch.randn(2, hidden_size)
        mock_cached_op.return_value = expected

        layer = RMSNormFL(hidden_size=hidden_size)
        x = torch.randn(2, hidden_size)

        assert layer._forward_method.__func__ is RMSNormFL.forward_cuda
        result = layer(x)

        mock_cached_op.assert_called_once_with(layer, x, None)
        assert result is expected

    def test_forward_oot_keeps_per_head_norm_native_on_musa(
        self, monkeypatch, mock_cached_op
    ):
        """Small MUSA per-head norms stay native so Inductor keeps them fused."""
        from vllm.platforms import current_platform

        from vllm_fl.ops.layernorm import RMSNormFL

        monkeypatch.setattr(current_platform, "device_type", "musa")
        layer = RMSNormFL(hidden_size=128)
        x = torch.randn(2, 128)
        expected = torch.randn(2, 128)

        with patch.object(layer, "forward_native", return_value=expected) as native:
            result = layer.forward_oot(x)

        native.assert_called_once_with(x, None)
        mock_cached_op.assert_not_called()
        assert result is expected

    def test_forward_oot_keeps_dispatch_for_small_norm_on_non_musa(
        self, monkeypatch, mock_cached_op
    ):
        """The MUSA fusion gate must not change other platforms."""
        from vllm.platforms import current_platform

        from vllm_fl.ops.layernorm import RMSNormFL

        monkeypatch.setattr(current_platform, "device_type", "cuda")
        layer = RMSNormFL(hidden_size=128)
        x = torch.randn(2, 128)
        expected = torch.randn(2, 128)
        mock_cached_op.return_value = expected

        result = layer.forward_oot(x)

        mock_cached_op.assert_called_once_with(layer, x, None)
        assert result is expected

    def test_forward_oot_dispatches_unvalidated_small_norm_on_musa(
        self, monkeypatch, mock_cached_op
    ):
        """The native bypass is limited to the validated D=128 per-head norm."""
        from vllm.platforms import current_platform

        from vllm_fl.ops.layernorm import RMSNormFL

        monkeypatch.setattr(current_platform, "device_type", "musa")
        layer = RMSNormFL(hidden_size=512)
        x = torch.randn(2, 512)
        expected = torch.randn(2, 512)
        mock_cached_op.return_value = expected

        result = layer.forward_oot(x)

        mock_cached_op.assert_called_once_with(layer, x, None)
        assert result is expected
