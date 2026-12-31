# Copyright (c) 2025 BAAI. All rights reserved.

"""
Functional tests for ops correctness.
Tests numerical correctness of operator implementations
by comparing against reference PyTorch implementations.
"""

import pytest
import torch
import torch.nn.functional as F

from tests.utils.device_utils import get_backend

# Skip all tests in this module if GPU not available
pytestmark = pytest.mark.gpu


def allclose(
    a: torch.Tensor, b: torch.Tensor, rtol: float = 1e-3, atol: float = 1e-3
) -> bool:
    """Check if two tensors are close within tolerance."""
    return torch.allclose(a, b, rtol=rtol, atol=atol)


def get_call_op():
    """Import and return `call_op`, or skip tests if unavailable."""
    try:
        from vllm_fl.dispatch import call_op as _call_op

        return _call_op
    except ImportError:
        pytest.skip("vllm_fl.dispatch not available")
        return None  # unreachable, but satisfies consistent-return checks


@pytest.mark.skipif(get_backend() != "musa", reason="Requires the MUSA runtime")
def test_torchada_log_uses_compiled_musa_kernel(monkeypatch, capfd):
    from torchada._cpp_ops import load_cpp_ops

    assert load_cpp_ops() is not None
    monkeypatch.setenv("TORCHADA_DEBUG_CPP_OPS", "1")
    values = torch.tensor([1.0, 2.0, 4.0])
    actual = values.to("musa").log().cpu()
    torch.testing.assert_close(actual, values.log())
    assert "[torchada] log called" in capfd.readouterr().out


class TestSiluAndMulCorrectness:
    """Test SiluAndMul operator correctness."""

    @pytest.fixture
    def test_shapes(self):
        """Common test shapes for SiluAndMul."""
        return [
            (1, 64),
            (4, 128),
            (16, 256),
            (32, 512),
            (64, 1024),
        ]

    @staticmethod
    def reference_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
        """Reference implementation of SiluAndMul."""
        half = x.shape[-1] // 2
        return F.silu(x[..., :half]) * x[..., half:]

    def test_silu_and_mul_forward(self, test_shapes, device):
        """Test SiluAndMul forward pass correctness."""
        call_op = get_call_op()

        for batch_size, hidden_size in test_shapes:
            # Input must have even hidden size for SiluAndMul
            x = torch.randn(
                batch_size, hidden_size * 2, device=device, dtype=torch.float32
            )

            # Get reference result
            ref_result = self.reference_silu_and_mul(x)

            # Get FL result
            try:
                fl_result = call_op("silu_and_mul", None, x)

                # Check correctness
                assert fl_result.shape == ref_result.shape, (
                    f"Shape mismatch: {fl_result.shape} vs {ref_result.shape}"
                )
                assert allclose(fl_result, ref_result), (
                    f"Value mismatch for shape ({batch_size}, {hidden_size * 2})"
                )
            except RuntimeError as e:
                if "No available implementation" in str(e):
                    pytest.skip(f"silu_and_mul not registered: {e}")
                raise

    def test_silu_and_mul_dtypes(self, device):
        """Test SiluAndMul with different dtypes."""
        call_op = get_call_op()

        dtypes = [torch.float32, torch.float16, torch.bfloat16]
        x_fp32 = torch.randn(4, 128, device=device, dtype=torch.float32)

        for dtype in dtypes:
            x = x_fp32.to(dtype)
            ref_result = self.reference_silu_and_mul(x)

            try:
                fl_result = call_op("silu_and_mul", None, x)
                # Use looser tolerance for half precision
                tol = 1e-2 if dtype in [torch.float16, torch.bfloat16] else 1e-3
                assert allclose(fl_result, ref_result, rtol=tol, atol=tol), (
                    f"Value mismatch for dtype {dtype}"
                )
            except RuntimeError as e:
                if "No available implementation" in str(e):
                    pytest.skip(f"silu_and_mul not registered for {dtype}: {e}")
                raise


class TestRMSNormCorrectness:
    """Test RMSNorm operator correctness."""

    @pytest.fixture
    def test_shapes(self):
        """Common test shapes for RMSNorm."""
        return [
            (1, 64, 128),  # (batch, seq, hidden)
            (4, 32, 256),
            (8, 16, 512),
        ]

    @staticmethod
    def reference_rms_norm(
        x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
    ) -> torch.Tensor:
        """Reference implementation of RMSNorm."""
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + eps)
        return x_normed * weight

    def test_rms_norm_forward(self, test_shapes, device):
        """Test RMSNorm forward pass correctness."""
        call_op = get_call_op()

        eps = 1e-6
        for batch_size, seq_len, hidden_size in test_shapes:
            x = torch.randn(
                batch_size, seq_len, hidden_size, device=device, dtype=torch.float32
            )
            weight = torch.ones(hidden_size, device=device, dtype=torch.float32)

            # Create a mock obj with weight and variance_epsilon (like RMSNormFL)
            mock_obj = type(
                "MockRMSNorm",
                (),
                {
                    "weight": weight,
                    "variance_epsilon": eps,
                },
            )()

            # Get reference result
            ref_result = self.reference_rms_norm(x, weight, eps)

            # Get FL result
            try:
                fl_result = call_op("rms_norm", mock_obj, x)

                # Handle tuple return (output, residual)
                if isinstance(fl_result, tuple):
                    fl_result = fl_result[0]

                assert fl_result.shape == ref_result.shape, (
                    f"Shape mismatch: {fl_result.shape} vs {ref_result.shape}"
                )
                assert allclose(fl_result, ref_result), (
                    f"Value mismatch for shape ({batch_size}, {seq_len}, {hidden_size})"
                )
            except RuntimeError as e:
                if "No available implementation" in str(e):
                    pytest.skip(f"rms_norm not registered: {e}")
                raise

    def test_rms_norm_with_residual(self, device):
        """Test RMSNorm with residual connection."""
        call_op = get_call_op()

        batch_size, seq_len, hidden_size = 4, 32, 256
        eps = 1e-6

        x = torch.randn(
            batch_size, seq_len, hidden_size, device=device, dtype=torch.float32
        )
        residual = torch.randn(
            batch_size, seq_len, hidden_size, device=device, dtype=torch.float32
        )
        weight = torch.ones(hidden_size, device=device, dtype=torch.float32)

        # Create a mock obj with weight and variance_epsilon (like RMSNormFL)
        mock_obj = type(
            "MockRMSNorm",
            (),
            {
                "weight": weight,
                "variance_epsilon": eps,
            },
        )()

        try:
            result = call_op("rms_norm", mock_obj, x, residual)

            # Should return tuple (normalized, updated_residual) when residual is provided
            if isinstance(result, tuple):
                normalized, updated_residual = result
                assert normalized.shape == x.shape
                assert updated_residual.shape == x.shape
        except RuntimeError as e:
            if "No available implementation" in str(e):
                pytest.skip(f"rms_norm not registered: {e}")
            raise


class TestRotaryEmbeddingCorrectness:
    """Test RotaryEmbedding operator correctness."""

    @staticmethod
    def reference_rotary_embedding(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        rotary_interleaved: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference implementation of rotary embedding."""

        def rotate_half(x: torch.Tensor) -> torch.Tensor:
            """Rotate half the hidden dims."""
            x1 = x[..., : x.shape[-1] // 2]
            x2 = x[..., x.shape[-1] // 2 :]
            return torch.cat((-x2, x1), dim=-1)

        # Gather cos/sin by positions
        cos_pos = cos[positions]
        sin_pos = sin[positions]

        # Add head dimension
        while cos_pos.dim() < q.dim():
            cos_pos = cos_pos.unsqueeze(1)
            sin_pos = sin_pos.unsqueeze(1)

        # Apply rotary embedding
        q_embed = (q * cos_pos) + (rotate_half(q) * sin_pos)
        k_embed = (k * cos_pos) + (rotate_half(k) * sin_pos)

        return q_embed, k_embed

    def test_rotary_embedding_basic(self, device):
        """Test basic rotary embedding functionality."""
        call_op = get_call_op()

        num_tokens = 16
        num_heads = 8
        head_size = 64
        rotary_dim = head_size
        max_position = 2048

        # Create test inputs
        q = torch.randn(
            num_tokens, num_heads, head_size, device=device, dtype=torch.float32
        )
        k = torch.randn(
            num_tokens, num_heads, head_size, device=device, dtype=torch.float32
        )
        positions = torch.arange(num_tokens, device=device)

        # Create cos/sin cache
        inv_freq = 1.0 / (
            10000.0
            ** (torch.arange(0, rotary_dim, 2, device=device).float() / rotary_dim)
        )
        t = torch.arange(max_position, device=device).float()
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()

        try:
            q_out, k_out = call_op(
                "rotary_embedding",
                None,  # obj
                q[..., :rotary_dim],
                k[..., :rotary_dim],
                cos,
                sin,
                positions,
                False,  # rotary_interleaved
                False,  # inplace
            )

            assert q_out.shape == q[..., :rotary_dim].shape
            assert k_out.shape == k[..., :rotary_dim].shape
        except RuntimeError as e:
            if "No available implementation" in str(e):
                pytest.skip(f"rotary_embedding not registered: {e}")
            raise


class TestOpsEdgeCases:
    """Test edge cases for operators."""

    def test_empty_tensor_handling(self, device):
        """Test handling of empty tensors."""
        call_op = get_call_op()

        # Create empty tensor
        x = torch.empty(0, 64, device=device, dtype=torch.float32)

        # Some ops may handle empty tensors, others may raise
        # This test documents the behavior
        try:
            result = call_op("silu_and_mul", None, x)
            assert result.shape[0] == 0
        except (RuntimeError, ValueError):
            # Empty tensor handling is implementation-dependent
            pass

    def test_large_batch_handling(self, device):
        """Test handling of large batch sizes."""
        call_op = get_call_op()

        # Large batch
        x = torch.randn(1024, 256, device=device, dtype=torch.float32)

        try:
            result = call_op("silu_and_mul", None, x)
            assert result.shape == (1024, 128)
        except RuntimeError as e:
            if "No available implementation" in str(e):
                pytest.skip(f"silu_and_mul not registered: {e}")
            raise
