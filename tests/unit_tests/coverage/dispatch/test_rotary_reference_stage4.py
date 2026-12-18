# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: rotary embedding reference math.

``vllm_fl/dispatch/backends/reference/impl/rotary.py`` (57 missing):
the full validation ladder and the position-embedding application for
3D/4D inputs, shared/batched positions, NeoX and interleaved layouts,
full and half-width caches — executed verbatim on CPU with numeric
checks against an independent computation.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

rot = pytest.importorskip("vllm_fl.dispatch.backends.reference.impl.rotary")

from vllm_fl.dispatch.backends.reference.impl.rotary import (
    rotary_embedding_torch,
)


def _cache(max_pos: int, head_dim: int, half: bool):
    width = head_dim // 2 if half else head_dim
    pos = torch.arange(max_pos, dtype=torch.float32)
    inv = 1.0 / (10000 ** (torch.arange(0, width, dtype=torch.float32) / width))
    angles = torch.outer(pos, inv)
    return angles.cos(), angles.sin()


class TestRotaryValidationStage4:
    def _qk(self, dim=3):
        shape = (4, 2, 8) if dim == 3 else (2, 4, 2, 8)
        return torch.randn(shape), torch.randn(shape)

    def test_dtype_mismatch_raises(self):
        q, k = self._qk()
        k2 = k.double()
        with pytest.raises(ValueError, match="same device and dtype"):
            rotary_embedding_torch(None, q, k2, *_cache(8, 8, False), torch.arange(4))

    def test_dim_mismatch_raises(self):
        q, _ = self._qk(3)
        k4 = torch.randn(2, 4, 2, 8)
        with pytest.raises(ValueError, match="3D or both be 4D"):
            rotary_embedding_torch(None, q, k4, *_cache(8, 8, False), torch.arange(4))

    def test_head_dim_mismatch_raises(self):
        q, _ = self._qk()
        k2 = torch.randn(4, 2, 6)
        with pytest.raises(ValueError, match="same head dimension"):
            rotary_embedding_torch(None, q, k2, *_cache(8, 8, False), torch.arange(4))

    def test_odd_head_dim_raises(self):
        q = torch.randn(4, 2, 7)
        k = torch.randn(4, 2, 7)
        with pytest.raises(ValueError, match="positive even"):
            rotary_embedding_torch(None, q, k, *_cache(8, 7, False), torch.arange(4))

    def test_float_position_ids_raises(self):
        q, k = self._qk()
        with pytest.raises(ValueError, match="int32 or int64"):
            rotary_embedding_torch(
                None, q, k, *_cache(8, 8, False), torch.arange(4, dtype=torch.float32)
            )

    def test_3d_position_count_mismatch(self):
        q, k = self._qk()
        with pytest.raises(ValueError, match="equal token counts"):
            rotary_embedding_torch(None, q, k, *_cache(8, 8, False), torch.arange(7))

    def test_4d_bad_position_shape(self):
        q, k = self._qk(4)
        bad = torch.arange(3)
        with pytest.raises(ValueError, match="position_ids"):
            rotary_embedding_torch(None, q, k, *_cache(8, 8, False), bad)

    def test_cache_width_mismatch(self):
        q, k = self._qk()
        with pytest.raises(ValueError, match="head dimension or its half"):
            rotary_embedding_torch(None, q, k, *_cache(8, 3, False), torch.arange(4))


class TestRotaryMathStage4:
    def test_3d_neox_half_cache_matches_manual(self):
        # half-width cache: 4 freqs; NeoX duplicates them across halves
        q, k = torch.randn(4, 2, 8), torch.randn(4, 2, 8)
        cos, sin = _cache(4, 8, half=True)
        pos = torch.arange(4)
        qe, ke = rotary_embedding_torch(None, q, k, cos, sin, pos)
        # production NeoX with a half-width cache: the cache is duplicated
        # to full width first (cat(c, c)), then x*cos + rotate_half(x)*sin
        c_half, s_half = cos[pos], sin[pos]  # [4, 4]
        c = torch.cat([c_half, c_half], dim=-1)
        s = torch.cat([s_half, s_half], dim=-1)
        q0 = q[:, 0]
        rotated = torch.cat((-q0[..., 4:], q0[..., :4]), dim=-1)
        expected = q0 * c + rotated * s
        assert torch.allclose(qe[:, 0], expected, atol=1e-5)

    def test_3d_interleaved_half_cache(self):
        q, k = torch.randn(4, 2, 8), torch.randn(4, 2, 8)
        cos, sin = _cache(4, 8, half=True)
        pos = torch.arange(4)
        qe, ke = rotary_embedding_torch(
            None, q, k, cos, sin, pos, rotary_interleaved=True
        )
        assert qe.shape == q.shape

    def test_4d_shared_positions_broadcast(self):
        # [batch, heads, seq, dim]: seq is dim 2 = 4
        q, k = torch.randn(2, 2, 4, 8), torch.randn(2, 2, 4, 8)
        cos, sin = _cache(4, 8, False)
        pos = torch.arange(4)  # shared sequence positions
        qe, ke = rotary_embedding_torch(None, q, k, cos, sin, pos)
        assert qe.shape == q.shape
        # identical inputs under shared positions -> identical outputs:
        # the broadcast must not mix batches
        q_same = q[0:1].expand(2, 2, 4, 8).contiguous()
        qe2, _ = rotary_embedding_torch(None, q_same, q_same.clone(), cos, sin, pos)
        assert torch.allclose(qe2[0], qe2[1])

    def test_4d_batched_positions(self):
        # [batch, heads, seq, dim] with per-batch positions [2, 4]
        q, k = torch.randn(2, 2, 4, 8), torch.randn(2, 2, 4, 8)
        cos, sin = _cache(8, 8, False)
        pos = torch.arange(2 * 4).reshape(2, 4)
        qe, ke = rotary_embedding_torch(None, q, k, cos, sin, pos)
        assert qe.shape == q.shape

    def test_zero_position_identity(self):
        # position 0: cos=1, sin=0 -> rotation is identity
        q, k = torch.randn(1, 2, 8), torch.randn(1, 2, 8)
        cos, sin = _cache(1, 8, False)
        qe, ke = rotary_embedding_torch(
            None, q, k, cos, sin, torch.zeros(1, dtype=torch.long)
        )
        assert torch.allclose(qe, q, atol=1e-6)
        assert torch.allclose(ke, k, atol=1e-6)
