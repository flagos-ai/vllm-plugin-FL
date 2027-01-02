# Copyright (c) 2026 BAAI. All rights reserved.

"""MUSA rotary-embedding contracts for the S5000 unit-coverage baseline.

Vendor-increment coverage for ``vllm_fl/dispatch/backends/vendor/musa``,
following the tracked #799/#809 ownership split (shared behavior belongs
to the platform-neutral coverage files; vendor deltas live in per-vendor
files). ``MusaBackend.rotary_embedding`` (``vendor/musa/musa.py``) and its
reference implementation ``rotary_embedding_musa``
(``vendor/musa/impl/rotary.py``) had no direct tests: the impl module sat
at zero coverage (never imported) and the wrapper's lazy-import
forwarding branch never ran. The cases below drive the wrapper plus every
branch of the implementation with asymmetric GQA shapes (query and key
head counts differ), partial and full rotary widths, 3D
``[seq, heads, dim]`` and 4D ``[batch, heads, seq, dim]`` layouts,
per-batch non-monotonic position ids, and the interleaved layout. Each
result is checked against an independently derived complex-rotation
oracle: the pair ``(x[j], x[j + half])`` — or ``(x[2j], x[2j + 1])`` when
interleaved — must equal the real and imaginary parts of
``(pair_real + i * pair_imag) * (cos + i * sin)``.

The vendor surface is pure PyTorch, and the import chain has no
``torch_musa`` dependency (``vendor.musa`` only pulls ``torch`` and the
backend base class; ``impl/rotary.py`` only ``torch``), so this module is
collected and runs unchanged on every platform's unit job — the same
convention as ``tests/unit_tests/test_musa_mla_prefill.py``. No skip
gates are needed.
"""

import torch

from vllm_fl.dispatch.backends.vendor.musa import MusaBackend


def _angle_grid(max_positions: int, num_pairs: int) -> torch.Tensor:
    """Hand-auditable rotation angles: angle(pos, pair) = (pos + pair / 2) / 4."""
    pos = torch.arange(max_positions, dtype=torch.float32).unsqueeze(-1)
    pair = torch.arange(num_pairs, dtype=torch.float32)
    return (pos + pair / 2) / 4


def _rotate_complex_pairs(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    adjacent: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate each rotary pair of ``x`` as a complex number.

    ``cos``/``sin`` are already aligned for broadcasting against ``x`` and
    hold one angle per pair. With ``adjacent=False`` the pair is
    ``(x[..., j], x[..., j + half])`` (neox halves); with ``adjacent=True``
    it is the adjacent ``(x[..., 2j], x[..., 2j + 1])`` (interleaved).
    Treating the pair as ``a + bi`` and the angle as ``c + di``, the product
    ``(ac - bd) + (ad + bc)i`` is the plain 2-D rotation the rotary
    embedding must apply — derived independently of the implementation's
    ``rotate_half``/``rotate_interleaved`` reshuffles.
    """
    if adjacent:
        first, second = x[..., ::2], x[..., 1::2]
    else:
        half = x.shape[-1] // 2
        first, second = x[..., :half], x[..., half:]
    pairs = torch.complex(first, second)
    angles = torch.complex(cos, sin)
    rotated = pairs * angles
    return rotated.real, rotated.imag


def test_partial_rotary_matches_complex_rotation_reference():
    torch.manual_seed(11)
    seq_len, head_dim = 4, 8
    half = head_dim // 2
    # Partial rotary: the cache covers only half the head dim, so the
    # implementation must repeat it internally before applying the rotation.
    angles = _angle_grid(8, half)
    cos, sin = torch.cos(angles), torch.sin(angles)
    # Non-monotonic gather; nothing in the contract requires sorted ids.
    position_ids = torch.tensor([3, 0, 6, 2])
    # GQA asymmetry: three query heads share one key head.
    query = torch.randn(seq_len, 3, head_dim) * 0.5
    key = torch.randn(seq_len, 1, head_dim) * 0.5
    query_before, key_before = query.clone(), key.clone()

    q_out, k_out = MusaBackend().rotary_embedding(
        None, query, key, cos, sin, position_ids
    )

    cos_pairs = cos[position_ids].unsqueeze(1)
    sin_pairs = sin[position_ids].unsqueeze(1)
    for source, out in ((query, q_out), (key, k_out)):
        real, imag = _rotate_complex_pairs(source, cos_pairs, sin_pairs)
        expected = torch.cat([real, imag], dim=-1)
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    # ``inplace`` is documented as ignored by the reference implementation;
    # fresh outputs must never corrupt the caller's tensors.
    assert torch.equal(query, query_before)
    assert torch.equal(key, key_before)


def test_full_width_rotary_batched_positions_match_complex_rotation():
    torch.manual_seed(12)
    batch, seq_len, head_dim = 2, 3, 6
    half = head_dim // 2
    # Full-width neox convention: each half of the cache mirrors the other
    # (vLLM builds neox caches as cat([A, A])), so pair j and j + half rotate
    # by the same angle and the implementation must not repeat the cache.
    angles = _angle_grid(8, half)
    base_cos, base_sin = torch.cos(angles), torch.sin(angles)
    cos = torch.cat([base_cos, base_cos], dim=-1)
    sin = torch.cat([base_sin, base_sin], dim=-1)
    # Distinct, non-monotonic positions per batch row.
    position_ids = torch.tensor([[0, 4, 2], [7, 1, 5]])
    query = torch.randn(batch, 2, seq_len, head_dim) * 0.5
    key = torch.randn(batch, 1, seq_len, head_dim) * 0.5

    q_out, k_out = MusaBackend().rotary_embedding(
        None, query, key, cos, sin, position_ids
    )

    cos_pairs = base_cos[position_ids].unsqueeze(1)
    sin_pairs = base_sin[position_ids].unsqueeze(1)
    for source, out in ((query, q_out), (key, k_out)):
        real, imag = _rotate_complex_pairs(source, cos_pairs, sin_pairs)
        expected = torch.cat([real, imag], dim=-1)
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_interleaved_rotary_matches_adjacent_pair_rotation():
    torch.manual_seed(13)
    seq_len, head_dim = 5, 8
    half = head_dim // 2
    # Interleaved convention: adjacent dims (2j, 2j + 1) form one rotating
    # pair, so the full-width cache repeats each angle twice along the width.
    angles = _angle_grid(8, half)
    base_cos, base_sin = torch.cos(angles), torch.sin(angles)
    cos = base_cos.repeat_interleave(2, dim=-1)
    sin = base_sin.repeat_interleave(2, dim=-1)
    position_ids = torch.tensor([1, 4, 4, 0, 7])
    query = torch.randn(seq_len, 2, head_dim) * 0.5
    key = torch.randn(seq_len, 1, head_dim) * 0.5

    q_out, k_out = MusaBackend().rotary_embedding(
        None, query, key, cos, sin, position_ids, rotary_interleaved=True
    )

    cos_pairs = base_cos[position_ids].unsqueeze(1)
    sin_pairs = base_sin[position_ids].unsqueeze(1)
    for source, out in ((query, q_out), (key, k_out)):
        real, imag = _rotate_complex_pairs(source, cos_pairs, sin_pairs, adjacent=True)
        # Adjacent pairs: the real part lands on even dims, imag on odd dims.
        expected = torch.stack((real, imag), dim=-1).flatten(-2)
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
