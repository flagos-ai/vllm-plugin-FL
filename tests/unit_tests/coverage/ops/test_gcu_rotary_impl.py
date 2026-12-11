# Copyright (c) 2026 BAAI. All rights reserved.

"""Numerical contracts for the GCU rotary-embedding implementation.

``vllm_fl/dispatch/backends/vendor/gcu/impl/rotary.py`` applies rotary
position embedding with pure PyTorch broadcasting. Every case below
checks the outputs against first-principles fp64 oracles written over
plain Python lists: the cache is selected per position, widened to the
head width by concatenation (the layout this implementation pins), and
the rotation pairs are the two contiguous halves for the default style
and the even/odd lanes for the interleaved style. The equivalence case
proves the two styles rotate the same pairs once the lanes are gathered
into halves. The ``inplace`` flag is accepted but ignored, so the
out-of-place contract is pinned as well.
"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/impl/rotary.py"

_LOADED = False


def _load_under_test():
    """Load ``rotary`` under test once, at test time."""
    global _LOADED, gcu_rotary
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location("gcu_rotary_impl_under_test", _SOURCE)
    gcu_rotary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gcu_rotary)
    _LOADED = True


@pytest.fixture(autouse=True)
def _under_test():
    _load_under_test()
    yield


def _rope_cache(width, max_position, dtype=torch.float32):
    """Build cos/sin caches from first principles.

    Each row ``t`` holds ``cos(t * theta_j)`` / ``sin(t * theta_j)`` with the
    standard RoPE frequency ladder ``theta_j = 10000 ** (-j / width)``.
    """
    ladder = [10000.0 ** (-(2 * step) / (2 * width)) for step in range(width)]
    positions = range(max_position)
    cos = torch.tensor(
        [[math.cos(t * theta) for theta in ladder] for t in positions], dtype=dtype
    )
    sin = torch.tensor(
        [[math.sin(t * theta) for theta in ladder] for t in positions], dtype=dtype
    )
    return cos, sin


def _head_reference(values, cos_row, sin_row, interleaved):
    """First-principles fp64 rotary for one head, derived by index arithmetic.

    A cache narrower than the head is widened by concatenating it with
    itself (the layout this implementation pins). The partner of a lane is
    the mirror lane in the other half for the default style and the
    adjacent even/odd lane for the interleaved style.
    """
    head_width = len(values)
    if len(cos_row) != head_width:
        cos_factors = list(cos_row) + list(cos_row)
        sin_factors = list(sin_row) + list(sin_row)
    else:
        cos_factors = list(cos_row)
        sin_factors = list(sin_row)
    half = head_width // 2
    embedded = []
    for index in range(head_width):
        if interleaved:
            if index % 2 == 0:
                partner, sign = index + 1, -1.0
            else:
                partner, sign = index - 1, 1.0
        elif index < half:
            partner, sign = index + half, -1.0
        else:
            partner, sign = index - half, 1.0
        embedded.append(
            values[index] * cos_factors[index]
            + sign * values[partner] * sin_factors[index]
        )
    return embedded


def _pair_rotation_reference(values, cos_row, sin_row):
    """First-principles interleaved RoPE: rotate each even/odd pair.

    The cache is pre-duplicated across each pair, so both lanes of a pair
    carry the same angle.
    """
    embedded = []
    for pair in range(len(values) // 2):
        first = values[2 * pair]
        second = values[2 * pair + 1]
        angle_cos = cos_row[2 * pair]
        angle_sin = sin_row[2 * pair]
        embedded.append(first * angle_cos - second * angle_sin)
        embedded.append(second * angle_cos + first * angle_sin)
    return embedded


def _expected_rotary(tensor, cos, sin, positions, interleaved):
    """Apply the fp64 head oracle to every token and head of a tensor."""
    cos_rows = cos.to(torch.float64).tolist()
    sin_rows = sin.to(torch.float64).tolist()
    position_values = positions.tolist()
    values = tensor.to(torch.float64).tolist()
    if tensor.dim() == 3:
        expected = [
            [
                _head_reference(
                    head_row,
                    cos_rows[position_values[token]],
                    sin_rows[position_values[token]],
                    interleaved,
                )
                for head_row in token_heads
            ]
            for token, token_heads in enumerate(values)
        ]
    else:
        expected = [
            [
                [
                    _head_reference(
                        values[b][h][s],
                        cos_rows[position_values[b][s]],
                        sin_rows[position_values[b][s]],
                        interleaved,
                    )
                    for s in range(len(position_values[b]))
                ]
                for h in range(len(values[0]))
            ]
            for b in range(len(values))
        ]
    return torch.tensor(expected, dtype=tensor.dtype)


def _expected_pairs(tensor, cos, sin, positions):
    """Apply the pair-rotation oracle to every token and head."""
    cos_rows = cos.to(torch.float64).tolist()
    sin_rows = sin.to(torch.float64).tolist()
    position_values = positions.tolist()
    values = tensor.to(torch.float64).tolist()
    expected = [
        [
            _pair_rotation_reference(
                head_row,
                cos_rows[position_values[token]],
                sin_rows[position_values[token]],
            )
            for head_row in token_heads
        ]
        for token, token_heads in enumerate(values)
    ]
    return torch.tensor(expected, dtype=tensor.dtype)


def test_rotary_default_style_full_width_matches_first_principles_reference():
    head_dim = 8
    cos, sin = _rope_cache(head_dim, 24)
    generator = torch.Generator().manual_seed(31)
    query = torch.randn(4, 2, head_dim, generator=generator)
    key = torch.randn(4, 2, head_dim, generator=generator)
    # Non-monotonic positions including 0 and the last cached row.
    positions = torch.tensor([23, 0, 7, 4])

    actual_query, actual_key = gcu_rotary.rotary_embedding_gcu(
        None, query, key, cos, sin, positions
    )

    torch.testing.assert_close(
        actual_query,
        _expected_rotary(query, cos, sin, positions, interleaved=False),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        actual_key,
        _expected_rotary(key, cos, sin, positions, interleaved=False),
        rtol=1e-5,
        atol=1e-6,
    )


def test_rotary_interleaved_full_width_rotates_each_pair():
    half, head_dim = 4, 8
    cos, sin = _rope_cache(half, 20)
    # Duplicate each angle across its even/odd pair so the pair rotation is
    # the standard interleaved RoPE.
    duplicated_cos = torch.repeat_interleave(cos, 2, dim=-1)
    duplicated_sin = torch.repeat_interleave(sin, 2, dim=-1)
    generator = torch.Generator().manual_seed(17)
    query = torch.randn(3, 3, head_dim, generator=generator)
    key = torch.randn(3, 3, head_dim, generator=generator)
    positions = torch.tensor([19, 1, 6])

    actual_query, actual_key = gcu_rotary.rotary_embedding_gcu(
        None,
        query,
        key,
        duplicated_cos,
        duplicated_sin,
        positions,
        rotary_interleaved=True,
    )

    torch.testing.assert_close(
        actual_query,
        _expected_pairs(query, duplicated_cos, duplicated_sin, positions),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        actual_key,
        _expected_pairs(key, duplicated_cos, duplicated_sin, positions),
        rtol=1e-5,
        atol=1e-6,
    )


def test_rotary_default_style_half_width_4d_uses_duplicated_halves():
    head_dim, half = 8, 4
    cos, sin = _rope_cache(half, 32)
    generator = torch.Generator().manual_seed(29)
    # (batch, heads, sequence, head_dim) with per-row 2D positions.
    query = torch.randn(2, 3, 5, head_dim, generator=generator)
    key = torch.randn(2, 3, 5, head_dim, generator=generator)
    positions = torch.tensor([[31, 0, 4, 17, 2], [1, 9, 30, 3, 12]])

    actual_query, actual_key = gcu_rotary.rotary_embedding_gcu(
        None, query, key, cos, sin, positions
    )

    torch.testing.assert_close(
        actual_query,
        _expected_rotary(query, cos, sin, positions, interleaved=False),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        actual_key,
        _expected_rotary(key, cos, sin, positions, interleaved=False),
        rtol=1e-5,
        atol=1e-6,
    )


def test_rotary_interleaved_half_width_pins_concatenated_cache_layout():
    head_dim, half = 8, 4
    cos, sin = _rope_cache(half, 16)
    generator = torch.Generator().manual_seed(13)
    query = torch.randn(5, 2, head_dim, generator=generator)
    key = torch.randn(5, 2, head_dim, generator=generator)
    positions = torch.tensor([7, 0, 2, 15, 3])

    actual_query, actual_key = gcu_rotary.rotary_embedding_gcu(
        None, query, key, cos, sin, positions, rotary_interleaved=True
    )

    # This implementation widens a half-width cache by concatenation in
    # both rotary styles, so the interleaved lanes index the concatenated
    # factors positionally.
    torch.testing.assert_close(
        actual_query,
        _expected_rotary(query, cos, sin, positions, interleaved=True),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        actual_key,
        _expected_rotary(key, cos, sin, positions, interleaved=True),
        rtol=1e-5,
        atol=1e-6,
    )

    # The fixture must separate the two widening layouts: feeding the same
    # half-width cache pre-duplicated across each pair (the layout used by
    # the reference backend for interleaved rotation) yields different
    # values, so the concatenated layout above is pinned distinctly.
    repeated_cos = torch.repeat_interleave(cos, 2, dim=-1)
    repeated_sin = torch.repeat_interleave(sin, 2, dim=-1)
    pair_style_query, _ = gcu_rotary.rotary_embedding_gcu(
        None, query, key, repeated_cos, repeated_sin, positions, rotary_interleaved=True
    )
    assert not torch.allclose(actual_query, pair_style_query)


def test_rotary_interleaved_and_default_styles_are_permutation_equivalent():
    head_dim, half = 8, 4
    cos, sin = _rope_cache(half, 16)
    # Full-width cache with each angle duplicated across its pair.
    duplicated_cos = torch.repeat_interleave(cos, 2, dim=-1)
    duplicated_sin = torch.repeat_interleave(sin, 2, dim=-1)
    generator = torch.Generator().manual_seed(7)
    query = torch.randn(4, 2, head_dim, generator=generator)
    key = torch.randn(4, 2, head_dim, generator=generator)
    positions = torch.tensor([9, 0, 3, 12])

    interleaved_query, interleaved_key = gcu_rotary.rotary_embedding_gcu(
        None,
        query,
        key,
        duplicated_cos,
        duplicated_sin,
        positions,
        rotary_interleaved=True,
    )
    # Gather the even/odd lanes into the two contiguous halves so the
    # default-style halves cover exactly the interleaved pairs.
    gathered_query = torch.cat((query[..., ::2], query[..., 1::2]), dim=-1)
    gathered_key = torch.cat((key[..., ::2], key[..., 1::2]), dim=-1)
    gathered_query, gathered_key = gcu_rotary.rotary_embedding_gcu(
        None, gathered_query, gathered_key, cos, sin, positions
    )

    # Unpermute: the interleaved even lanes are the first gathered half and
    # the odd lanes the second half, by the pairwise rotation identity.
    expected_query = torch.stack(
        (gathered_query[..., :half], gathered_query[..., half:]), dim=-1
    ).flatten(-2)
    expected_key = torch.stack(
        (gathered_key[..., :half], gathered_key[..., half:]), dim=-1
    ).flatten(-2)
    torch.testing.assert_close(interleaved_query, expected_query, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(interleaved_key, expected_key, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_rotary_is_out_of_place_and_preserves_inputs(inplace, interleaved):
    head_dim = 8
    cos, sin = _rope_cache(head_dim, 12)
    generator = torch.Generator().manual_seed(3)
    query = torch.randn(4, 2, head_dim, generator=generator)
    key = torch.randn(4, 2, head_dim, generator=generator)
    query_before = query.clone()
    key_before = key.clone()
    positions = torch.tensor([11, 2, 0, 5])

    result_query, result_key = gcu_rotary.rotary_embedding_gcu(
        None,
        query,
        key,
        cos,
        sin,
        positions,
        rotary_interleaved=interleaved,
        inplace=inplace,
    )

    # The implementation always returns fresh tensors and never mutates its
    # inputs, whatever the ``inplace`` flag says.
    assert result_query is not query
    assert result_key is not key
    assert torch.equal(query, query_before)
    assert torch.equal(key, key_before)
    assert result_query.dtype == query.dtype
    assert result_query.shape == query.shape
    assert result_key.dtype == key.dtype
    assert result_key.shape == key.shape
