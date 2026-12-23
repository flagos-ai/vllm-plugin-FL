# Copyright (c) 2026 BAAI. All rights reserved.

"""Contracts of the TXDA device-only leading-mask ``index_put_`` fill."""

import os

import pytest
import torch

# Defense-in-depth alongside the conftest gating: skip the whole module when a
# CI job pins a non-TXDA platform (``tests/run.py`` exports FL_TEST_PLATFORM
# from --platform), even if the conftest hook is ever bypassed. An unset value
# means a direct pytest run on a TXDA host, so the tests still run.
_platform = os.environ.get("FL_TEST_PLATFORM")
if _platform and _platform != "txda":
    pytest.skip("TXDA-only contract test", allow_module_level=True)

from vllm_fl.dispatch.backends.vendor.txda.patches import index_put_masked_fill


def _leading_mask_matches(inp, indices, values, accumulate=False):
    return index_put_masked_fill._matches_leading_mask(inp, indices, values, accumulate)


def test_matches_gdn_leading_dim_bool_mask():
    """The GDN reset contract: one leading-dim bool mask + scalar value."""
    inp = torch.zeros(3, 4, 5)
    mask = torch.tensor([True, False, True])
    assert _leading_mask_matches(inp, [mask], torch.tensor(0.0))
    # A tuple of indices is what the aten op receives as well.
    assert _leading_mask_matches(inp, (mask,), torch.tensor(0.0))


def test_matches_leading_two_dimensional_mask():
    inp = torch.zeros(2, 3, 4)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    assert _leading_mask_matches(inp, [mask], torch.tensor(0.0))


def test_rejects_full_shape_mask():
    """Full-shape masks keep FlagGems' own masked-fill fast path."""
    inp = torch.zeros(3, 4, 5)
    mask = torch.zeros_like(inp, dtype=torch.bool)
    assert not _leading_mask_matches(inp, [mask], torch.tensor(0.0))


def test_rejects_accumulate_integer_and_broadcast_indices():
    inp = torch.zeros(3, 4, 5)
    mask = torch.tensor([True, False, True])
    assert not _leading_mask_matches(inp, [mask], torch.tensor(0.0), accumulate=True)
    assert not _leading_mask_matches(inp, [torch.tensor([0, 2])], torch.tensor(0.0))
    assert not _leading_mask_matches(inp, [mask, mask], torch.tensor(0.0))
    assert not _leading_mask_matches(inp, [[mask]], torch.tensor(0.0))


def test_rejects_non_scalar_value_and_non_contiguous_inputs():
    inp = torch.zeros(3, 4, 5)
    mask = torch.tensor([True, False, True])
    assert not _leading_mask_matches(inp, [mask], torch.zeros(2))
    assert not _leading_mask_matches(inp, [mask], 0.0)
    assert not _leading_mask_matches(inp.permute(1, 2, 0), [mask], torch.tensor(0.0))
    non_contiguous_mask = torch.tensor([True, False, True, False])[::2][:3]
    assert not non_contiguous_mask.is_contiguous()
    assert not _leading_mask_matches(inp, [non_contiguous_mask], torch.tensor(0.0))


def test_rejects_shape_mismatch():
    inp = torch.zeros(3, 4, 5)
    assert not _leading_mask_matches(
        inp, [torch.tensor([True, False])], torch.tensor(0.0)
    )


def test_zero_dim_mask_is_handled():
    """A 0-d bool mask is a valid leading mask (fills all or none)."""
    inp = torch.zeros(3, 4, 5)
    assert _leading_mask_matches(inp, [torch.tensor(True)], torch.tensor(0.0))
