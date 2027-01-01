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


def test_rejects_non_zero_dim_single_element_value():
    inp = torch.zeros(3, 4, 5)
    mask = torch.tensor([True, False, True])
    assert not _leading_mask_matches(inp, [mask], torch.zeros(1))
    assert not _leading_mask_matches(inp, [mask], torch.zeros(1, 1))


def test_rejects_values_on_other_devices():
    inp = torch.zeros(3, 4, 5)
    mask = torch.tensor([True, False, True])
    meta_value = torch.tensor(0.0, device="meta")
    assert not _leading_mask_matches(inp, [mask], meta_value)
    meta_mask = torch.zeros(3, dtype=torch.bool, device="meta")
    assert not _leading_mask_matches(inp, [meta_mask], torch.tensor(0.0))


def test_rejects_unsupported_dtypes_and_layouts():
    inp = torch.zeros(3, 4, 5)
    mask = torch.tensor([True, False, True])
    assert not _leading_mask_matches(inp, [mask], torch.tensor(0, dtype=torch.int32))
    float64_inp = torch.zeros(3, 4, 5, dtype=torch.float64)
    assert not _leading_mask_matches(
        float64_inp, [mask], torch.tensor(0.0, dtype=torch.float64)
    )
    complex_inp = torch.zeros(3, 4, 5, dtype=torch.complex64)
    assert not _leading_mask_matches(
        complex_inp, [mask], torch.tensor(0.0 + 0.0j, dtype=torch.complex64)
    )
    sparse_inp = torch.sparse_coo_tensor(
        torch.empty((3, 0), dtype=torch.long),
        torch.empty(0),
        (3, 4, 5),
    )
    assert not _leading_mask_matches(sparse_inp, [mask], torch.tensor(0.0))


def test_rejects_overlapping_mask_or_value():
    inp = torch.zeros(3, 4, 5)
    # A bool view carved out of the input storage: reading it while the fill
    # writes ``inp`` would race with the kernel's own writes.
    mask = torch.empty(0, dtype=torch.bool).set_(inp.untyped_storage(), 0, (3,), (1,))
    assert mask.shape == (3,) and mask.dtype == torch.bool and mask.is_contiguous()
    assert not _leading_mask_matches(inp, [mask], torch.tensor(0.0))
    good_mask = torch.tensor([True, False, True])
    shared_value = inp[0, 0, 1]  # 0-d view sharing the input storage
    assert shared_value.dim() == 0 and shared_value.dtype == inp.dtype
    assert not _leading_mask_matches(inp, [good_mask], shared_value)


def test_rejects_shape_mismatch():
    inp = torch.zeros(3, 4, 5)
    assert not _leading_mask_matches(
        inp, [torch.tensor([True, False])], torch.tensor(0.0)
    )


def test_zero_dim_mask_is_handled():
    """A 0-d bool mask is a valid leading mask (fills all or none)."""
    inp = torch.zeros(3, 4, 5)
    assert _leading_mask_matches(inp, [torch.tensor(True)], torch.tensor(0.0))


def test_dispatch_mode_intercepts_only_leading_mask(monkeypatch):
    calls = []

    def fake_fill(inp, mask, value):
        calls.append((tuple(inp.shape), tuple(mask.shape), value))
        return inp

    monkeypatch.setattr(index_put_masked_fill, "_prefix_fill_", fake_fill)
    mask = torch.tensor([True, False, True])

    inp = torch.zeros(3, 4, 5)
    with index_put_masked_fill._LeadingMaskFillMode():
        inp[mask, ...] = 0.0
    assert len(calls) == 1
    assert calls[0][0] == (3, 4, 5)
    assert calls[0][1] == (3,)

    # Full-shape masks and integer indices must fall through to the original
    # aten::index_put_ path (FlagGems fast path / composite implementation).
    inp2 = torch.zeros(3, 4, 5)
    full_mask = torch.zeros_like(inp2, dtype=torch.bool)
    full_mask[1, 2, 3] = True
    with index_put_masked_fill._LeadingMaskFillMode():
        inp2[full_mask] = 5.0
    assert len(calls) == 1
    assert inp2[1, 2, 3] == 5.0

    inp3 = torch.zeros(3, 4, 5)
    row_index = torch.tensor([0, 2])
    with index_put_masked_fill._LeadingMaskFillMode():
        inp3[row_index] = 7.0
    assert len(calls) == 1
    assert torch.all(inp3[row_index] == 7.0)

    # Outside the scoped mode even the leading-mask call is untouched.
    inp4 = torch.zeros(3, 4, 5)
    inp4[mask] = 3.0
    assert len(calls) == 1
    assert torch.all(inp4[mask] == 3.0)
    assert torch.all(inp4[~mask] == 0.0)


def test_gdn_patch_scopes_mode_to_prefill(monkeypatch):
    calls = []

    def fake_fill(inp, mask, value):
        calls.append(tuple(inp.shape))
        return inp

    monkeypatch.setattr(index_put_masked_fill, "_prefix_fill_", fake_fill)
    state = {"prefill": False}
    monkeypatch.setattr(
        index_put_masked_fill, "_gdn_prefill_active", lambda attn: state["prefill"]
    )

    class FakeGDN:
        def _forward_core(self, x, mask):
            x[mask, ...] = 0.0
            return x

    assert index_put_masked_fill._patch_gdn_class(FakeGDN) is True
    # Patching twice keeps the single wrapper.
    assert index_put_masked_fill._patch_gdn_class(FakeGDN) is False

    gdn = FakeGDN()
    mask = torch.tensor([True, False, True])
    gdn._forward_core(torch.zeros(3, 4, 5), mask)
    assert calls == []

    state["prefill"] = True
    gdn._forward_core(torch.zeros(3, 4, 5), mask)
    assert calls == [(3, 4, 5)]


def test_install_does_not_touch_dispatcher(monkeypatch):
    """The patch wraps only GDN; the aten::index_put_ routing stays pristine."""
    before = torch._C._dispatch_dump_table("aten::index_put_")

    class FakeGDN:
        def _forward_core(self, x):
            return x

    assert index_put_masked_fill._patch_gdn_class(FakeGDN) is True
    assert torch._C._dispatch_dump_table("aten::index_put_") == before


def test_install_skips_non_txda_platform(monkeypatch):
    import types

    import vllm.platforms as vllm_platforms

    monkeypatch.setattr(
        vllm_platforms,
        "current_platform",
        types.SimpleNamespace(device_type="cuda"),
    )
    monkeypatch.setattr(index_put_masked_fill, "_installed", False)
    patched = []
    monkeypatch.setattr(
        index_put_masked_fill, "_patch_gdn_class", lambda cls: patched.append(cls)
    )
    index_put_masked_fill.install_index_put_masked_fill()
    assert patched == []
    assert index_put_masked_fill._installed is False
