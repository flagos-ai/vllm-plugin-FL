# Copyright (c) 2026 BAAI. All rights reserved.

"""Enflame S60 contracts for the GCU bilinear position-embedding launcher.

``triton_pos_embed_interpolate_gcu``
(vllm_fl/dispatch/backends/vendor/gcu/impl/bilinear_pos_embed.py:97) replaces
the upstream Qwen3-VL launcher because GCU caps ``grid.x`` at 65535 while the
upstream launches one CTA per output token.  These contracts pin the
launcher, the two-axis grid split, the patch wiring and, with real GCU
tensors, the fused bilinear interpolation plus spatial-merge reorder against
an independent fp64 CPU reference.

Vendor scope: enflame-only increment under ``tests/unit_tests/coverage/``.
"""

import math
import os

import pytest
import torch

# Vendor-scope gate, following tests/unit_tests/dispatch/test_gcu_fla.py: every
# vendor CI job runs the whole ``tests/unit_tests`` tree on hardware without a
# GCU runtime, so non-enflame platforms must skip this module before its vendor
# import.
_test_platform = os.environ.get("FL_TEST_PLATFORM")
if _test_platform and _test_platform != "enflame":
    pytest.skip("GCU-specific unit tests only run on Enflame", allow_module_level=True)

from vllm_fl.dispatch.backends.vendor.gcu.impl import bilinear_pos_embed
from vllm_fl.dispatch.backends.vendor.gcu.impl.bilinear_pos_embed import (
    _bilinear_pos_embed_kernel_gcu,
    triton_pos_embed_interpolate_gcu,
)


def _cpu_reference(embed, t, h, w, num_grid, m_size):
    """Independent fp64 reference for the fused interpolation and reorder."""
    hidden_dim = embed.shape[1]
    total_out = t * h * w
    h_scale = float(num_grid - 1) / float(h - 1) if h > 1 else 0.0
    w_scale = float(num_grid - 1) / float(w - 1) if w > 1 else 0.0
    weight = embed.to(torch.float64)
    output = torch.empty(total_out, hidden_dim, dtype=torch.float64)
    for pid in range(total_out):
        spatial_idx = pid % (h * w)
        num_blocks_w = w // m_size
        block_idx = spatial_idx // (m_size * m_size)
        local_idx = spatial_idx % (m_size * m_size)
        row = (block_idx // num_blocks_w) * m_size + local_idx // m_size
        col = (block_idx % num_blocks_w) * m_size + local_idx % m_size
        h_frac = row * h_scale
        w_frac = col * w_scale
        hf = math.floor(h_frac)
        wf = math.floor(w_frac)
        hc = min(hf + 1, num_grid - 1)
        wc = min(wf + 1, num_grid - 1)
        dh = h_frac - hf
        dw = w_frac - wf
        w11 = dh * dw
        w10 = dh - w11
        w01 = dw - w11
        w00 = 1.0 - dh - w01

        def cell(anchor_row, anchor_col):
            return weight[anchor_row * num_grid + anchor_col]

        output[pid] = (
            w00 * cell(hf, wf)
            + w01 * cell(hf, wc)
            + w10 * cell(hc, wf)
            + w11 * cell(hc, wc)
        )
    return output


def _embed(num_grid, hidden_dim, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(num_grid * num_grid, hidden_dim, generator=generator)


@pytest.mark.gpu
def test_bilinear_pos_embed_matches_cpu_reference():
    embed = _embed(4, 8, 91)
    expected = _cpu_reference(embed, 2, 4, 4, 4, 2)

    out = triton_pos_embed_interpolate_gcu(
        embed.to("gcu"),
        t=2,
        h=4,
        w=4,
        num_grid_per_side=4,
        m_size=2,
        dtype=torch.float32,
    )

    assert out.shape == (2 * 4 * 4, 8)
    torch.testing.assert_close(
        out.cpu(), expected.to(torch.float32), rtol=1e-4, atol=1e-4
    )


@pytest.mark.gpu
def test_bilinear_pos_embed_single_row_uses_zero_height_scale():
    # h == 1 pins the ``else 0.0`` branch: every output row interpolates from
    # grid row zero while the width still scales.
    embed = _embed(4, 4, 92)
    expected = _cpu_reference(embed, 1, 1, 2, 4, 1)

    out = triton_pos_embed_interpolate_gcu(
        embed.to("gcu"),
        t=1,
        h=1,
        w=2,
        num_grid_per_side=4,
        m_size=1,
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        out.cpu(), expected.to(torch.float32), rtol=1e-4, atol=1e-4
    )


@pytest.mark.gpu
def test_bilinear_pos_embed_splits_grid_across_two_axes(monkeypatch):
    # Shrink the hardware cap so the same workload needs several grid rows;
    # the kernel flattens ``pid`` from both axes, so results must not change.
    monkeypatch.setattr(bilinear_pos_embed, "GCU_MAX_GRID_X", 4)
    embed = _embed(4, 8, 93)
    expected = _cpu_reference(embed, 2, 4, 4, 4, 2)

    out = triton_pos_embed_interpolate_gcu(
        embed.to("gcu"),
        t=2,
        h=4,
        w=4,
        num_grid_per_side=4,
        m_size=2,
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        out.cpu(), expected.to(torch.float32), rtol=1e-4, atol=1e-4
    )


def test_bilinear_pos_embed_rejects_non_divisible_grid():
    embed = torch.zeros(16, 4)

    with pytest.raises(AssertionError, match="must be divisible by m_size"):
        triton_pos_embed_interpolate_gcu(
            embed, t=1, h=3, w=4, num_grid_per_side=4, m_size=2, dtype=torch.float32
        )


class _FakeGcu:
    def __init__(self, available):
        self._available = available

    def is_available(self):
        return self._available


def test_patch_is_idempotent(monkeypatch):
    monkeypatch.setattr(bilinear_pos_embed, "_patched", True)

    bilinear_pos_embed.apply_bilinear_pos_embed_gcu_patch()

    assert bilinear_pos_embed._patched is True


def test_patch_skips_without_gcu_runtime(monkeypatch):
    monkeypatch.setattr(bilinear_pos_embed, "_patched", False)
    monkeypatch.setattr(torch, "gcu", None, raising=False)

    bilinear_pos_embed.apply_bilinear_pos_embed_gcu_patch()

    assert bilinear_pos_embed._patched is False


def test_patch_skips_when_gcu_unavailable(monkeypatch):
    monkeypatch.setattr(bilinear_pos_embed, "_patched", False)
    monkeypatch.setattr(torch, "gcu", _FakeGcu(False), raising=False)

    bilinear_pos_embed.apply_bilinear_pos_embed_gcu_patch()

    assert bilinear_pos_embed._patched is False


def test_patch_skips_when_upstream_has_no_triton(monkeypatch):
    qwen3_vl = pytest.importorskip("vllm.model_executor.models.qwen3_vl")
    monkeypatch.setattr(bilinear_pos_embed, "_patched", False)
    monkeypatch.setattr(torch, "gcu", _FakeGcu(True), raising=False)
    monkeypatch.setattr(qwen3_vl, "HAS_TRITON", False, raising=False)

    bilinear_pos_embed.apply_bilinear_pos_embed_gcu_patch()

    assert bilinear_pos_embed._patched is False


def test_patch_replaces_upstream_launcher_and_kernel(monkeypatch):
    qwen3_vl = pytest.importorskip("vllm.model_executor.models.qwen3_vl")
    monkeypatch.setattr(bilinear_pos_embed, "_patched", False)
    monkeypatch.setattr(torch, "gcu", _FakeGcu(True), raising=False)
    monkeypatch.setattr(qwen3_vl, "HAS_TRITON", True, raising=False)
    monkeypatch.setattr(
        qwen3_vl,
        "triton_pos_embed_interpolate",
        getattr(qwen3_vl, "triton_pos_embed_interpolate", None),
        raising=False,
    )
    monkeypatch.setattr(
        qwen3_vl,
        "_bilinear_pos_embed_kernel",
        getattr(qwen3_vl, "_bilinear_pos_embed_kernel", None),
        raising=False,
    )

    bilinear_pos_embed.apply_bilinear_pos_embed_gcu_patch()

    assert bilinear_pos_embed._patched is True
    assert qwen3_vl.triton_pos_embed_interpolate is triton_pos_embed_interpolate_gcu
    assert qwen3_vl._bilinear_pos_embed_kernel is _bilinear_pos_embed_kernel_gcu
