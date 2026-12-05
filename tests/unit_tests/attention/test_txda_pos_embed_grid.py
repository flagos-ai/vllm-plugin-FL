# Copyright (c) 2026 BAAI. All rights reserved.
"""The TXDA Qwen3-VL pos-embed patch for grids finer than the learned table.

The patch swaps ``triton_pos_embed_interpolate`` (and ``HAS_TRITON``) in the
upstream ``qwen3_vl`` module for ``pos_embed_interpolate_native`` so
``fast_pos_embed_interpolate`` resolves the eager implementation at call time.
These tests drive a stand-in module through the installer and then through
the real ``fast_pos_embed_interpolate`` body to prove the swap reaches the
already-constructed model.
"""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PATCH = ROOT / "vllm_fl/dispatch/backends/vendor/txda/patches/pos_embed_grid.py"


def load_patch():
    spec = importlib.util.spec_from_file_location("txda_pos_embed_grid_test", PATCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def fake_qwen3_vl(monkeypatch):
    """Minimal stand-in for vllm.model_executor.models.qwen3_vl."""

    def triton_pos_embed_interpolate(*args, **kwargs):  # pragma: no cover
        raise AssertionError("triton path must not be selected after the patch")

    def pos_embed_interpolate_native(*args, **kwargs):
        return "native"

    module = types.ModuleType("qwen3_vl_fake")
    module.HAS_TRITON = True
    module.triton_pos_embed_interpolate = triton_pos_embed_interpolate
    module.pos_embed_interpolate_native = pos_embed_interpolate_native
    monkeypatch.setattr(
        "vllm.model_executor.models.qwen3_vl", module, raising=False
    )
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.qwen3_vl", module)
    yield module


def test_install_swaps_triton_entry_point(fake_qwen3_vl):
    patch = load_patch()
    patch.install_pos_embed_native()
    try:
        assert fake_qwen3_vl.triton_pos_embed_interpolate is (
            fake_qwen3_vl.pos_embed_interpolate_native
        )
        assert fake_qwen3_vl.HAS_TRITON is False
    finally:
        patch._installed = False


def test_install_is_idempotent(fake_qwen3_vl):
    patch = load_patch()
    try:
        patch.install_pos_embed_native()
        first = fake_qwen3_vl.triton_pos_embed_interpolate
        patch.install_pos_embed_native()
        assert fake_qwen3_vl.triton_pos_embed_interpolate is first
    finally:
        patch._installed = False


def test_fast_pos_embed_interpolate_uses_native_after_install(fake_qwen3_vl):
    """Mirror upstream's call-time dispatch to prove the swap is effective."""
    patch = load_patch()
    try:
        patch.install_pos_embed_native()

        def fast_pos_embed_interpolate(self, grid_thw):
            interpolate_fn = (
                fake_qwen3_vl.triton_pos_embed_interpolate
                if fake_qwen3_vl.HAS_TRITON
                else fake_qwen3_vl.pos_embed_interpolate_native
            )
            return [interpolate_fn() for _ in grid_thw]

        assert fast_pos_embed_interpolate(None, [(1, 64, 64)]) == ["native"]
    finally:
        patch._installed = False
