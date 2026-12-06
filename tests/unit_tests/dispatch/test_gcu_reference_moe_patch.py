# Copyright (c) 2026 BAAI. All rights reserved.

"""Failure/rollback coverage for the GCU reference-MoE patch."""

from types import SimpleNamespace

import pytest

from vllm_fl.dispatch.backends.vendor.gcu.impl import reference_moe


class _Reference:
    class ReferenceBackend:
        moe_align_block_size = "original-align"


class _Router:
    def __setattr__(self, name, value):
        if name == "_has_native_moe_topk":
            raise RuntimeError("injected router failure")
        super().__setattr__(name, value)


def test_reference_moe_patch_rolls_back_on_install_failure(monkeypatch):
    ref_impl = SimpleNamespace(topk_softmax="original-topk")
    router = _Router()

    with pytest.raises(RuntimeError, match="injected router failure"):
        reference_moe._install_reference_moe_patches(
            _Reference, ref_impl, router
        )

    assert _Reference.ReferenceBackend.moe_align_block_size == "original-align"
    assert ref_impl.topk_softmax == "original-topk"
    assert not hasattr(router, "_has_native_moe_topk")
