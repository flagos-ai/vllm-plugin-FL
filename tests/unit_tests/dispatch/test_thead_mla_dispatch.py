# Copyright (c) 2026 BAAI. All rights reserved.

"""PPU attention-backend selection for MLA models (vLLM 0.32).

The PPU FA3 bridge is dense-only, so ``TheadBackend`` must route dense MLA to
upstream's portable Triton MLA backend and reject sparse MLA instead of falling
back to FLASH_ATTN. These checks are pure dispatch assertions and need no
accelerator.
"""

import pytest

pytest.importorskip("vllm", reason="vLLM required for the backend registry")

from vllm.v1.attention.backends.registry import AttentionBackendEnum  # noqa: E402


def _attention_backend(use_mla: bool = False, use_sparse: bool = False) -> str:
    from vllm_fl.dispatch.backends.vendor.thead.thead import TheadBackend

    return TheadBackend().attention_backend(use_mla=use_mla, use_sparse=use_sparse)


def test_dense_attention_uses_thead_fa3_bridge():
    assert _attention_backend().endswith(
        "vendor.thead.impl.attention.TheadFlashAttentionBackend"
    )


def test_dense_mla_uses_portable_triton_backend():
    assert _attention_backend(use_mla=True) == (
        AttentionBackendEnum.TRITON_MLA.get_path()
    )


@pytest.mark.parametrize("use_mla", [True, False])
def test_sparse_mla_is_rejected(use_mla):
    with pytest.raises(NotImplementedError, match="Sparse MLA"):
        _attention_backend(use_mla=use_mla, use_sparse=True)
