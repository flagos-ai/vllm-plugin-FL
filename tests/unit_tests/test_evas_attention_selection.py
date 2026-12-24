# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU probes for the evas attention-backend selection.

MLA has no implementation on this branch (no ``mla_attention`` module), so the
selector must reject it up front instead of resolving to a missing module.
"""

import pytest

from vllm_fl.dispatch.backends.vendor.evas import evas


@pytest.fixture
def backend(monkeypatch):
    # The enum-slot registration is covered by its own path; keep this probe
    # isolated from the vLLM registry.
    monkeypatch.setattr(evas, "register_attention_backends", lambda: None)
    return evas.EvasBackend()


def test_gqa_selection_returns_evas_attention(backend):
    path = backend.attention_backend()
    assert path.endswith("attention.EvasAttentionBackend")


def test_mla_selection_is_rejected(backend):
    with pytest.raises(ValueError, match="MLA attention is not supported"):
        backend.attention_backend(use_mla=True)


def test_sparse_without_mla_is_rejected(backend):
    with pytest.raises(ValueError, match="use_sparse"):
        backend.attention_backend(use_sparse=True)
