# Copyright (c) 2026 BAAI. All rights reserved.

"""PPU attention-backend selection for MLA models (vLLM 0.32).

The PPU FA3 bridge is dense-only, so ``TheadBackend`` must route dense MLA to
upstream's portable Triton MLA backend and reject sparse MLA instead of falling
back to FLASH_ATTN. These checks are pure dispatch assertions and need no
accelerator.
"""

from types import SimpleNamespace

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


@pytest.mark.parametrize(
    "dtype", [None, "", "auto", "fp16", "float16", "bf16", "bfloat16"]
)
def test_mla_accepts_non_quantized_kv_cache_dtypes(dtype):
    from vllm_fl.dispatch.backends.vendor.thead.thead import (
        validate_mla_kv_cache_dtype,
    )

    validate_mla_kv_cache_dtype(dtype)


@pytest.mark.parametrize("dtype", ["fp8", "fp8_e4m3"])
def test_mla_rejects_quantized_kv_cache_dtypes(dtype):
    from vllm_fl.dispatch.backends.vendor.thead.thead import (
        validate_mla_kv_cache_dtype,
    )

    with pytest.raises(NotImplementedError, match="non-quantized"):
        validate_mla_kv_cache_dtype(dtype)


def test_platform_rejects_fp8_mla_before_backend_dispatch(monkeypatch):
    import vllm_fl.dispatch as dispatch
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "vendor_name", "thead")
    calls = []
    monkeypatch.setattr(
        dispatch,
        "call_op",
        lambda *args, **kwargs: calls.append((args, kwargs)) or "selected-backend",
    )

    bad = SimpleNamespace(use_mla=True, use_sparse=False, kv_cache_dtype="fp8")
    with pytest.raises(NotImplementedError, match="non-quantized"):
        PlatformFL.get_attn_backend_cls(None, bad)
    assert calls == []

    default = SimpleNamespace(use_mla=True, use_sparse=False, kv_cache_dtype="auto")
    assert PlatformFL.get_attn_backend_cls(None, default) == "selected-backend"
    assert len(calls) == 1


def test_mla_install_called_only_on_mla_backend_selection(monkeypatch):
    import vllm_fl.dispatch.backends.vendor.thead.patches.mla_compat as mla_compat
    from vllm_fl.dispatch.backends.vendor.thead.thead import TheadBackend

    calls = []
    monkeypatch.setattr(TheadBackend, "is_available", lambda self: True)
    monkeypatch.setattr(mla_compat, "install_mla_compat", lambda: calls.append(1))

    assert _attention_backend().endswith(
        "vendor.thead.impl.attention.TheadFlashAttentionBackend"
    )
    assert calls == []
    assert _attention_backend(use_mla=True) == (
        AttentionBackendEnum.TRITON_MLA.get_path()
    )
    assert calls == [1]


def test_mla_install_failure_does_not_break_dense_fa3(monkeypatch):
    import vllm_fl.dispatch.backends.vendor.thead.patches.mla_compat as mla_compat
    from vllm_fl.dispatch.backends.vendor.thead.thead import TheadBackend

    def fail_mla_install():
        raise RuntimeError("MLA install failed")

    monkeypatch.setattr(TheadBackend, "is_available", lambda self: True)
    monkeypatch.setattr(mla_compat, "install_mla_compat", fail_mla_install)

    assert _attention_backend().endswith(
        "vendor.thead.impl.attention.TheadFlashAttentionBackend"
    )
    with pytest.raises(RuntimeError, match="MLA install failed"):
        _attention_backend(use_mla=True)


def test_register_builtins_does_not_install_mla(monkeypatch):
    import vllm_fl.dispatch.backends.vendor.thead.patches.mla_compat as mla_compat
    from vllm_fl.dispatch.backends.vendor.thead import register_ops
    from vllm_fl.dispatch.backends.vendor.thead.thead import TheadBackend

    def fail_mla_install():
        raise RuntimeError("MLA install failed")

    monkeypatch.setattr(TheadBackend, "is_available", lambda self: True)
    monkeypatch.setattr(mla_compat, "install_mla_compat", fail_mla_install)

    class Registry:
        def __init__(self):
            self.impls = []

        def register_many(self, impls):
            self.impls = list(impls)

    registry = Registry()
    register_ops.register_builtins(registry)
    assert len(registry.impls) == 1
