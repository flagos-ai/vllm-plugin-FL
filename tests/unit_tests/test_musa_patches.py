# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Contract tests for the MUSA patch installers and attention selection."""

from __future__ import annotations

import sys
import types

import pytest


class _FailingModule(types.ModuleType):
    """Module that rejects assignment to one chosen attribute."""

    def __init__(self, name: str, fail_on: str | None = None) -> None:
        super().__init__(name)
        self._fail_on = fail_on

    def __setattr__(self, name, value):
        if not name.startswith("_") and name == self._fail_on:
            raise RuntimeError("injected failure")
        return super().__setattr__(name, value)


def _fake_modules(
    monkeypatch,
    fa_utils,
    *,
    flash_attn=None,
    with_scheduler_metadata=True,
):
    torch_mod = sys.modules["torch"]
    monkeypatch.setattr(torch_mod.musa, "is_available", lambda: True, raising=False)

    vendor = types.ModuleType("flash_attn_interface")
    vendor.flash_attn_varlen_func = lambda *a, **k: None
    if with_scheduler_metadata:
        vendor.get_scheduler_metadata = lambda *a, **k: None

    cache_ops = types.ModuleType("vllm.v1.attention.ops.triton_reshape_and_cache_flash")
    cache_ops.triton_reshape_and_cache_flash = lambda *a, **k: None

    monkeypatch.setitem(sys.modules, "flash_attn_interface", vendor)
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.attention.ops.triton_reshape_and_cache_flash",
        cache_ops,
    )
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.fa_utils", fa_utils)
    monkeypatch.setitem(
        sys.modules, "vllm.v1.attention.backends.flash_attn", flash_attn
    )


def test_flash_attn_patch_is_idempotent(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    fa_utils = types.ModuleType("vllm.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = lambda **kwargs: None
    fa_utils.is_fa_version_supported = lambda version: False
    fa_utils.flash_attn_supports_sinks = lambda: False
    fa_utils.flash_attn_supports_mla = lambda: False

    _fake_modules(monkeypatch, fa_utils)
    monkeypatch.setattr(patch, "_installed", False)

    assert patch.apply_musa_flash_attn_patch() is True
    first = fa_utils.flash_attn_varlen_func
    assert patch.apply_musa_flash_attn_patch() is True
    assert fa_utils.flash_attn_varlen_func is first
    base = {
        "q": None,
        "k": None,
        "v": None,
        "max_seqlen_q": 1,
        "cu_seqlens_q": None,
        "max_seqlen_k": 1,
    }
    with pytest.raises(ValueError, match="fa_version=2"):
        fa_utils.flash_attn_varlen_func(**base, fa_version=3)
    for keyword in ("alibi_slopes", "dynamic_causal", "mask_mod", "aux_tensors"):
        with pytest.raises((ValueError, NotImplementedError), match=keyword):
            fa_utils.flash_attn_varlen_func(**base, **{keyword: object()})

    sentinel = object()
    patch.set_musa_varlen_override(lambda *a, **k: sentinel)
    assert fa_utils.flash_attn_varlen_func(**base) is sentinel
    patch.set_musa_varlen_override(lambda *a, **k: patch._UNHANDLED)
    assert fa_utils.flash_attn_varlen_func(**base) is None
    patch.set_musa_varlen_override(None)


def test_flash_attn_wrapper_translates_public_vllm_contract(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    fa_utils = types.ModuleType("vllm.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = lambda **kwargs: None
    fa_utils.is_fa_version_supported = lambda version: False
    fa_utils.flash_attn_supports_sinks = lambda: False
    fa_utils.flash_attn_supports_mla = lambda: False

    _fake_modules(monkeypatch, fa_utils)
    monkeypatch.setattr(patch, "_installed", False)
    assert patch.apply_musa_flash_attn_patch() is True

    calls = []
    patch.set_musa_varlen_override(
        lambda **kwargs: calls.append(kwargs) or "translated"
    )
    result = fa_utils.flash_attn_varlen_func(
        "q",
        "k",
        "v",
        max_seqlen_q=1,
        cu_seqlens_q="cu_q",
        max_seqlen_k=2,
        cu_seqlens_k="cu_k",
        seqused_k="seq_k",
        q_v="qv",
        dropout_p=0.0,
        softmax_scale=0.125,
        causal=False,
        window_size=(-1, -1),
        out="out",
        scheduler_metadata="sched",
        fa_version=2,
    )

    assert result == "translated"
    assert calls[0]["qv"] == "qv"
    assert "dropout_p" not in calls[0]
    assert "q_v" not in calls[0]
    assert calls[0]["cu_seqlens_k"] == "cu_k"
    assert "fa_version" not in calls[0]
    fa_utils.flash_attn_varlen_func(
        "q", "k", "v", max_seqlen_q=1, cu_seqlens_q="cu_q", max_seqlen_k=1
    )
    patch.set_musa_varlen_override(None)
    assert calls[1]["window_size"] == (-1, -1)
    with pytest.raises(NotImplementedError, match="dropout_p"):
        fa_utils.flash_attn_varlen_func(
            q=None,
            k=None,
            v=None,
            max_seqlen_q=1,
            cu_seqlens_q=None,
            max_seqlen_k=1,
            dropout_p=0.1,
        )


def test_flash_attn_patch_updates_already_loaded_backend_module(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    fa_utils = types.ModuleType("vllm.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = lambda **kwargs: None
    fa_utils.is_fa_version_supported = lambda version: False
    fa_utils.flash_attn_supports_sinks = lambda: False
    fa_utils.flash_attn_supports_mla = lambda: False

    flash_attn = types.ModuleType("vllm.v1.attention.backends.flash_attn")
    flash_attn.get_flash_attn_version = lambda **kwargs: None
    flash_attn.is_fa_version_supported = lambda version: False
    flash_attn.is_flash_attn_varlen_func_available = lambda: False

    _fake_modules(monkeypatch, fa_utils, flash_attn=flash_attn)
    monkeypatch.setattr(patch, "_installed", False)

    assert patch.apply_musa_flash_attn_patch() is True
    assert flash_attn.get_flash_attn_version() == 2
    assert flash_attn.is_fa_version_supported(2) is True
    assert flash_attn.is_flash_attn_varlen_func_available() is True
    assert callable(flash_attn.flash_attn_varlen_func)
    assert callable(flash_attn.get_scheduler_metadata)
    assert callable(flash_attn.reshape_and_cache_flash)
    assert callable(flash_attn.flash_attn_supports_sinks)


def test_flash_attn_patch_accepts_missing_scheduler_metadata(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    fa_utils = types.ModuleType("vllm.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = lambda **kwargs: None
    fa_utils.is_fa_version_supported = lambda version: False
    fa_utils.flash_attn_supports_sinks = lambda: False
    fa_utils.flash_attn_supports_mla = lambda: False

    _fake_modules(monkeypatch, fa_utils, with_scheduler_metadata=False)
    monkeypatch.setattr(patch, "_installed", False)

    assert patch.apply_musa_flash_attn_patch() is True
    with pytest.raises(NotImplementedError, match="scheduler metadata"):
        fa_utils.get_scheduler_metadata()


def test_flash_attn_patch_rolls_back_partial_install(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    original_version = lambda **kwargs: None
    fa_utils = _FailingModule("vllm.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = original_version
    fa_utils.is_fa_version_supported = lambda version: False
    fa_utils.flash_attn_supports_sinks = lambda: False
    fa_utils.flash_attn_supports_mla = lambda: False
    fa_utils._fail_on = "is_fa_version_supported"

    _fake_modules(monkeypatch, fa_utils)
    monkeypatch.setattr(patch, "_installed", False)
    with pytest.raises(RuntimeError, match="injected failure"):
        patch.apply_musa_flash_attn_patch()

    # ``flash_attn_varlen_func`` did not exist before the attempt, so rollback
    # must remove it again rather than leaving a half-installed binding.
    assert not hasattr(fa_utils, "flash_attn_varlen_func")
    assert fa_utils.get_flash_attn_version is original_version
    assert patch._installed is False


class _SelectedBackend:
    def __init__(self, name: str) -> None:
        self.name = name

    def get_path(self) -> str:
        return f"fake.{self.name}"


def test_explicit_attention_backend_is_not_replaced_by_dispatch(monkeypatch):
    import vllm_fl.platform as platform

    calls = []
    monkeypatch.setattr(platform, "_apply_musa_flash_attn_patch", lambda *a: None)
    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")

    import vllm_fl.dispatch as dispatch

    def fake_call_op(name, **kwargs):
        calls.append((name, kwargs))
        return "fake.TRITON_ATTN"

    monkeypatch.setattr(dispatch, "call_op", fake_call_op)

    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    backend = _SelectedBackend("FLASH_ATTN")
    result = platform.PlatformFL.get_attn_backend_cls(backend, selector)
    assert result == "fake.FLASH_ATTN"
    assert calls == []


def test_non_musa_explicit_backend_still_uses_dispatch(monkeypatch):
    import vllm_fl.dispatch as dispatch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "cuda")
    monkeypatch.setattr(dispatch, "call_op", lambda name, **kwargs: "fake.TRITON_ATTN")
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    backend = _SelectedBackend("FLASH_ATTN")
    assert platform.PlatformFL.get_attn_backend_cls(backend, selector) == (
        "fake.TRITON_ATTN"
    )


def test_attention_backend_uses_dispatch_without_explicit_selection(monkeypatch):
    import vllm_fl.dispatch as dispatch
    import vllm_fl.platform as platform

    calls = []

    def fake_call_op(name, **kwargs):
        calls.append((name, kwargs))
        return "fake.TRITON_ATTN"

    monkeypatch.setattr(dispatch, "call_op", fake_call_op)
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    result = platform.PlatformFL.get_attn_backend_cls(None, selector)
    assert result == "fake.TRITON_ATTN"
    assert calls == [("attention_backend", {"use_mla": False, "use_sparse": False})]


def test_manager_publishes_initialized_only_after_registration(monkeypatch):
    import vllm_fl.dispatch.builtin_ops as builtin_ops
    from vllm_fl.dispatch.manager import OpManager

    manager = OpManager()
    observed = []

    def register_builtins(registry):
        observed.append(manager._state.initialized)
        observed.append(manager._state.initializing)

    monkeypatch.setattr(builtin_ops, "register_builtins", register_builtins)

    manager.ensure_initialized()

    assert observed == [False, True]
    assert manager._state.initialized is True
    assert manager._state.initializing is False
