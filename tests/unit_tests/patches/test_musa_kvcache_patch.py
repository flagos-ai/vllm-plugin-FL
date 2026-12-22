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

"""Unit tests for the MUSA KV-cache FlagGems-vllm routing patch."""

from __future__ import annotations

import importlib
import types

import pytest
import torch

from vllm_fl.patches import musa_kvcache

_REAL_IMPORT = importlib.import_module


def _vendor_kernel(
    key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale
):
    return "vendor"


def _gems_kernel(
    key, value, key_cache, value_cache, slot_mapping, kv_cache_dtype, k_scale, v_scale
):
    return "gems"


def _mismatched_kernel(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    kv_cache_dtype,
    k_scale,
    v_scale,
    extra=None,
):
    return "vendor"


@pytest.fixture(autouse=True)
def _reset_patch_state(monkeypatch):
    monkeypatch.setattr(musa_kvcache, "_installed", False)
    monkeypatch.setattr(musa_kvcache, "_originals", {})
    monkeypatch.setattr(musa_kvcache, "_warned_provider_unavailable", False)
    monkeypatch.setattr(musa_kvcache, "_is_musa_platform", lambda: True)
    monkeypatch.setattr("vllm_fl.utils.use_flaggems_op", lambda op_name: True)


def _install_fake_modules(monkeypatch, *, fa_utils, vendor_flash_attn, gems=None):
    gems_module = types.ModuleType("flaggems_vllm.ops.reshape_and_cache_flash")
    gems_module.reshape_and_cache_flash = gems or _gems_kernel
    modules = {
        "flaggems_vllm.ops.reshape_and_cache_flash": gems_module,
        "vllm_musa.v1.attention.backends.fa_utils": fa_utils,
        "vllm_musa.v1.attention.backends.flash_attn": vendor_flash_attn,
    }

    def _fake_import(name, *args, **kwargs):
        if name in modules:
            return modules[name]
        return _REAL_IMPORT(name, *args, **kwargs)

    monkeypatch.setattr(
        musa_kvcache, "importlib", types.SimpleNamespace(import_module=_fake_import)
    )
    return modules


def test_patch_routes_both_vendor_bindings_and_is_idempotent(monkeypatch):
    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    flash_attn = types.ModuleType("vllm_musa.v1.attention.backends.flash_attn")
    fa_utils.reshape_and_cache_flash = _vendor_kernel
    flash_attn.reshape_and_cache_flash = _vendor_kernel
    _install_fake_modules(monkeypatch, fa_utils=fa_utils, vendor_flash_attn=flash_attn)

    assert musa_kvcache.apply_musa_kvcache_patch() is True
    routed_fa_utils = fa_utils.reshape_and_cache_flash
    routed_flash_attn = flash_attn.reshape_and_cache_flash
    assert routed_fa_utils is not _vendor_kernel
    assert routed_flash_attn is not _vendor_kernel

    key = torch.zeros(2, 2, 8)
    value = torch.zeros_like(key)
    key_cache = torch.zeros(2, 4, 2, 8)
    value_cache = torch.zeros_like(key_cache)
    slots = torch.zeros(2, dtype=torch.int32)
    assert (
        routed_fa_utils(key, value, key_cache, value_cache, slots, "auto", None, None)
        == "gems"
    )
    assert (
        routed_flash_attn(key, value, key_cache, value_cache, slots, "auto", None, None)
        == "gems"
    )

    assert musa_kvcache.apply_musa_kvcache_patch() is True
    assert fa_utils.reshape_and_cache_flash is routed_fa_utils
    assert flash_attn.reshape_and_cache_flash is routed_flash_attn


def test_patch_rejects_signature_mismatch(monkeypatch):
    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    flash_attn = types.ModuleType("vllm_musa.v1.attention.backends.flash_attn")
    fa_utils.reshape_and_cache_flash = _vendor_kernel
    flash_attn.reshape_and_cache_flash = _mismatched_kernel
    _install_fake_modules(monkeypatch, fa_utils=fa_utils, vendor_flash_attn=flash_attn)

    assert musa_kvcache.apply_musa_kvcache_patch() is False
    assert fa_utils.reshape_and_cache_flash is _vendor_kernel
    assert flash_attn.reshape_and_cache_flash is _mismatched_kernel


def test_patch_rolls_back_on_partial_install_failure(monkeypatch):
    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    fa_utils.reshape_and_cache_flash = _vendor_kernel

    class FailingModule:
        __name__ = "vllm_musa.v1.attention.backends.flash_attn"

        def __getattr__(self, name):
            if name == "reshape_and_cache_flash":
                return _vendor_kernel
            raise AttributeError(name)

        def __setattr__(self, name, value):
            if name == "reshape_and_cache_flash":
                raise RuntimeError("assignment failed")
            object.__setattr__(self, name, value)

    _install_fake_modules(
        monkeypatch, fa_utils=fa_utils, vendor_flash_attn=FailingModule()
    )

    with pytest.raises(RuntimeError, match="assignment failed"):
        musa_kvcache.apply_musa_kvcache_patch()

    assert fa_utils.reshape_and_cache_flash is _vendor_kernel
    assert musa_kvcache._installed is False


def test_patch_respects_flaggems_op_policy(monkeypatch):
    monkeypatch.setattr("vllm_fl.utils.use_flaggems_op", lambda op_name: False)
    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    flash_attn = types.ModuleType("vllm_musa.v1.attention.backends.flash_attn")
    fa_utils.reshape_and_cache_flash = _vendor_kernel
    flash_attn.reshape_and_cache_flash = _vendor_kernel
    _install_fake_modules(monkeypatch, fa_utils=fa_utils, vendor_flash_attn=flash_attn)

    assert musa_kvcache.apply_musa_kvcache_patch() is False
    assert fa_utils.reshape_and_cache_flash is _vendor_kernel


def test_patch_declines_non_musa(monkeypatch):
    monkeypatch.setattr(musa_kvcache, "_is_musa_platform", lambda: False)
    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    flash_attn = types.ModuleType("vllm_musa.v1.attention.backends.flash_attn")
    fa_utils.reshape_and_cache_flash = _vendor_kernel
    flash_attn.reshape_and_cache_flash = _vendor_kernel
    _install_fake_modules(monkeypatch, fa_utils=fa_utils, vendor_flash_attn=flash_attn)

    assert musa_kvcache.apply_musa_kvcache_patch() is False
    assert fa_utils.reshape_and_cache_flash is _vendor_kernel


def test_patch_routes_contiguous_and_keeps_vendor_for_combined_views(monkeypatch):
    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    flash_attn = types.ModuleType("vllm_musa.v1.attention.backends.flash_attn")
    fa_utils.reshape_and_cache_flash = _vendor_kernel
    flash_attn.reshape_and_cache_flash = _vendor_kernel
    _install_fake_modules(
        monkeypatch,
        fa_utils=fa_utils,
        vendor_flash_attn=flash_attn,
    )

    assert musa_kvcache.apply_musa_kvcache_patch() is True
    routed = fa_utils.reshape_and_cache_flash
    key = torch.zeros(2, 2, 8)
    value = torch.zeros_like(key)
    key_cache = torch.zeros(2, 4, 2, 8)
    value_cache = torch.zeros_like(key_cache)
    slots = torch.zeros(2, dtype=torch.int32)

    assert (
        routed(key, value, key_cache, value_cache, slots, "auto", None, None) == "gems"
    )

    storage = torch.zeros(2, 4, 2, 16)
    assert (
        routed(
            key,
            value,
            storage[..., :8],
            storage[..., 8:],
            slots,
            "auto",
            None,
            None,
        )
        == "vendor"
    )


def test_patch_rejects_default_mismatch(monkeypatch):
    def _defaulted_kernel(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale=None,
    ):
        return "vendor"

    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    flash_attn = types.ModuleType("vllm_musa.v1.attention.backends.flash_attn")
    fa_utils.reshape_and_cache_flash = _defaulted_kernel
    flash_attn.reshape_and_cache_flash = _defaulted_kernel
    _install_fake_modules(monkeypatch, fa_utils=fa_utils, vendor_flash_attn=flash_attn)

    assert musa_kvcache.apply_musa_kvcache_patch() is False
    assert fa_utils.reshape_and_cache_flash is _defaulted_kernel
