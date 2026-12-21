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

from vllm_fl.dispatch.registry import OpRegistry
from vllm_fl.dispatch.types import BackendImplKind, OpImpl


@pytest.fixture(autouse=True)
def reset_flash_attn_patch_state(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    monkeypatch.setattr(patch, "_installed", False)
    monkeypatch.setattr(patch, "_installed_kvcache_route", None)
    monkeypatch.setattr(patch, "_fa_utils_patch_state", [])


def _impl(op_name, impl_id):
    return OpImpl(
        op_name=op_name,
        impl_id=impl_id,
        kind=BackendImplKind.DEFAULT,
        fn=lambda: None,
    )


class _Manager:
    policy_epoch = 0

    def __init__(self):
        self.registry = OpRegistry()
        self.first_use = []
        self.failed = []

    def _resolve_impl(self, op_name):
        implementations = self.registry.get_implementations(op_name)
        if not implementations:
            raise KeyError(op_name)
        return implementations[0]

    def _record_first_use(self, op_name, impl):
        self.first_use.append((op_name, impl.impl_id))

    def _mark_failed_impl(self, op_name, impl_id):
        self.failed.append((op_name, impl_id))

    def _call_with_hooks(self, op_name, fn, args, kwargs):
        return fn(*args, **kwargs)

    def call(self, op_name, *args, **kwargs):
        return self._resolve_impl(op_name).fn(*args, **kwargs)


def test_registry_unregister_impl_removes_only_requested_entry():
    registry = OpRegistry()
    registry.register_impl(_impl("mrope", "default.flagos"))
    registry.register_impl(_impl("mrope", "reference.torch"))

    assert registry.unregister_impl("mrope", "default.flagos") is True
    assert registry.get_implementation("mrope", "default.flagos") is None
    assert registry.get_implementation("mrope", "reference.torch") is not None


def test_registry_unregister_impl_is_idempotent():
    registry = OpRegistry()
    assert registry.unregister_impl("mrope", "default.flagos") is False


class _FailingModule(types.ModuleType):
    """Module that rejects assignment to one chosen attribute."""

    def __init__(self, name: str, fail_on: str | None = None) -> None:
        super().__init__(name)
        self._fail_on = fail_on

    def __setattr__(self, name, value):
        if not name.startswith("_") and name == self._fail_on:
            raise RuntimeError("injected failure")
        return super().__setattr__(name, value)


def _fake_modules(monkeypatch, fa_utils):
    torch_mod = sys.modules["torch"]
    monkeypatch.setattr(torch_mod.musa, "is_available", lambda: True, raising=False)

    vendor = types.ModuleType("flash_attn_interface")
    vendor.flash_attn_varlen_func = lambda *a, **k: None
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
    with pytest.raises(ValueError, match="fa_version=2"):
        fa_utils.flash_attn_varlen_func(fa_version=3)


def test_flash_attn_patch_unapply_restores_original_bindings(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    original_version = lambda **kwargs: None
    fa_utils = types.ModuleType("vllm.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = original_version
    fa_utils.is_fa_version_supported = lambda version: False
    fa_utils.flash_attn_supports_sinks = lambda: False
    fa_utils.flash_attn_supports_mla = lambda: False

    _fake_modules(monkeypatch, fa_utils)
    assert patch.apply_musa_flash_attn_patch() is True
    assert patch.unapply_musa_flash_attn_patch() is True
    assert fa_utils.get_flash_attn_version is original_version
    assert not hasattr(fa_utils, "flash_attn_varlen_func")
    assert patch._installed is False
    assert patch.unapply_musa_flash_attn_patch() is False


def test_flash_attn_patch_reapplies_when_kvcache_route_changes(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    fa_utils = types.ModuleType("vllm.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = lambda **kwargs: None
    fa_utils.is_fa_version_supported = lambda version: False
    fa_utils.flash_attn_supports_sinks = lambda: False
    fa_utils.flash_attn_supports_mla = lambda: False
    _fake_modules(monkeypatch, fa_utils)
    monkeypatch.setattr(patch, "_profile_flaggems_kvcache", False)

    assert patch.apply_musa_flash_attn_patch() is True
    triton_writer = fa_utils.reshape_and_cache_flash

    def gems_writer(*args, **kwargs):
        return "gems"

    gems_writer.SUPPORTS_COMBINED_VIEW_STRIDES = True
    gem_module = types.ModuleType("flaggems_vllm.ops.reshape_and_cache_flash")
    gem_module.reshape_and_cache_flash = gems_writer
    _install_module_chain(
        monkeypatch, "flaggems_vllm.ops.reshape_and_cache_flash", gem_module
    )
    monkeypatch.setattr(patch, "_profile_flaggems_kvcache", True)

    assert patch.apply_musa_flash_attn_patch() is True
    assert fa_utils.reshape_and_cache_flash is gems_writer
    assert triton_writer is not gems_writer

    patch.set_profile_flaggems_kvcache(False)
    assert patch._installed is True
    assert patch._installed_kvcache_route is True
    assert patch.apply_musa_flash_attn_patch() is True
    assert fa_utils.reshape_and_cache_flash is triton_writer
    assert patch._installed_kvcache_route is False


def test_flash_attn_patch_preserves_previous_route_when_reconfigure_fails(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    fa_utils = types.ModuleType("vllm.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = lambda **kwargs: None
    fa_utils.is_fa_version_supported = lambda version: False
    fa_utils.flash_attn_supports_sinks = lambda: False
    fa_utils.flash_attn_supports_mla = lambda: False
    _fake_modules(monkeypatch, fa_utils)
    monkeypatch.setattr(patch, "_profile_flaggems_kvcache", False)
    assert patch.apply_musa_flash_attn_patch() is True
    previous_varlen = fa_utils.flash_attn_varlen_func
    previous_kv = fa_utils.reshape_and_cache_flash

    monkeypatch.setattr(patch, "_profile_flaggems_kvcache", True)
    monkeypatch.setattr(patch, "_get_flag_gems_kvcache_writer", lambda: None)

    with pytest.raises(RuntimeError, match="stride-aware FlagGems-vllm"):
        patch.apply_musa_flash_attn_patch()
    assert patch._installed is True
    assert patch._installed_kvcache_route is False
    assert fa_utils.flash_attn_varlen_func is previous_varlen
    assert fa_utils.reshape_and_cache_flash is previous_kv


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


def test_flash_attn_patch_requires_profile_kvcache_writer(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    fa_utils = types.ModuleType("vllm.v1.attention.backends.fa_utils")
    fa_utils.get_flash_attn_version = lambda **kwargs: None
    fa_utils.is_fa_version_supported = lambda version: False
    fa_utils.flash_attn_supports_sinks = lambda: False
    fa_utils.flash_attn_supports_mla = lambda: False

    _fake_modules(monkeypatch, fa_utils)
    monkeypatch.setattr(patch, "_installed", False)
    monkeypatch.setattr(patch, "_profile_flaggems_kvcache", True)
    monkeypatch.setattr(patch, "_get_flag_gems_kvcache_writer", lambda: None)

    with pytest.raises(RuntimeError, match="FlagGems-vllm KV-cache writer"):
        patch.apply_musa_flash_attn_patch()
    assert not hasattr(fa_utils, "flash_attn_varlen_func")
    assert patch._installed is False


def test_flaggems_kvcache_route_follows_the_profile(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    monkeypatch.setattr(
        patch, "_profile_flaggems_kvcache", patch._profile_flaggems_kvcache
    )
    monkeypatch.setattr(patch, "_vendor_kvcache_installed", False)
    monkeypatch.setattr(patch, "_vendor_kvcache_originals", [])
    patch.set_profile_flaggems_kvcache(True)
    assert patch._prefer_flaggems_kvcache() is True

    patch.set_profile_flaggems_kvcache(False)
    assert patch._prefer_flaggems_kvcache() is False


def test_vendor_attention_route_follows_the_profile(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    patch.set_profile_vendor_attention(True)
    assert patch.prefer_vendor_attention() is True

    patch.set_profile_vendor_attention(False)
    assert patch.prefer_vendor_attention() is False


def _install_module_chain(monkeypatch, name, module):
    parts = name.split(".")
    for index in range(1, len(parts)):
        parent_name = ".".join(parts[:index])
        if parent_name not in sys.modules:
            parent = types.ModuleType(parent_name)
            parent.__path__ = []
            monkeypatch.setitem(sys.modules, parent_name, parent)
    monkeypatch.setitem(sys.modules, name, module)


def test_vendor_kvcache_patch_is_atomic_and_idempotent(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    def gems_fn(*args, **kwargs):
        return "gems"

    def fa_original(*args, **kwargs):
        return "fa"

    def backend_original(*args, **kwargs):
        return "backend"

    gem_module = types.ModuleType("flaggems_vllm.ops.reshape_and_cache_flash")
    gems_fn.SUPPORTS_COMBINED_VIEW_STRIDES = True
    gem_module.reshape_and_cache_flash = gems_fn
    _install_module_chain(
        monkeypatch, "flaggems_vllm.ops.reshape_and_cache_flash", gem_module
    )

    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    fa_utils.reshape_and_cache_flash = fa_original
    _install_module_chain(
        monkeypatch, "vllm_musa.v1.attention.backends.fa_utils", fa_utils
    )

    flash_attn = types.ModuleType("vllm_musa.v1.attention.backends.flash_attn")
    flash_attn.reshape_and_cache_flash = backend_original
    _install_module_chain(
        monkeypatch, "vllm_musa.v1.attention.backends.flash_attn", flash_attn
    )
    monkeypatch.setattr(patch, "_profile_flaggems_kvcache", True)
    monkeypatch.setattr(patch, "_vendor_kvcache_installed", False)
    monkeypatch.setattr(patch, "_vendor_kvcache_originals", [])

    assert patch.apply_vendor_musa_kvcache_patch() is True
    assert fa_utils.reshape_and_cache_flash is gems_fn
    assert flash_attn.reshape_and_cache_flash is gems_fn
    assert patch.apply_vendor_musa_kvcache_patch() is True

    failing_backend = _FailingModule("vllm_musa.v1.attention.backends.flash_attn")
    failing_backend.reshape_and_cache_flash = backend_original
    failing_backend._fail_on = "reshape_and_cache_flash"
    monkeypatch.setitem(
        sys.modules, "vllm_musa.v1.attention.backends.flash_attn", failing_backend
    )
    fa_utils.reshape_and_cache_flash = fa_original
    monkeypatch.setattr(patch, "_vendor_kvcache_installed", False)
    monkeypatch.setattr(patch, "_vendor_kvcache_originals", [])

    assert patch.apply_vendor_musa_kvcache_patch() is False
    assert fa_utils.reshape_and_cache_flash is fa_original
    assert failing_backend.reshape_and_cache_flash is backend_original
    assert patch._vendor_kvcache_installed is False


def test_disabling_profile_restores_vendor_kvcache_bindings(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    def gems_fn(*args, **kwargs):
        return "gems"

    def fa_original(*args, **kwargs):
        return "fa"

    def backend_original(*args, **kwargs):
        return "backend"

    gems_fn.SUPPORTS_COMBINED_VIEW_STRIDES = True
    gem_module = types.ModuleType("flaggems_vllm.ops.reshape_and_cache_flash")
    gem_module.reshape_and_cache_flash = gems_fn
    _install_module_chain(
        monkeypatch, "flaggems_vllm.ops.reshape_and_cache_flash", gem_module
    )
    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    fa_utils.reshape_and_cache_flash = fa_original
    _install_module_chain(
        monkeypatch, "vllm_musa.v1.attention.backends.fa_utils", fa_utils
    )
    flash_attn = types.ModuleType("vllm_musa.v1.attention.backends.flash_attn")
    flash_attn.reshape_and_cache_flash = backend_original
    _install_module_chain(
        monkeypatch, "vllm_musa.v1.attention.backends.flash_attn", flash_attn
    )
    monkeypatch.setattr(patch, "_profile_flaggems_kvcache", True)
    monkeypatch.setattr(patch, "_vendor_kvcache_installed", False)
    monkeypatch.setattr(patch, "_vendor_kvcache_originals", [])

    assert patch.apply_vendor_musa_kvcache_patch() is True
    patch.set_profile_flaggems_kvcache(False)

    assert fa_utils.reshape_and_cache_flash is fa_original
    assert flash_attn.reshape_and_cache_flash is backend_original
    assert patch._vendor_kvcache_installed is False
    assert patch._vendor_kvcache_originals == []
    assert patch._prefer_flaggems_kvcache() is False


def test_vendor_kvcache_patch_rejects_older_writer_without_stride_marker(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch

    def gems_fn(*args, **kwargs):
        return "gems"

    def fa_original(*args, **kwargs):
        return "fa"

    def backend_original(*args, **kwargs):
        return "backend"

    gem_module = types.ModuleType("flaggems_vllm.ops.reshape_and_cache_flash")
    gem_module.reshape_and_cache_flash = gems_fn
    _install_module_chain(
        monkeypatch, "flaggems_vllm.ops.reshape_and_cache_flash", gem_module
    )

    fa_utils = types.ModuleType("vllm_musa.v1.attention.backends.fa_utils")
    fa_utils.reshape_and_cache_flash = fa_original
    _install_module_chain(
        monkeypatch, "vllm_musa.v1.attention.backends.fa_utils", fa_utils
    )
    flash_attn = types.ModuleType("vllm_musa.v1.attention.backends.flash_attn")
    flash_attn.reshape_and_cache_flash = backend_original
    _install_module_chain(
        monkeypatch, "vllm_musa.v1.attention.backends.flash_attn", flash_attn
    )
    monkeypatch.setattr(patch, "_profile_flaggems_kvcache", True)
    monkeypatch.setattr(patch, "_vendor_kvcache_installed", False)
    monkeypatch.setattr(patch, "_vendor_kvcache_originals", [])

    assert patch.apply_vendor_musa_kvcache_patch() is False
    assert fa_utils.reshape_and_cache_flash is fa_original
    assert flash_attn.reshape_and_cache_flash is backend_original
    assert patch._vendor_kvcache_installed is False


def test_mrope_patch_skips_non_musa(monkeypatch):
    import vllm_fl.patches.musa_mrope_dispatch as patch

    monkeypatch.setattr(patch, "_installed", False)
    monkeypatch.setattr(patch, "_musa", lambda: False)
    assert patch.apply_musa_mrope_dispatch_patch() is False
    assert patch._installed is False


def test_mrope_patch_rejects_unsupported_api_before_side_effects(monkeypatch):
    import vllm.model_executor.layers.rotary_embedding.mrope as mrope_module

    import vllm_fl.dispatch as dispatch
    import vllm_fl.patches.musa_mrope_dispatch as patch

    class UnsupportedMRotaryEmbedding:
        def forward_native(self, positions, query):
            return query, None

        def _compute_cos_sin_cache(self):
            return None

    fake = types.ModuleType("flaggems_vllm.ops.mrope")
    fake.mrope = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops.mrope", fake)
    monkeypatch.setattr(mrope_module, "MRotaryEmbedding", UnsupportedMRotaryEmbedding)
    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(patch, "_installed", False)
    manager = _Manager()
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)

    assert patch.apply_musa_mrope_dispatch_patch() is False
    assert manager.registry.get_implementations("mrope") == []
    assert patch._installed is False


def test_mrope_wrapper_routes_through_dispatch(monkeypatch):
    """The MRotaryEmbedding wrapper must reach the registered FlagGems kernel."""
    import torch

    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    import vllm_fl.dispatch as dispatch
    import vllm_fl.patches.musa_mrope_dispatch as patch

    calls = {}

    def fake_mrope(
        query,
        key,
        cos_sin_cache,
        positions,
        section_t,
        section_h,
        section_w,
        head_size,
        rotary_dim,
        is_interleaved=False,
        is_interleaved_glm=False,
        is_neox_style=True,
        axis_map=None,
    ):
        calls["sections"] = (section_t, section_h, section_w)
        calls["head_size"] = head_size

    fake = types.ModuleType("flaggems_vllm.ops.mrope")
    fake.mrope = fake_mrope
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops.mrope", fake)
    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(patch, "_installed", False)
    manager = _Manager()
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)
    monkeypatch.setattr(
        MRotaryEmbedding, "forward_native", MRotaryEmbedding.forward_native
    )
    monkeypatch.setattr(
        MRotaryEmbedding,
        "_compute_cos_sin_cache",
        MRotaryEmbedding._compute_cos_sin_cache,
    )
    assert patch.apply_musa_mrope_dispatch_patch() is True
    assert manager.registry.get_implementation("mrope", "default.flagos") is not None
    assert manager.registry.get_implementation("mrope", "reference.torch") is not None

    cache = torch.zeros(8, 8, dtype=torch.bfloat16)
    module = types.SimpleNamespace(
        mrope_section=(2, 2, 2),
        head_size=8,
        rotary_dim=8,
        mrope_interleaved=False,
        is_neox_style=True,
        _match_cos_sin_cache_dtype=lambda q: cache,
    )
    query = torch.zeros(2, 32, dtype=torch.bfloat16)
    key = torch.zeros(2, 8, dtype=torch.bfloat16)
    positions = torch.zeros(3, 2, dtype=torch.long)

    q_out, k_out = MRotaryEmbedding.forward_native(module, positions, query, key)

    assert calls["sections"] == (2, 2, 2)
    assert calls["head_size"] == 8
    assert q_out.shape == query.shape
    assert k_out.shape == key.shape


def test_mrope_patch_installs_host_cache_wrapper_and_is_idempotent(monkeypatch):
    import torch

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    import vllm_fl.dispatch as dispatch
    import vllm_fl.ops.rotary_embedding as rotary_mod
    import vllm_fl.patches.musa_mrope_dispatch as patch

    fake = types.ModuleType("flaggems_vllm.ops.mrope")
    fake.mrope = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops.mrope", fake)
    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(patch, "_installed", False)
    manager = _Manager()
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)
    monkeypatch.setattr(
        rotary_mod, "current_platform", types.SimpleNamespace(device_type="cpu")
    )
    monkeypatch.setattr(
        MRotaryEmbedding, "forward_native", MRotaryEmbedding.forward_native
    )
    monkeypatch.setattr(
        MRotaryEmbedding,
        "_compute_cos_sin_cache",
        MRotaryEmbedding._compute_cos_sin_cache,
    )

    assert patch.apply_musa_mrope_dispatch_patch() is True
    first_forward = MRotaryEmbedding.forward_native
    first_cache = MRotaryEmbedding._compute_cos_sin_cache
    first_default = manager.registry.get_implementation("mrope", "default.flagos")
    assert getattr(first_cache, "_vllm_fl_mrope_cpu_cache", False)

    assert patch.apply_musa_mrope_dispatch_patch() is True
    assert MRotaryEmbedding.forward_native is first_forward
    assert MRotaryEmbedding._compute_cos_sin_cache is first_cache
    assert (
        manager.registry.get_implementation("mrope", "default.flagos") is first_default
    )

    config = VllmConfig()
    config.compilation_config.custom_ops = ["all"]
    with set_current_vllm_config(config):
        layer = MRotaryEmbedding(
            head_size=8,
            rotary_dim=8,
            max_position_embeddings=8,
            base=10000.0,
            is_neox_style=True,
            dtype=torch.bfloat16,
            mrope_section=[2, 1, 1],
            mrope_interleaved=True,
        )
    assert layer.cos_sin_cache.shape == (32, 8)
    assert layer.cos_sin_cache.device.type == "cpu"


def test_mrope_patch_installs_cache_when_forward_wrapper_already_present(monkeypatch):
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    import vllm_fl.dispatch as dispatch
    import vllm_fl.patches.musa_mrope_dispatch as patch

    fake = types.ModuleType("flaggems_vllm.ops.mrope")
    fake.mrope = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops.mrope", fake)
    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(patch, "_installed", False)
    manager = _Manager()
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)
    monkeypatch.setattr(
        MRotaryEmbedding,
        "_compute_cos_sin_cache",
        MRotaryEmbedding._compute_cos_sin_cache,
    )

    def existing_forward(self, positions, query, key=None, offsets=None):
        return query, key

    existing_forward._vllm_fl_mrope = True
    monkeypatch.setattr(MRotaryEmbedding, "forward_native", existing_forward)

    assert patch.apply_musa_mrope_dispatch_patch() is True
    assert MRotaryEmbedding.forward_native is existing_forward
    assert getattr(
        MRotaryEmbedding._compute_cos_sin_cache,
        "_vllm_fl_mrope_cpu_cache",
        False,
    )


@pytest.mark.parametrize(
    "case",
    [
        "key_none",
        "offsets",
        "positions_1d",
        "positions_wrong_axis",
        "sections_none",
        "sections_bad",
        "dtype",
        "partial_rotary",
        "query_3d",
    ],
)
def test_mrope_wrapper_falls_back_before_dispatch(monkeypatch, case):
    import torch

    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    import vllm_fl.dispatch as dispatch
    import vllm_fl.patches.musa_mrope_dispatch as patch

    fake = types.ModuleType("flaggems_vllm.ops.mrope")

    def fail_if_dispatched(*args, **kwargs):
        raise AssertionError("unsupported input must not reach dispatch")

    fake.mrope = fail_if_dispatched
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops.mrope", fake)
    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(patch, "_installed", False)
    manager = _Manager()
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)
    monkeypatch.setattr(
        MRotaryEmbedding,
        "_compute_cos_sin_cache",
        MRotaryEmbedding._compute_cos_sin_cache,
    )

    calls = []

    def original_forward(self, positions, query, key=None, offsets=None):
        calls.append((positions, query, key, offsets))
        return query, key

    monkeypatch.setattr(MRotaryEmbedding, "forward_native", original_forward)
    assert patch.apply_musa_mrope_dispatch_patch() is True

    positions = torch.zeros(3, 2, dtype=torch.long)
    query = torch.zeros(2, 32, dtype=torch.bfloat16)
    key = torch.zeros(2, 8, dtype=torch.bfloat16)
    offsets = None
    module = types.SimpleNamespace(
        mrope_section=(2, 2, 2),
        head_size=8,
        rotary_dim=8,
        mrope_interleaved=False,
        is_neox_style=True,
        _match_cos_sin_cache_dtype=lambda value: value,
    )
    if case == "key_none":
        key = None
    elif case == "offsets":
        offsets = torch.zeros(2, dtype=torch.long)
    elif case == "positions_1d":
        positions = torch.zeros(2, dtype=torch.long)
    elif case == "positions_wrong_axis":
        positions = torch.zeros(2, 3, dtype=torch.long)
    elif case == "sections_none":
        module.mrope_section = None
    elif case == "sections_bad":
        module.mrope_section = (4, 4)
    elif case == "dtype":
        query = query.float()
        key = key.float()
    elif case == "partial_rotary":
        module.rotary_dim = 4
    elif case == "query_3d":
        query = torch.zeros(2, 4, 8, dtype=torch.bfloat16)
        key = torch.zeros(2, 4, 8, dtype=torch.bfloat16)

    result = MRotaryEmbedding.forward_native(
        module, positions, query, key, offsets=offsets
    )

    assert result == (query, key)
    assert len(calls) == 1


def test_mrope_patch_rolls_back_forward_wrapper_on_cache_failure(monkeypatch):
    import vllm.model_executor.layers.rotary_embedding.mrope as mrope_module
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    import vllm_fl.dispatch as dispatch
    import vllm_fl.patches.musa_mrope_dispatch as patch

    class _FailOnCacheAssign(type):
        def __setattr__(cls, name, value):
            if name == "_compute_cos_sin_cache":
                raise RuntimeError("injected cache failure")
            return super().__setattr__(name, value)

    class FailingMRotaryEmbedding(MRotaryEmbedding, metaclass=_FailOnCacheAssign):
        pass

    original_forward = FailingMRotaryEmbedding.forward_native
    original_cache = FailingMRotaryEmbedding._compute_cos_sin_cache
    fake = types.ModuleType("flaggems_vllm.ops.mrope")
    fake.mrope = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops.mrope", fake)
    monkeypatch.setattr(mrope_module, "MRotaryEmbedding", FailingMRotaryEmbedding)
    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(patch, "_installed", False)
    manager = _Manager()
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)

    assert patch.apply_musa_mrope_dispatch_patch() is False
    assert FailingMRotaryEmbedding.forward_native is original_forward
    assert FailingMRotaryEmbedding._compute_cos_sin_cache is original_cache
    assert manager.registry.get_implementation("mrope", "default.flagos") is None
    assert manager.registry.get_implementation("mrope", "reference.torch") is None
    assert patch._installed is False


def test_mrope_patch_unapply_restores_upstream_methods_and_registry(monkeypatch):
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    import vllm_fl.dispatch as dispatch
    import vllm_fl.patches.musa_mrope_dispatch as patch

    fake = types.ModuleType("flaggems_vllm.ops.mrope")
    fake.mrope = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops.mrope", fake)
    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(patch, "_installed", False)
    monkeypatch.setattr(patch, "_registration_state", None)
    manager = _Manager()
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)
    monkeypatch.setattr(
        MRotaryEmbedding, "forward_native", MRotaryEmbedding.forward_native
    )
    monkeypatch.setattr(
        MRotaryEmbedding,
        "_compute_cos_sin_cache",
        MRotaryEmbedding._compute_cos_sin_cache,
    )

    original_forward = MRotaryEmbedding.forward_native
    original_cache = MRotaryEmbedding._compute_cos_sin_cache
    assert patch.apply_musa_mrope_dispatch_patch() is True
    assert patch._installed is True
    assert manager.registry.get_implementation("mrope", "default.flagos") is not None

    assert patch.unapply_musa_mrope_dispatch_patch() is True
    assert MRotaryEmbedding.forward_native is original_forward
    assert MRotaryEmbedding._compute_cos_sin_cache is original_cache
    assert manager.registry.get_implementation("mrope", "default.flagos") is None
    assert manager.registry.get_implementation("mrope", "reference.torch") is None
    assert patch._installed is False
    assert patch.unapply_musa_mrope_dispatch_patch() is False


def test_unquantized_gemm_patch_fallback_and_unapply(monkeypatch):
    import torch

    from vllm.model_executor.layers import utils as layers_utils
    from vllm.platforms import current_platform

    import vllm_fl.patches.musa_unquantized_gemm as patch

    calls = []

    def original(layer, x, weight, bias=None):
        calls.append((x.shape, weight.shape, bias is None))
        return "original"

    monkeypatch.setattr(layers_utils, "default_unquantized_gemm", original)
    monkeypatch.setattr(patch, "_installed", False)
    monkeypatch.setattr(current_platform, "device_type", "musa", raising=False)

    assert patch.apply_musa_unquantized_gemm_patch() is True
    patched = layers_utils.default_unquantized_gemm
    assert patched is not original
    x = torch.zeros(8, 16, dtype=torch.bfloat16)
    weight = torch.zeros(24, 16, dtype=torch.bfloat16)
    bias = torch.zeros(24, dtype=torch.bfloat16)
    assert patched(None, x, weight, bias) == "original"
    assert calls == [((8, 16), (24, 16), False)]

    assert patch.unapply_musa_unquantized_gemm_patch() is True
    assert layers_utils.default_unquantized_gemm is original
    assert patch._installed is False
    assert patch.unapply_musa_unquantized_gemm_patch() is False


@pytest.mark.skipif(
    not (
        hasattr(__import__("torch"), "musa") and __import__("torch").musa.is_available()
    ),
    reason="requires a MUSA device",
)
def test_unquantized_gemm_patch_bias_addmm_accuracy(monkeypatch):
    import torch

    from vllm.model_executor.layers import utils as layers_utils
    from vllm.platforms import current_platform

    import vllm_fl.patches.musa_unquantized_gemm as patch

    def original(layer, x, weight, bias=None):
        return torch.nn.functional.linear(x, weight, bias)

    monkeypatch.setattr(layers_utils, "default_unquantized_gemm", original)
    monkeypatch.setattr(patch, "_installed", False)
    monkeypatch.setattr(current_platform, "device_type", "musa", raising=False)
    assert patch.apply_musa_unquantized_gemm_patch() is True

    x = torch.randn(2, 4, 16, dtype=torch.bfloat16, device="musa")
    weight = torch.randn(24, 16, dtype=torch.bfloat16, device="musa")
    bias = torch.randn(24, dtype=torch.bfloat16, device="musa")
    out = layers_utils.default_unquantized_gemm(None, x, weight, bias)
    ref = (
        torch.nn.functional.linear(
            x.cpu().float().reshape(-1, 16),
            weight.cpu().float(),
            bias.cpu().float(),
        )
        .reshape(2, 4, 24)
        .to(torch.bfloat16)
    )
    assert out.shape == (2, 4, 24)
    torch.testing.assert_close(out.cpu(), ref, atol=2e-2, rtol=1e-2)
    patch.unapply_musa_unquantized_gemm_patch()


class _SelectedBackend:
    def __init__(self, name: str) -> None:
        self.name = name

    def get_path(self) -> str:
        return f"fake.{self.name}"


def test_profile_vendor_flash_attn_is_selected_when_enabled(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as flash_patch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
    register_calls = []
    kv_calls = []
    vendor_platform = types.ModuleType("vllm_musa.platform")
    vendor_platform.register_attention_backends = lambda: register_calls.append(True)
    _install_module_chain(monkeypatch, "vllm_musa.platform", vendor_platform)
    monkeypatch.setattr(flash_patch, "prefer_vendor_attention", lambda: True)
    monkeypatch.setattr(
        flash_patch,
        "apply_vendor_musa_kvcache_patch",
        lambda: kv_calls.append(True) or True,
    )
    monkeypatch.setattr(
        platform,
        "_apply_musa_flash_attn_patch",
        lambda *args: register_calls.append("fallback"),
    )

    class _VendorBackend:
        name = "FLASH_ATTN"

        def get_path(self):
            return (
                "vllm_musa.v1.attention.backends.flash_attn.MUSAFlashAttentionBackend"
            )

    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    result = platform.PlatformFL.get_attn_backend_cls(_VendorBackend(), selector)
    assert result == (
        "vllm_musa.v1.attention.backends.flash_attn.MUSAFlashAttentionBackend"
    )
    assert register_calls == [True]
    assert kv_calls == [True]


def test_profile_vendor_flash_attn_fails_without_kvcache_route(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as flash_patch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
    vendor_platform = types.ModuleType("vllm_musa.platform")
    vendor_platform.register_attention_backends = lambda: None
    _install_module_chain(monkeypatch, "vllm_musa.platform", vendor_platform)
    monkeypatch.setattr(flash_patch, "prefer_vendor_attention", lambda: True)
    monkeypatch.setattr(flash_patch, "apply_vendor_musa_kvcache_patch", lambda: False)

    class _VendorBackend:
        name = "FLASH_ATTN"

        def get_path(self):
            return (
                "vllm_musa.v1.attention.backends.flash_attn.MUSAFlashAttentionBackend"
            )

    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    with pytest.raises(RuntimeError, match="FlagGems-vllm combined-view"):
        platform.PlatformFL.get_attn_backend_cls(_VendorBackend(), selector)


def test_profile_vendor_flash_attn_fails_when_registration_raises(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as flash_patch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
    vendor_platform = types.ModuleType("vllm_musa.platform")

    def fail_registration():
        raise RuntimeError("vendor registration failed")

    vendor_platform.register_attention_backends = fail_registration
    _install_module_chain(monkeypatch, "vllm_musa.platform", vendor_platform)
    monkeypatch.setattr(flash_patch, "prefer_vendor_attention", lambda: True)
    fallback_calls = []
    monkeypatch.setattr(
        platform,
        "_apply_musa_flash_attn_patch",
        lambda *args: fallback_calls.append(True),
    )

    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    with pytest.raises(RuntimeError, match="registration failed"):
        platform.PlatformFL.get_attn_backend_cls(
            _SelectedBackend("FLASH_ATTN"), selector
        )
    assert fallback_calls == []


def test_profile_vendor_flash_attn_fails_without_vendor_path(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as flash_patch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
    vendor_platform = types.ModuleType("vllm_musa.platform")
    vendor_platform.register_attention_backends = lambda: None
    _install_module_chain(monkeypatch, "vllm_musa.platform", vendor_platform)
    monkeypatch.setattr(flash_patch, "prefer_vendor_attention", lambda: True)
    fallback_calls = []
    monkeypatch.setattr(
        platform,
        "_apply_musa_flash_attn_patch",
        lambda *args: fallback_calls.append(True),
    )

    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    with pytest.raises(RuntimeError, match="Refusing to fall back"):
        platform.PlatformFL.get_attn_backend_cls(
            _SelectedBackend("FLASH_ATTN"), selector
        )
    assert fallback_calls == []


def test_non_profile_flash_attn_keeps_the_standard_route(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as flash_patch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
    monkeypatch.setattr(flash_patch, "prefer_vendor_attention", lambda: False)
    calls = []
    monkeypatch.setattr(
        platform,
        "_apply_musa_flash_attn_patch",
        lambda *args: calls.append("fallback"),
    )
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    result = platform.PlatformFL.get_attn_backend_cls(
        _SelectedBackend("FLASH_ATTN"), selector
    )
    assert result == "fake.FLASH_ATTN"
    assert calls == ["fallback"]


def test_profile_flaggems_attention_is_selected_when_stack_is_valid(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as flash_patch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
    monkeypatch.setattr(flash_patch, "prefer_flaggems_attention", lambda: True)
    calls = []
    monkeypatch.setattr(
        flash_patch,
        "validate_flaggems_attention_stack",
        lambda: calls.append(True),
    )
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    for selected in (None, _SelectedBackend("FLASH_ATTN")):
        result = platform.PlatformFL.get_attn_backend_cls(selected, selector)
        assert result == (
            "vllm_fl.dispatch.backends.flaggems.impl.attention.AttentionFLBackend"
        )
    assert calls == [True, True]


@pytest.mark.parametrize("use_mla,use_sparse", [(True, False), (False, True)])
def test_profile_flaggems_attention_rejects_mla_and_sparse(
    monkeypatch, use_mla, use_sparse
):
    import vllm_fl.patches.musa_flash_attn as flash_patch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
    monkeypatch.setattr(flash_patch, "prefer_flaggems_attention", lambda: True)
    selector = types.SimpleNamespace(use_mla=use_mla, use_sparse=use_sparse)
    with pytest.raises(RuntimeError, match="dense FlagGems attention"):
        platform.PlatformFL.get_attn_backend_cls(None, selector)


def test_profile_flaggems_attention_fails_closed_when_stack_is_missing(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as flash_patch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
    monkeypatch.setattr(flash_patch, "prefer_flaggems_attention", lambda: True)
    monkeypatch.setattr(
        flash_patch,
        "validate_flaggems_attention_stack",
        lambda: (_ for _ in ()).throw(RuntimeError("missing FlagTree 3.6")),
    )
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    with pytest.raises(RuntimeError, match="missing FlagTree 3.6"):
        platform.PlatformFL.get_attn_backend_cls(None, selector)


def _install_fake_flaggems_attention_stack(
    monkeypatch, *, marker: bool, warp_tle: bool, d128: bool = True
):
    def fa_varlen(*args, **kwargs):
        return None

    def kv_writer(*args, **kwargs):
        return None

    kv_writer.SUPPORTS_COMBINED_VIEW_STRIDES = marker
    common = types.ModuleType(
        "flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.common"
    )
    common.supports_warp_tle = lambda: warp_tle
    prefill = types.ModuleType(
        "flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.prefill"
    )
    prefill.SUPPORTS_D128_TLE_ATTENTION = d128
    kv_module = types.ModuleType("flaggems_vllm.ops.reshape_and_cache_flash")
    kv_module.reshape_and_cache_flash = kv_writer
    root = types.ModuleType("flaggems_vllm")
    root.__path__ = []
    root.flash_attn_varlen_func = fa_varlen
    for name, module in (
        ("flaggems_vllm", root),
        ("flaggems_vllm.ops", types.ModuleType("flaggems_vllm.ops")),
        ("flaggems_vllm.ops.reshape_and_cache_flash", kv_module),
        (
            "flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.common",
            common,
        ),
        (
            "flaggems_vllm.runtime.backend._mthreads.ops.flash_attention.prefill",
            prefill,
        ),
    ):
        module.__path__ = getattr(module, "__path__", [])
        monkeypatch.setitem(sys.modules, name, module)


def test_validate_flaggems_attention_stack_checks_capabilities(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as flash_patch

    _install_fake_flaggems_attention_stack(monkeypatch, marker=True, warp_tle=True)
    flash_patch.validate_flaggems_attention_stack()

    _install_fake_flaggems_attention_stack(monkeypatch, marker=False, warp_tle=True)
    with pytest.raises(RuntimeError, match="combined-view stride"):
        flash_patch.validate_flaggems_attention_stack()

    _install_fake_flaggems_attention_stack(monkeypatch, marker=True, warp_tle=False)
    with pytest.raises(RuntimeError, match="FlagTree 3.6"):
        flash_patch.validate_flaggems_attention_stack()

    _install_fake_flaggems_attention_stack(
        monkeypatch, marker=True, warp_tle=True, d128=False
    )
    with pytest.raises(RuntimeError, match="D=128 TLE attention"):
        flash_patch.validate_flaggems_attention_stack()


def test_explicit_attention_backend_is_not_replaced_by_dispatch(monkeypatch):
    import vllm_fl.platform as platform

    calls = []
    monkeypatch.setattr(platform, "_apply_musa_flash_attn_patch", lambda *a: None)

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


def test_cached_op_can_disable_post_execution_fallback(monkeypatch):
    import vllm_fl.dispatch as dispatch

    class _Manager:
        policy_epoch = 0

        def __init__(self):
            self.calls = 0

        def _resolve_impl(self, op_name):
            self.calls += 1
            return types.SimpleNamespace(
                impl_id="default.test",
                fn=lambda: (_ for _ in ()).throw(RuntimeError("kernel failed")),
            )

        def _record_first_use(self, op_name, impl):
            pass

        def call(self, op_name, *args, **kwargs):
            self.calls += 1
            return "fallback"

        def _mark_failed_impl(self, op_name, impl_id):
            pass

    manager = _Manager()
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)
    monkeypatch.setattr(dispatch, "get_policy_epoch", lambda: 0)
    monkeypatch.setattr(
        dispatch, "get_policy", lambda: types.SimpleNamespace(strict=False)
    )

    op = dispatch.CachedOp("mrope", allow_fallback=False)
    with pytest.raises(RuntimeError, match="kernel failed"):
        op()
    assert manager.calls == 1


@pytest.mark.parametrize("slow_path", ["fast_path_disabled", "io_dump"])
def test_cached_op_disables_fallback_on_slow_paths(monkeypatch, slow_path):
    import vllm_fl.dispatch as dispatch

    class _Manager:
        def __init__(self):
            self.calls = 0
            self.hook_calls = 0

        def _resolve_impl(self, op_name):
            return types.SimpleNamespace(
                impl_id="default.test",
                fn=lambda: (_ for _ in ()).throw(RuntimeError("kernel failed")),
            )

        def _record_first_use(self, op_name, impl):
            pass

        def call(self, op_name, *args, **kwargs):
            self.calls += 1
            return "fallback"

        def _call_with_hooks(self, op_name, fn, args, kwargs):
            self.hook_calls += 1
            return fn(*args, **kwargs)

    manager = _Manager()
    monkeypatch.setattr(dispatch, "get_default_manager", lambda: manager)
    monkeypatch.setattr(
        dispatch, "_OP_FAST_PATH_ENABLED", slow_path != "fast_path_disabled"
    )
    monkeypatch.setattr(dispatch, "is_dump_enabled", lambda: slow_path == "io_dump")

    op = dispatch.CachedOp("mrope", allow_fallback=False)
    with pytest.raises(RuntimeError, match="kernel failed"):
        op()
    assert manager.calls == 0
    assert manager.hook_calls == 1
