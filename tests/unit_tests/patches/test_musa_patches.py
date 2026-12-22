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


@pytest.fixture(autouse=True)
def reset_flash_attn_patch_state(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as patch
    from vllm_fl.patches import musa_mrope_cache

    monkeypatch.setattr(patch, "_installed", False)
    monkeypatch.setattr(patch, "_installed_kvcache_route", None)
    monkeypatch.setattr(patch, "_fa_utils_patch_state", [])
    monkeypatch.setattr(musa_mrope_cache, "_installed", False)
    monkeypatch.setattr(musa_mrope_cache, "_registration_state", None)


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
    patch.set_profile_flaggems_kvcache(True)
    assert patch._prefer_flaggems_kvcache() is True

    patch.set_profile_flaggems_kvcache(False)
    assert patch._prefer_flaggems_kvcache() is False


def _install_module_chain(monkeypatch, name, module):
    parts = name.split(".")
    for index in range(1, len(parts)):
        parent_name = ".".join(parts[:index])
        if parent_name not in sys.modules:
            parent = types.ModuleType(parent_name)
            parent.__path__ = []
            monkeypatch.setitem(sys.modules, parent_name, parent)
    monkeypatch.setitem(sys.modules, name, module)


def test_mrope_cache_patch_skips_non_musa(monkeypatch):
    import vllm_fl.patches.musa_mrope_cache as patch

    monkeypatch.setattr(patch, "_musa", lambda: False)
    assert patch.apply_musa_mrope_cache_patch() is False
    assert patch._installed is False


def test_mrope_cache_patch_rejects_missing_cache_builder(monkeypatch):
    import vllm.model_executor.layers.rotary_embedding.mrope as mrope_module

    import vllm_fl.patches.musa_mrope_cache as patch

    class MissingCacheMRotaryEmbedding:
        pass

    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(mrope_module, "MRotaryEmbedding", MissingCacheMRotaryEmbedding)

    assert patch.apply_musa_mrope_cache_patch() is False
    assert patch._installed is False


def test_mrope_cache_patch_wraps_and_restores(monkeypatch):
    import vllm.model_executor.layers.rotary_embedding.mrope as mrope_module

    import vllm_fl.ops.rotary_embedding as rotary_mod
    import vllm_fl.patches.musa_mrope_cache as patch

    class FakeMRotaryEmbedding:
        def _compute_cos_sin_cache(self):
            return "original"

    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(mrope_module, "MRotaryEmbedding", FakeMRotaryEmbedding)
    monkeypatch.setattr(
        rotary_mod,
        "compute_rope_cache_on_host",
        lambda compute: ("host", compute()),
    )

    original_cache = FakeMRotaryEmbedding._compute_cos_sin_cache
    assert patch.apply_musa_mrope_cache_patch() is True
    assert patch._installed is True
    assert getattr(
        FakeMRotaryEmbedding._compute_cos_sin_cache,
        "_vllm_fl_mrope_cpu_cache",
        False,
    )
    assert FakeMRotaryEmbedding()._compute_cos_sin_cache() == ("host", "original")

    wrapped_cache = FakeMRotaryEmbedding._compute_cos_sin_cache
    assert patch.apply_musa_mrope_cache_patch() is True
    assert FakeMRotaryEmbedding._compute_cos_sin_cache is wrapped_cache

    assert patch.unapply_musa_mrope_cache_patch() is True
    assert FakeMRotaryEmbedding._compute_cos_sin_cache is original_cache
    assert patch._installed is False
    assert patch.unapply_musa_mrope_cache_patch() is False


def test_mrope_cache_patch_rolls_back_on_assign_failure(monkeypatch):
    import vllm.model_executor.layers.rotary_embedding.mrope as mrope_module
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding

    import vllm_fl.patches.musa_mrope_cache as patch

    class _FailOnCacheAssign(type):
        def __setattr__(cls, name, value):
            if name == "_compute_cos_sin_cache":
                raise RuntimeError("injected cache failure")
            return super().__setattr__(name, value)

    class FailingMRotaryEmbedding(MRotaryEmbedding, metaclass=_FailOnCacheAssign):
        pass

    original_cache = FailingMRotaryEmbedding._compute_cos_sin_cache
    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(mrope_module, "MRotaryEmbedding", FailingMRotaryEmbedding)

    assert patch.apply_musa_mrope_cache_patch() is False
    assert FailingMRotaryEmbedding._compute_cos_sin_cache is original_cache
    assert patch._installed is False
    assert patch._registration_state is None


def test_mrope_cache_patch_preserves_external_wrapper(monkeypatch):
    import vllm.model_executor.layers.rotary_embedding.mrope as mrope_module

    import vllm_fl.ops.rotary_embedding as rotary_mod
    import vllm_fl.patches.musa_mrope_cache as patch

    class FakeMRotaryEmbedding:
        def _compute_cos_sin_cache(self):
            return "original"

    monkeypatch.setattr(patch, "_musa", lambda: True)
    monkeypatch.setattr(mrope_module, "MRotaryEmbedding", FakeMRotaryEmbedding)
    monkeypatch.setattr(
        rotary_mod,
        "compute_rope_cache_on_host",
        lambda compute: ("host", compute()),
    )

    assert patch.apply_musa_mrope_cache_patch() is True
    external = lambda self: "external"
    monkeypatch.setattr(FakeMRotaryEmbedding, "_compute_cos_sin_cache", external)

    assert patch.unapply_musa_mrope_cache_patch() is False
    assert FakeMRotaryEmbedding._compute_cos_sin_cache is external
    assert patch._installed is True
    assert patch.apply_musa_mrope_cache_patch() is False
    assert FakeMRotaryEmbedding._compute_cos_sin_cache is external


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


def test_non_profile_flash_attn_keeps_the_standard_route(monkeypatch):
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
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


def test_profile_flaggems_attention_rejects_other_explicit_backend(monkeypatch):
    import vllm_fl.patches.musa_flash_attn as flash_patch
    import vllm_fl.platform as platform

    monkeypatch.setattr(platform.PlatformFL, "device_type", "musa")
    monkeypatch.setattr(flash_patch, "prefer_flaggems_attention", lambda: True)
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    with pytest.raises(RuntimeError, match="explicit backend 'TRITON_ATTN'"):
        platform.PlatformFL.get_attn_backend_cls(
            _SelectedBackend("TRITON_ATTN"), selector
        )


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
