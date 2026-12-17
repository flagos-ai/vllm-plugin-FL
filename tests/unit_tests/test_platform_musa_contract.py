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

"""MUSA runtime contract selection for the official vLLM 0.28 stack."""

from __future__ import annotations

import types

import pytest

from vllm_fl import platform as platform_fl


@pytest.fixture()
def musa_platform(monkeypatch):
    monkeypatch.setattr(platform_fl.PlatformFL, "device_type", "musa")
    return platform_fl.PlatformFL


def _install_vllm_musa(monkeypatch, wrapper_path):
    package = types.ModuleType("vllm_musa")
    platform_module = types.ModuleType("vllm_musa.platform")

    class MUSAPlatform:
        @staticmethod
        def get_static_graph_wrapper_cls():
            return wrapper_path

    platform_module.MUSAPlatform = MUSAPlatform
    package.platform = platform_module
    monkeypatch.setitem(__import__("sys").modules, "vllm_musa", package)
    monkeypatch.setitem(
        __import__("sys").modules, "vllm_musa.platform", platform_module
    )


def _hide_vllm_musa(monkeypatch):
    sys = __import__("sys")
    monkeypatch.setitem(sys.modules, "vllm_musa", None)
    monkeypatch.setitem(sys.modules, "vllm_musa.platform", None)


def test_native_musa_stack_uses_inductor_and_upstream_wrapper(
    monkeypatch, musa_platform
):
    _install_vllm_musa(monkeypatch, "vllm.compilation.cuda_graph.CUDAGraphWrapper")
    assert musa_platform.get_compile_backend() == "inductor"
    assert (
        musa_platform.get_static_graph_wrapper_cls()
        == "vllm.compilation.cuda_graph.CUDAGraphWrapper"
    )


def test_legacy_musa_stack_uses_eager_and_fl_wrapper(monkeypatch, musa_platform):
    _hide_vllm_musa(monkeypatch)
    assert musa_platform.get_compile_backend() == "eager"
    assert (
        musa_platform.get_static_graph_wrapper_cls()
        == "vllm_fl.dispatch.backends.vendor.musa.graph.MUSAGraphWrapper"
    )


def test_vendor_wrapper_without_upstream_contract_stays_legacy(
    monkeypatch, musa_platform
):
    _install_vllm_musa(monkeypatch, "vendor.attention.GraphWrapper")
    assert musa_platform.get_compile_backend() == "eager"
    assert (
        musa_platform.get_static_graph_wrapper_cls()
        == "vllm_fl.dispatch.backends.vendor.musa.graph.MUSAGraphWrapper"
    )


class _GraphMode:
    PIECEWISE = "piecewise"
    FULL_DECODE_ONLY = "full_decode_only"
    NONE = "none"

    def __init__(self, mode):
        self.mode = mode

    def has_full_cudagraphs(self):
        return self.mode == self.FULL_DECODE_ONLY

    def __eq__(self, other):
        return self.mode == other

    def __repr__(self):
        return f"GraphMode({self.mode!r})"


def _compilation_config(mode):
    return types.SimpleNamespace(
        inductor_compile_config={
            "combo_kernels": True,
            "benchmark_combo_kernel": True,
        },
        cudagraph_mode=mode,
    )


def test_native_stack_preserves_full_decode_and_combo_kernels(
    monkeypatch, musa_platform
):
    _install_vllm_musa(monkeypatch, "vllm.compilation.cuda_graph.CUDAGraphWrapper")
    mode = _GraphMode(_GraphMode.FULL_DECODE_ONLY)
    config = _compilation_config(mode)
    musa_platform._apply_musa_compile_defaults(config)
    musa_platform._apply_musa_graph_mode_defaults(config, _GraphMode)
    assert config.inductor_compile_config == {
        "combo_kernels": True,
        "benchmark_combo_kernel": True,
    }
    assert config.cudagraph_mode == _GraphMode.FULL_DECODE_ONLY


def test_legacy_stack_disables_combo_and_downgrades_full(monkeypatch, musa_platform):
    _hide_vllm_musa(monkeypatch)
    mode = _GraphMode(_GraphMode.FULL_DECODE_ONLY)
    config = _compilation_config(mode)
    musa_platform._apply_musa_compile_defaults(config)
    musa_platform._apply_musa_graph_mode_defaults(config, _GraphMode)
    assert config.inductor_compile_config == {
        "combo_kernels": False,
        "benchmark_combo_kernel": False,
    }
    assert config.cudagraph_mode == _GraphMode.PIECEWISE


def test_legacy_stack_leaves_piecewise_mode_unchanged(monkeypatch, musa_platform):
    _hide_vllm_musa(monkeypatch)
    mode = _GraphMode(_GraphMode.PIECEWISE)
    config = _compilation_config(mode)
    musa_platform._apply_musa_graph_mode_defaults(config, _GraphMode)
    assert config.cudagraph_mode == _GraphMode.PIECEWISE


def test_non_musa_platform_keeps_config_unchanged(monkeypatch):
    _hide_vllm_musa(monkeypatch)
    monkeypatch.setattr(platform_fl.PlatformFL, "device_type", "cuda")
    mode = _GraphMode(_GraphMode.FULL_DECODE_ONLY)
    config = _compilation_config(mode)
    platform_fl.PlatformFL._apply_musa_compile_defaults(config)
    platform_fl.PlatformFL._apply_musa_graph_mode_defaults(config, _GraphMode)
    assert config.inductor_compile_config == {
        "combo_kernels": True,
        "benchmark_combo_kernel": True,
    }
    assert config.cudagraph_mode == _GraphMode.FULL_DECODE_ONLY


class _SelectedBackend:
    def __init__(self, path, name="FLASH_ATTN"):
        self.name = name
        self.path = path

    def get_path(self):
        return self.path


def test_flash_attn_selection_installs_musa_patch(monkeypatch, musa_platform):
    patched = {"called": 0}
    monkeypatch.setattr(
        platform_fl,
        "_apply_musa_flash_attn_patch",
        lambda *args: patched.__setitem__("called", patched["called"] + 1),
    )
    backend = _SelectedBackend(
        "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
    )
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    result = musa_platform.get_attn_backend_cls(backend, selector)
    assert result == backend.path
    assert patched["called"] == 1


def test_non_flash_attn_selection_skips_musa_patch(monkeypatch, musa_platform):
    import importlib

    calls = {"fa": 0, "paged": 0}
    fa_patch = importlib.import_module("vllm_fl.patches.musa_flash_attn")
    paged_patch = importlib.import_module("vllm_fl.patches.musa_paged_cross_attention")
    monkeypatch.setattr(
        fa_patch,
        "apply_musa_flash_attn_patch",
        lambda: calls.__setitem__("fa", calls["fa"] + 1) or True,
    )
    monkeypatch.setattr(
        paged_patch,
        "apply_musa_paged_cross_attention_patch",
        lambda: calls.__setitem__("paged", calls["paged"] + 1),
    )
    backend = _SelectedBackend(
        "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend",
        name="TRITON_ATTN",
    )
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    result = musa_platform.get_attn_backend_cls(backend, selector)
    assert result == backend.path
    assert calls == {"fa": 0, "paged": 0}


class _BlockSizeBackend:
    def __init__(self, supports_64=True):
        self.supports_64 = supports_64

    def supports_block_size(self, block_size):
        return block_size == 64 and self.supports_64

    def get_name(self):
        return "FLASH_ATTN"


def _block_size_config(*, block_size=16, user_specified=False, is_hybrid=False):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(is_hybrid=is_hybrid),
        cache_config=types.SimpleNamespace(
            block_size=block_size,
            user_specified_block_size=user_specified,
        ),
    )


def test_native_musa_block_size_matches_native_64(monkeypatch, musa_platform):
    monkeypatch.setattr(platform_fl, "musa_uses_native_graph_stack", lambda: True)
    monkeypatch.setattr(
        platform_fl.Platform,
        "update_block_size_for_backend",
        classmethod(lambda cls, vllm_config: None),
    )
    monkeypatch.setattr(
        musa_platform,
        "_find_non_ssm_backend",
        classmethod(lambda cls, vllm_config: _BlockSizeBackend()),
    )
    config = _block_size_config()

    musa_platform.update_block_size_for_backend(config)

    assert config.cache_config.block_size == 64


@pytest.mark.parametrize(
    "native_stack,user_specified,is_hybrid,supports_64,expected",
    [
        (False, False, False, True, 16),
        (True, True, False, True, 16),
        (True, False, True, True, 16),
        (True, False, False, False, 16),
    ],
)
def test_musa_block_size_override_is_scoped(
    monkeypatch,
    musa_platform,
    native_stack,
    user_specified,
    is_hybrid,
    supports_64,
    expected,
):
    monkeypatch.setattr(
        platform_fl, "musa_uses_native_graph_stack", lambda: native_stack
    )
    monkeypatch.setattr(
        platform_fl.Platform,
        "update_block_size_for_backend",
        classmethod(lambda cls, vllm_config: None),
    )
    monkeypatch.setattr(
        musa_platform,
        "_find_non_ssm_backend",
        classmethod(
            lambda cls, vllm_config: _BlockSizeBackend(supports_64=supports_64)
        ),
    )
    config = _block_size_config(
        user_specified=user_specified,
        is_hybrid=is_hybrid,
    )

    musa_platform.update_block_size_for_backend(config)

    assert config.cache_config.block_size == expected
