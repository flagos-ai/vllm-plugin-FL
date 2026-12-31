# Copyright (c) 2026 BAAI. All rights reserved.

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "vllm_fl/dispatch/backends/vendor/metax/impl/attention/utils/fa_utils.py"
)


@pytest.fixture
def metax_fa_utils(monkeypatch):
    module_name = (
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils.fa_utils"
    )
    package_names = [
        "vllm_fl",
        "vllm_fl.dispatch",
        "vllm_fl.dispatch.backends",
        "vllm_fl.dispatch.backends.vendor",
        "vllm_fl.dispatch.backends.vendor.metax",
        "vllm_fl.dispatch.backends.vendor.metax.impl",
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention",
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils",
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops",
        "vllm",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.fa_utils",
        "vllm.platforms",
    ]
    for name in package_names:
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)

    sys.modules[
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.utils"
    ].__path__ = [str(MODULE_PATH.parent)]
    sys.modules[
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops"
    ].__path__ = [str(MODULE_PATH.parents[1] / "ops")]
    sys.modules["vllm.v1.attention.backends.fa_utils"].logger = SimpleNamespace(
        info_once=lambda *args, **kwargs: None
    )
    sys.modules["vllm.platforms"].current_platform = SimpleNamespace(
        is_out_of_tree=lambda: False
    )

    spec = importlib.util.spec_from_file_location(module_name, MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def _assert_same_call(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        if isinstance(want, torch.Tensor):
            assert got is want
        else:
            assert got == want


def test_reshape_and_cache_flash_uses_native_or_flag_gems_fallback(
    monkeypatch, metax_fa_utils
):
    module = metax_fa_utils
    native_calls = []
    fallback_calls = []

    def native_impl(*args):
        native_calls.append(args)

    def fallback_impl(*args):
        fallback_calls.append(args)

    module.ops = SimpleNamespace(reshape_and_cache_flash=native_impl)
    key = torch.empty((2, 1, 4))
    value = torch.empty((2, 1, 4))
    key_cache = torch.empty((1, 2, 1, 4))
    value_cache = torch.empty((1, 2, 1, 4))
    args = (
        key,
        value,
        key_cache,
        value_cache,
        torch.tensor([0, 1], dtype=torch.long),
        "auto",
        torch.tensor(1.0),
        torch.tensor(1.0),
    )

    monkeypatch.setattr(
        module,
        "has_cuda_or_composite_kernel",
        lambda name: name == "_C_cache_ops::reshape_and_cache_flash",
    )
    module.reshape_and_cache_flash(*args)
    assert len(native_calls) == 1
    assert not fallback_calls
    _assert_same_call(native_calls[0], args)

    module._flaggems_cache_state.update(eligible=None, writer=None)
    monkeypatch.setattr(module, "has_cuda_or_composite_kernel", lambda _name: False)
    monkeypatch.setattr(module, "version", lambda _package: "0.3.0.dev1")
    bridge = SimpleNamespace(reshape_and_cache_flash=fallback_impl)
    monkeypatch.setattr(
        module.importlib,
        "import_module",
        lambda name: bridge if name == "flaggems_vllm" else None,
    )

    module.reshape_and_cache_flash(*args)
    assert len(native_calls) == 1
    assert len(fallback_calls) == 1
    _assert_same_call(fallback_calls[0], args)
