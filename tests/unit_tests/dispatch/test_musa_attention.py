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

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.v1.attention.backends.registry import (
    AttentionBackendEnum as Backend,
    register_backend,
)
from vllm.v1.attention.selector import AttentionSelectorConfig

from vllm_fl import dispatch
from vllm_fl.dispatch.backends.vendor.musa import musa
from vllm_fl.dispatch.ops import attention_selector
from vllm_fl.platform import PlatformFL


@pytest.fixture
def config(monkeypatch):
    def call(name, *, use_mla, use_sparse):
        assert name == "attention_backend"
        return musa.MusaBackend().attention_backend(use_mla, use_sparse)

    monkeypatch.setattr(dispatch, "call_op", call)
    monkeypatch.setattr("vllm_fl.activation.get_active_plan", lambda: None)
    monkeypatch.setattr(
        torch,
        "musa",
        SimpleNamespace(get_device_capability=lambda: (3, 1)),
        raising=False,
    )
    return AttentionSelectorConfig(128, torch.bfloat16, "auto", 64)


@pytest.mark.parametrize("selected", [None, Backend.FLASH_ATTN])
def test_validated_flash_attention(monkeypatch, config, selected):
    class Flash:
        validate_configuration = Mock(return_value=[])

    monkeypatch.setattr(musa, "_load_flash_backend", lambda: Flash)
    path = PlatformFL.get_attn_backend_cls(selected, config)
    assert path == f"{Flash.__module__}.{Flash.__qualname__}"
    Flash.validate_configuration.assert_called_once_with(
        device_capability=(3, 1), **config._asdict()
    )
    assert attention_selector.get() is None
    assert musa.MusaBackend().attention_backend() == Backend.TRITON_ATTN.get_path()


@pytest.mark.parametrize("error", [ImportError, OSError, TypeError, RuntimeError])
def test_optional_dependency_failure(monkeypatch, config, error):
    monkeypatch.setattr(musa, "_load_flash_backend", Mock(side_effect=error))
    assert (
        PlatformFL.get_attn_backend_cls(None, config) == Backend.TRITON_ATTN.get_path()
    )


def test_invalid_block_size(monkeypatch, config):
    backend = Mock()
    backend.validate_configuration.return_value = ["block_size not supported"]
    monkeypatch.setattr(musa, "_load_flash_backend", lambda: backend)
    path = PlatformFL.get_attn_backend_cls(None, config._replace(block_size=16))
    assert path == Backend.TRITON_ATTN.get_path()
    assert backend.validate_configuration.call_args.kwargs["block_size"] == 16


def test_no_probe_for_triton_mla_or_sparse(monkeypatch, config):
    probe = Mock(side_effect=AssertionError)
    monkeypatch.setattr(musa, "_load_flash_backend", probe)
    select = PlatformFL.get_attn_backend_cls
    assert select(Backend.TRITON_ATTN, config) == Backend.TRITON_ATTN.get_path()
    assert select(None, config._replace(use_mla=True)) == Backend.TRITON_MLA.get_path()
    with pytest.raises(ValueError, match="requires use_mla"):
        select(None, config._replace(use_sparse=True))
    assert attention_selector.get() is None
    probe.assert_not_called()


def test_other_provider_keeps_dispatch_result(monkeypatch, config):
    provider = Mock(return_value="other.Backend")
    monkeypatch.setattr(dispatch, "call_op", provider)
    assert PlatformFL.get_attn_backend_cls(None, config) == "other.Backend"
    provider.assert_called_once_with(
        "attention_backend", use_mla=False, use_sparse=False
    )


def test_unavailable_kernel_preserves_registry(monkeypatch, config):
    flash = Backend.FLASH_ATTN
    before = flash.get_path(), flash.is_overridden()

    def unavailable():
        register_backend(flash, class_path="vendor.Flash")
        return False

    monkeypatch.setitem(
        sys.modules,
        "vllm_musa.v1.attention.backends.flash_attn",
        SimpleNamespace(
            MUSAFlashAttentionBackend=object,
            is_flash_attn_varlen_func_available=unavailable,
        ),
    )
    assert (
        PlatformFL.get_attn_backend_cls(None, config) == Backend.TRITON_ATTN.get_path()
    )
    assert (flash.get_path(), flash.is_overridden()) == before
