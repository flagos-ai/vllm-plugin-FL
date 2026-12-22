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

"""MUSA runtime contract selection and vendor-hook delegation."""

from __future__ import annotations

import sys
import types

import pytest
import torch

from vllm_fl import platform as platform_fl


@pytest.fixture()
def musa_platform(monkeypatch):
    monkeypatch.setattr(platform_fl.PlatformFL, "device_type", "musa")
    monkeypatch.setattr(platform_fl.PlatformFL, "vendor_name", "mthreads")
    return platform_fl.PlatformFL


def _install_fake_vllm_musa(monkeypatch, *, apply_defaults=None, register=None):
    parent = types.ModuleType("vllm_musa")
    platform_mod = types.ModuleType("vllm_musa.platform")

    class _FakeMUSAPlatform:
        @staticmethod
        def apply_config_platform_defaults(vllm_config):
            if apply_defaults is not None:
                apply_defaults(vllm_config)

    platform_mod.MUSAPlatform = _FakeMUSAPlatform
    platform_mod.register_attention_backends = register or (lambda: None)
    parent.platform = platform_mod
    monkeypatch.setitem(sys.modules, "vllm_musa", parent)
    monkeypatch.setitem(sys.modules, "vllm_musa.platform", platform_mod)


@pytest.mark.parametrize(
    "version,backend,wrapper",
    [
        (
            "2.9.0+musa4.3.5",
            "eager",
            "vllm_fl.dispatch.backends.vendor.musa.graph.MUSAGraphWrapper",
        ),
        (
            "2.11.0.post2+musa5.2.0",
            "inductor",
            "vllm.compilation.cuda_graph.CUDAGraphWrapper",
        ),
        (
            "unknown-build",
            "eager",
            "vllm_fl.dispatch.backends.vendor.musa.graph.MUSAGraphWrapper",
        ),
    ],
)
def test_musa_contract_selects_backend_and_graph_wrapper(
    monkeypatch, musa_platform, version, backend, wrapper
):
    monkeypatch.setattr(platform_fl.torch, "__version__", version)
    monkeypatch.setattr(
        musa_platform,
        "_use_upstream_musa_graph_runtime",
        version.startswith("2.11."),
        raising=False,
    )
    assert musa_platform.get_compile_backend() == backend
    assert musa_platform.get_static_graph_wrapper_cls() == wrapper


def test_musa_graph_runtime_checks_concrete_apis(monkeypatch):
    monkeypatch.setattr(platform_fl, "_torch_runtime_at_least", lambda _maj, _min: True)
    monkeypatch.setattr(platform_fl.torch, "compile", lambda fn: fn, raising=False)
    monkeypatch.setattr(
        platform_fl.torch,
        "musa",
        types.SimpleNamespace(graph=lambda: None, MUSAGraph=object),
        raising=False,
    )
    assert platform_fl._supports_musa_inductor_graph_runtime()

    monkeypatch.delattr(platform_fl.torch, "musa", raising=False)
    assert not platform_fl._supports_musa_inductor_graph_runtime()


def test_musa_platform_defaults_delegate_to_vendor(monkeypatch, musa_platform):
    calls = []
    _install_fake_vllm_musa(monkeypatch, apply_defaults=calls.append)
    config = object()

    musa_platform.apply_config_platform_defaults(config)

    assert calls == [config]


def test_metax_defaults_do_not_call_musa_helper(monkeypatch):
    monkeypatch.setattr(platform_fl.PlatformFL, "device_type", "cuda")
    monkeypatch.setattr(platform_fl.PlatformFL, "vendor_name", "metax")
    calls = []
    monkeypatch.setattr(
        platform_fl.PlatformFL,
        "_apply_musa_config_defaults",
        classmethod(lambda cls, cfg: calls.append("musa")),
    )
    monkeypatch.setattr(
        platform_fl.PlatformFL,
        "_apply_metax_config_defaults",
        classmethod(lambda cls, cfg: calls.append("metax")),
    )

    platform_fl.PlatformFL.apply_config_platform_defaults(object())

    assert calls == ["metax"]


def test_musa_explicit_attention_uses_vendor_backend_and_routes_kvcache(
    monkeypatch, musa_platform
):
    _install_fake_vllm_musa(monkeypatch)
    backend_path = (
        "vllm_musa.v1.attention.backends.flash_attn.MUSAFlashAttentionBackend"
    )

    class _SelectedBackend:
        def get_path(self):
            return backend_path

    routed = []
    monkeypatch.setattr(
        "vllm_fl.patches.musa_kvcache.apply_musa_kvcache_patch",
        lambda: routed.append(True) or True,
    )
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)

    result = musa_platform.get_attn_backend_cls(_SelectedBackend(), selector, 32)

    assert result == backend_path
    assert routed == [True]


def test_non_musa_explicit_attention_keeps_dispatch(monkeypatch):
    monkeypatch.setattr(platform_fl.PlatformFL, "device_type", "cuda")
    monkeypatch.setattr(platform_fl.PlatformFL, "vendor_name", "nvidia")
    sentinel = "dispatch.attention.Backend"
    calls = []

    def _call_op(op_name, *, use_mla, use_sparse):
        calls.append((op_name, use_mla, use_sparse))
        return sentinel

    monkeypatch.setattr("vllm_fl.dispatch.call_op", _call_op)
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    result = platform_fl.PlatformFL.get_attn_backend_cls(object(), selector, 32)

    assert result == sentinel
    assert calls == [("attention_backend", False, False)]


def test_musa_non_vendor_explicit_attention_keeps_dispatch(monkeypatch, musa_platform):
    _install_fake_vllm_musa(monkeypatch)
    sentinel = "dispatch.attention.Backend"
    calls = []

    class _SelectedBackend:
        def get_path(self):
            return "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"

    def _call_op(op_name, *, use_mla, use_sparse):
        calls.append((op_name, use_mla, use_sparse))
        return sentinel

    monkeypatch.setattr("vllm_fl.dispatch.call_op", _call_op)
    selector = types.SimpleNamespace(use_mla=False, use_sparse=False)
    result = musa_platform.get_attn_backend_cls(_SelectedBackend(), selector, 32)

    assert result == sentinel
    assert calls == [("attention_backend", False, False)]


def test_musa_ir_priority_native_only_for_reranker_profile(monkeypatch):
    from vllm.config.compilation import CompilationMode

    def _config(*, architecture="Qwen3ForSequenceClassification", is_reranker=True):
        hf = types.SimpleNamespace(
            model_type="qwen3",
            architectures=[architecture],
            hidden_size=4096,
            head_dim=128,
            num_attention_heads=32,
            is_original_qwen3_reranker=is_reranker,
        )
        model = types.SimpleNamespace(
            hf_config=hf,
            dtype=torch.bfloat16,
            runner_type="pooling",
            quantization=None,
        )
        return types.SimpleNamespace(
            model_config=model,
            parallel_config=types.SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
            ),
            compilation_config=types.SimpleNamespace(
                backend="eager", mode=CompilationMode.VLLM_COMPILE
            ),
        )

    monkeypatch.setattr(platform_fl.PlatformFL, "device_type", "musa")
    monkeypatch.setattr(platform_fl.PlatformFL, "vendor_name", "mthreads")
    monkeypatch.setattr(
        platform_fl.PlatformFL, "_use_upstream_musa_graph_runtime", True
    )
    monkeypatch.setattr(
        platform_fl.PlatformFL,
        "torch_device_fn",
        types.SimpleNamespace(get_device_name=lambda _: "MTT S5000"),
    )

    musa_cfg = platform_fl.PlatformFL.get_default_ir_op_priority(_config())
    assert musa_cfg.gated_qkv_rms_norm_rope == ["native"]

    other_cfg = platform_fl.PlatformFL.get_default_ir_op_priority(
        _config(architecture="Qwen3ForCausalLM", is_reranker=False)
    )
    assert other_cfg.gated_qkv_rms_norm_rope == ["vllm_c", "native"]

    monkeypatch.setattr(platform_fl.PlatformFL, "device_type", "cuda")
    cuda_cfg = platform_fl.PlatformFL.get_default_ir_op_priority(_config())
    assert cuda_cfg.gated_qkv_rms_norm_rope == ["vllm_c", "native"]
