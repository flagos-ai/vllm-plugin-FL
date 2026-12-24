# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import vllm.platforms as platforms

from vllm_fl.quantization.w8a8 import moe as moe_adapter


def _install_with_fake_modules(monkeypatch, upstream_selector, upstream_builder):
    oracle = SimpleNamespace(
        Int8MoeBackend=SimpleNamespace(TRITON="triton"),
        select_int8_moe_backend=upstream_selector,
    )
    scheme = SimpleNamespace(
        select_int8_moe_backend=upstream_selector,
        make_int8_moe_quant_config=upstream_builder,
    )
    modules = {
        moe_adapter._ORACLE_MODULE: oracle,
        moe_adapter._SCHEME_MODULE: scheme,
    }
    monkeypatch.setattr(moe_adapter, "import_module", lambda name: modules[name])
    return oracle, scheme


def test_w8a8_moe_installer_preserves_upstream_config_builder(monkeypatch):
    def upstream_selector(*args, **kwargs):
        return "upstream"

    def upstream_builder(*args, **kwargs):
        return "upstream-config"

    oracle, scheme = _install_with_fake_modules(
        monkeypatch,
        upstream_selector,
        upstream_builder,
    )
    assert moe_adapter.install_fl_w8a8_moe_selector()
    assert oracle.select_int8_moe_backend is scheme.select_int8_moe_backend
    assert scheme.make_int8_moe_quant_config is upstream_builder


def test_w8a8_moe_selector_uses_fl_experts_on_non_nvidia_oot(monkeypatch):
    upstream_calls = []

    def upstream_selector(*args, **kwargs):
        upstream_calls.append((args, kwargs))
        return "upstream"

    oracle, _ = _install_with_fake_modules(
        monkeypatch,
        upstream_selector,
        lambda **kwargs: kwargs,
    )
    monkeypatch.setattr(
        type(platforms.current_platform),
        "is_out_of_tree",
        lambda self: True,
    )

    import vllm_fl.utils as fl_utils

    monkeypatch.setattr(fl_utils, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(fl_utils, "use_flaggems_op", lambda op_name: True)
    monkeypatch.setattr(
        type(platforms.current_platform),
        "is_cuda",
        lambda self: False,
    )
    moe_adapter.install_fl_w8a8_moe_selector()
    config = SimpleNamespace(
        is_lora_enabled=False,
        moe_parallel_config=SimpleNamespace(
            use_batched_activation_format=False,
        ),
    )

    backend, experts_cls = oracle.select_int8_moe_backend(
        config,
        weight_key=None,
        activation_key=None,
    )

    from vllm_fl.quantization.w8a8.moe_experts import FlagGemsW8A8Experts

    assert backend == "triton"
    assert experts_cls is FlagGemsW8A8Experts
    assert upstream_calls == []


def test_w8a8_moe_selector_uses_flaggems_on_nvidia(monkeypatch):
    upstream_calls = []

    def upstream_selector(*args, **kwargs):
        upstream_calls.append((args, kwargs))
        return "nvidia-native"

    oracle, _ = _install_with_fake_modules(
        monkeypatch,
        upstream_selector,
        lambda **kwargs: kwargs,
    )
    monkeypatch.setattr(
        type(platforms.current_platform),
        "is_out_of_tree",
        lambda self: False,
    )

    import vllm_fl.utils as fl_utils

    monkeypatch.setattr(fl_utils, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(
        type(platforms.current_platform),
        "is_cuda",
        lambda self: True,
    )
    monkeypatch.setattr(
        fl_utils,
        "use_flaggems_op",
        lambda op_name: True,
    )
    moe_adapter.install_fl_w8a8_moe_selector()
    config = SimpleNamespace(
        is_lora_enabled=False,
        moe_parallel_config=SimpleNamespace(
            use_batched_activation_format=False,
        ),
    )

    backend, experts_cls = oracle.select_int8_moe_backend(
        config,
        weight_key=None,
        activation_key=None,
    )

    from vllm_fl.quantization.w8a8.moe_experts import FlagGemsW8A8Experts

    assert backend == "triton"
    assert experts_cls is FlagGemsW8A8Experts
    assert upstream_calls == []


def test_w8a8_moe_selector_nvidia_policy_disable_uses_native_fallback(monkeypatch):
    upstream_calls = []

    def upstream_selector(*args, **kwargs):
        upstream_calls.append((args, kwargs))
        return "nvidia-native"

    oracle, _ = _install_with_fake_modules(
        monkeypatch,
        upstream_selector,
        lambda **kwargs: kwargs,
    )

    import vllm_fl.utils as fl_utils

    monkeypatch.setattr(
        type(platforms.current_platform),
        "is_cuda",
        lambda self: True,
    )
    monkeypatch.setattr(fl_utils, "is_oot_enabled", lambda: True)
    monkeypatch.setattr(fl_utils, "use_flaggems_op", lambda op_name: False)
    moe_adapter.install_fl_w8a8_moe_selector()
    config = SimpleNamespace(
        is_lora_enabled=False,
        moe_parallel_config=SimpleNamespace(
            use_batched_activation_format=False,
        ),
    )

    backend, experts_cls = oracle.select_int8_moe_backend(
        config,
        weight_key=None,
        activation_key=None,
    )

    from vllm_fl.quantization.w8a8.moe_experts import (
        VllmFunctionalW8A8Experts,
    )

    assert backend == "triton"
    assert experts_cls is VllmFunctionalW8A8Experts
    assert upstream_calls == []


def test_w8a8_moe_selector_nvidia_noncanonical_falls_back_without_flaggems(
    monkeypatch,
):
    upstream_calls = []

    def upstream_selector(*args, **kwargs):
        upstream_calls.append((args, kwargs))
        return "nvidia-native"

    oracle, _ = _install_with_fake_modules(
        monkeypatch,
        upstream_selector,
        lambda **kwargs: kwargs,
    )

    import vllm_fl.utils as fl_utils

    monkeypatch.setattr(
        type(platforms.current_platform),
        "is_cuda",
        lambda self: True,
    )
    monkeypatch.setattr(
        fl_utils,
        "use_flaggems_op",
        lambda op_name: (_ for _ in ()).throw(
            AssertionError("noncanonical W8A8 must not consult the FlagGems gate")
        ),
    )
    moe_adapter.install_fl_w8a8_moe_selector()
    config = SimpleNamespace()

    result = oracle.select_int8_moe_backend(
        config,
        weight_key="noncanonical",
        activation_key="noncanonical",
    )

    assert result == "nvidia-native"
    assert len(upstream_calls) == 1


def test_ascend_w8a8_selector_uses_dispatch_with_restricted_aten_ops(monkeypatch):
    import vllm_fl.utils as fl_utils
    from vllm_fl.quantization.w8a8.moe_experts import FlagGemsW8A8Experts

    oracle, _ = _install_with_fake_modules(
        monkeypatch, lambda *a, **kw: "upstream", lambda **kw: kw
    )
    monkeypatch.setattr(
        platforms,
        "current_platform",
        SimpleNamespace(
            device_type="npu", is_out_of_tree=lambda: True, is_cuda=lambda: False
        ),
    )
    monkeypatch.setattr(fl_utils, "use_flaggems_op", lambda name: name == "sigmoid")
    monkeypatch.setattr(fl_utils, "is_oot_enabled", lambda: True)
    moe_adapter.install_fl_w8a8_moe_selector()
    config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(use_batched_activation_format=False),
    )
    assert oracle.select_int8_moe_backend(config) == ("triton", FlagGemsW8A8Experts)
    monkeypatch.setattr(fl_utils, "is_oot_enabled", lambda: False)
    assert oracle.select_int8_moe_backend(config) == "upstream"
