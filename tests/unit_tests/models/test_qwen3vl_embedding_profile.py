# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

import vllm
from vllm.config import CompilationMode, CUDAGraphMode

from vllm_fl.models import qwen3vl_embedding


def _config(*, profile=qwen3vl_embedding.PROFILE, backend="inductor"):
    hf = SimpleNamespace(
        model_type="qwen3_vl",
        architectures=["Qwen3VLForConditionalGeneration"],
        text_config=SimpleNamespace(hidden_size=4096),
        vision_config=SimpleNamespace(hidden_size=1152),
    )
    model = SimpleNamespace(
        hf_config=hf,
        dtype=torch.bfloat16,
        runner_type="pooling",
        quantization=None,
    )
    return SimpleNamespace(
        model_config=model,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
        additional_config={"flagos_profile": profile} if profile else {},
        compilation_config=SimpleNamespace(
            backend=backend,
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=None,
            inductor_compile_config={},
        ),
    )


@pytest.fixture
def platform():
    return SimpleNamespace(
        device_type="musa",
        vendor_name="mthreads",
        torch_device_fn=SimpleNamespace(get_device_name=lambda _: "MTT S5000"),
    )


@pytest.fixture(autouse=True)
def validated_runtime(monkeypatch):
    monkeypatch.setattr(vllm, "__version__", "0.28.0")
    monkeypatch.setattr(torch, "__version__", "2.11.0.post2+musa5.2.0")
    from vllm_fl.patches import musa_flash_attn

    monkeypatch.setattr(musa_flash_attn, "_profile_vendor_attention", False)
    monkeypatch.setattr(musa_flash_attn, "_profile_flaggems_attention", False)
    monkeypatch.setattr(musa_flash_attn, "_profile_flaggems_kvcache", False)
    monkeypatch.setattr(musa_flash_attn, "_vendor_kvcache_installed", False)
    monkeypatch.setattr(musa_flash_attn, "_vendor_kvcache_originals", [])


def test_profile_selects_validated_graph_defaults(platform):
    config = _config()

    assert qwen3vl_embedding.apply_platform_defaults(config, platform)
    assert config.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE
    assert config.compilation_config.inductor_compile_config["triton.max_tiles"] == 1
    from vllm_fl.patches import musa_flash_attn

    assert musa_flash_attn.prefer_flaggems_attention() is True
    assert musa_flash_attn.prefer_vendor_attention() is False
    assert musa_flash_attn._prefer_flaggems_kvcache() is True


def test_child_text_config_does_not_clear_active_profile_routes(platform):
    from vllm_fl.patches import musa_flash_attn

    assert qwen3vl_embedding.apply_platform_defaults(_config(), platform)
    child = _config()
    child.model_config.hf_config = SimpleNamespace(
        model_type="qwen3_vl_text",
        hidden_size=4096,
    )

    assert qwen3vl_embedding.apply_platform_defaults(child, platform) is False
    assert musa_flash_attn.prefer_flaggems_attention() is True
    assert musa_flash_attn.prefer_vendor_attention() is False
    assert musa_flash_attn._prefer_flaggems_kvcache() is True


def test_unrelated_config_clears_active_profile_routes(platform):
    from vllm_fl.patches import musa_flash_attn

    assert qwen3vl_embedding.apply_platform_defaults(_config(), platform)
    unrelated = _config(profile=None)
    unrelated.model_config.hf_config.model_type = "qwen3"
    unrelated.model_config.hf_config.architectures = ["Qwen3ForCausalLM"]

    assert qwen3vl_embedding.apply_platform_defaults(unrelated, platform) is False
    assert musa_flash_attn.prefer_flaggems_attention() is False
    assert musa_flash_attn.prefer_vendor_attention() is False
    assert musa_flash_attn._prefer_flaggems_kvcache() is False


def test_malformed_text_child_clears_active_profile_routes(platform):
    from vllm_fl.patches import musa_flash_attn

    assert qwen3vl_embedding.apply_platform_defaults(_config(), platform)
    child = _config()
    child.model_config.hf_config = SimpleNamespace(
        model_type="qwen3_vl_text",
        hidden_size=2048,
    )

    assert qwen3vl_embedding.apply_platform_defaults(child, platform) is False
    assert musa_flash_attn.prefer_vendor_attention() is False
    assert musa_flash_attn.prefer_flaggems_attention() is False
    assert musa_flash_attn._prefer_flaggems_kvcache() is False


@pytest.mark.parametrize(
    "change",
    ["profile", "dtype", "runner", "tp", "model", "device", "runtime"],
)
def test_profile_preserves_non_matching_configs(platform, change):
    config = _config()
    if change == "profile":
        config.additional_config = {}
    elif change == "dtype":
        config.model_config.dtype = torch.float16
    elif change == "runner":
        config.model_config.runner_type = "generate"
    elif change == "tp":
        config.parallel_config.tensor_parallel_size = 2
    elif change == "model":
        config.model_config.hf_config.text_config.hidden_size = 2048
    elif change == "device":
        platform.torch_device_fn.get_device_name = lambda _: "MTT S4000"
    elif change == "runtime":
        vllm.__version__ = "0.27.0"

    assert qwen3vl_embedding.apply_platform_defaults(config, platform) is False
    assert config.compilation_config.cudagraph_mode is None
    from vllm_fl.patches import musa_flash_attn

    assert musa_flash_attn.prefer_vendor_attention() is False
    assert musa_flash_attn.prefer_flaggems_attention() is False
    assert musa_flash_attn._prefer_flaggems_kvcache() is False


def test_profile_selects_inductor_even_after_platform_eager_policy(platform):
    config = _config(backend="eager")

    assert qwen3vl_embedding.apply_platform_defaults(config, platform)


@pytest.mark.parametrize(
    "torch_version, expected",
    [
        ("2.11.0.post2+musa5.2.0", True),
        ("2.11.1+musa5.2.1", True),
        ("2.12.0+musa5.2.0", False),
        ("2.11.0+musa4.3.5", False),
        ("unknown-build", False),
    ],
)
def test_profile_runtime_gate_tracks_the_validated_stack(
    monkeypatch, platform, torch_version, expected
):
    monkeypatch.setattr(torch, "__version__", torch_version)
    config = _config()

    assert qwen3vl_embedding.apply_platform_defaults(config, platform) is expected


def test_worker_profile_installs_only_matching_model_patches(monkeypatch, platform):
    calls = []
    from vllm_fl.patches import (
        musa_flash_attn,
        musa_mrope_dispatch,
        musa_unquantized_gemm,
    )

    monkeypatch.setattr(
        musa_flash_attn,
        "set_profile_flaggems_kvcache",
        lambda enabled: calls.append(("kvcache", enabled)),
    )
    monkeypatch.setattr(
        musa_flash_attn,
        "set_profile_vendor_attention",
        lambda enabled: calls.append(("vendor_attention", enabled)),
    )
    monkeypatch.setattr(
        musa_flash_attn,
        "set_profile_flaggems_attention",
        lambda enabled: calls.append(("flaggems_attention", enabled)),
    )
    monkeypatch.setattr(
        musa_mrope_dispatch,
        "apply_musa_mrope_dispatch_patch",
        lambda: calls.append(("mrope", None)) or True,
    )
    monkeypatch.setattr(
        musa_unquantized_gemm,
        "apply_musa_unquantized_gemm_patch",
        lambda: calls.append(("gemm", None)) or True,
    )

    assert qwen3vl_embedding.apply_worker_defaults(_config(), platform, 0)
    assert calls == [
        ("mrope", None),
        ("gemm", None),
        ("flaggems_attention", True),
        ("vendor_attention", False),
        ("kvcache", True),
    ]

    calls.clear()
    assert not qwen3vl_embedding.apply_worker_defaults(
        _config(profile=None), platform, 0
    )
    assert calls == [
        ("flaggems_attention", False),
        ("vendor_attention", False),
        ("kvcache", False),
    ]


def test_worker_profile_fails_when_mrope_patch_does_not_install(monkeypatch, platform):
    import vllm_fl.patches.musa_mrope_dispatch as mrope_patch
    from vllm_fl.patches import musa_flash_attn, musa_unquantized_gemm

    monkeypatch.setattr(
        musa_flash_attn, "set_profile_flaggems_kvcache", lambda enabled: None
    )
    monkeypatch.setattr(mrope_patch, "apply_musa_mrope_dispatch_patch", lambda: False)
    monkeypatch.setattr(
        musa_unquantized_gemm,
        "apply_musa_unquantized_gemm_patch",
        lambda: True,
    )

    with pytest.raises(RuntimeError, match="MRoPE dispatch patch"):
        qwen3vl_embedding.apply_worker_defaults(_config(), platform, 0)


def test_worker_profile_fails_when_gemm_patch_does_not_install(monkeypatch, platform):
    import vllm_fl.patches.musa_mrope_dispatch as mrope_patch
    import vllm_fl.patches.musa_unquantized_gemm as gemm_patch
    from vllm_fl.patches import musa_flash_attn

    calls = []
    monkeypatch.setattr(
        musa_flash_attn,
        "set_profile_flaggems_kvcache",
        lambda enabled: calls.append(("kvcache", enabled)),
    )
    monkeypatch.setattr(mrope_patch, "_installed", False)
    monkeypatch.setattr(mrope_patch, "apply_musa_mrope_dispatch_patch", lambda: True)
    monkeypatch.setattr(
        mrope_patch,
        "unapply_musa_mrope_dispatch_patch",
        lambda: calls.append(("mrope_unapply", None)) or True,
    )
    monkeypatch.setattr(gemm_patch, "apply_musa_unquantized_gemm_patch", lambda: False)

    with pytest.raises(RuntimeError, match="unquantized-GEMM"):
        qwen3vl_embedding.apply_worker_defaults(_config(), platform, 0)
    assert calls == [("mrope_unapply", None)]


def test_worker_profile_preserves_preexisting_mrope_patch_on_gemm_failure(
    monkeypatch, platform
):
    import vllm_fl.patches.musa_mrope_dispatch as mrope_patch
    import vllm_fl.patches.musa_unquantized_gemm as gemm_patch
    from vllm_fl.patches import musa_flash_attn

    calls = []
    monkeypatch.setattr(
        musa_flash_attn, "set_profile_flaggems_kvcache", lambda enabled: None
    )
    monkeypatch.setattr(mrope_patch, "_installed", True)
    monkeypatch.setattr(mrope_patch, "apply_musa_mrope_dispatch_patch", lambda: True)
    monkeypatch.setattr(
        mrope_patch,
        "unapply_musa_mrope_dispatch_patch",
        lambda: calls.append(("mrope_unapply", None)) or True,
    )
    monkeypatch.setattr(gemm_patch, "apply_musa_unquantized_gemm_patch", lambda: False)

    with pytest.raises(RuntimeError, match="unquantized-GEMM"):
        qwen3vl_embedding.apply_worker_defaults(_config(), platform, 0)
    assert calls == []


def test_worker_profile_rolls_back_mrope_when_gemm_patch_raises(monkeypatch, platform):
    import vllm_fl.patches.musa_mrope_dispatch as mrope_patch
    import vllm_fl.patches.musa_unquantized_gemm as gemm_patch
    from vllm_fl.patches import musa_flash_attn

    calls = []
    monkeypatch.setattr(
        musa_flash_attn, "set_profile_flaggems_kvcache", lambda enabled: None
    )
    monkeypatch.setattr(mrope_patch, "_installed", False)
    monkeypatch.setattr(mrope_patch, "apply_musa_mrope_dispatch_patch", lambda: True)
    monkeypatch.setattr(
        mrope_patch,
        "unapply_musa_mrope_dispatch_patch",
        lambda: calls.append(("mrope_unapply", None)) or True,
    )

    def fail_gemm():
        raise RuntimeError("injected GEMM failure")

    monkeypatch.setattr(gemm_patch, "apply_musa_unquantized_gemm_patch", fail_gemm)

    with pytest.raises(RuntimeError, match="injected GEMM failure"):
        qwen3vl_embedding.apply_worker_defaults(_config(), platform, 0)
    assert calls == [("mrope_unapply", None)]
