# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from vllm_fl.models import qwen3_reranker


def _config(
    *,
    model_type="qwen3",
    architecture="Qwen3ForSequenceClassification",
    dtype=torch.bfloat16,
    runner="pooling",
    tp=1,
    hidden=4096,
    head_dim=128,
    is_reranker=True,
):
    hf = SimpleNamespace(
        model_type=model_type,
        architectures=[architecture],
        hidden_size=hidden,
        head_dim=head_dim,
        num_attention_heads=hidden // head_dim if head_dim else 0,
        is_original_qwen3_reranker=is_reranker,
    )
    model = SimpleNamespace(
        hf_config=hf,
        dtype=dtype,
        runner_type=runner,
        quantization=None,
    )
    return SimpleNamespace(
        model_config=model,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(inductor_compile_config={}),
    )


@pytest.fixture
def platform():
    return SimpleNamespace(
        device_type="musa",
        vendor_name="mthreads",
        _use_upstream_musa_graph_runtime=True,
        torch_device_fn=SimpleNamespace(get_device_name=lambda _: "MTT S5000"),
    )


@pytest.fixture(autouse=True)
def reset_native_rmsnorm():
    from vllm_fl.ops import layernorm

    layernorm.set_native_rmsnorm_hidden_sizes(())
    yield
    layernorm.set_native_rmsnorm_hidden_sizes(())


def test_profile_restores_native_combo_kernel_shape(platform):
    config = _config()
    options = config.compilation_config.inductor_compile_config
    options.update(combo_kernels=False, benchmark_combo_kernel=False)

    assert qwen3_reranker.apply_compilation_overrides(config, platform) is True
    assert options["combo_kernels"] is True
    assert options["benchmark_combo_kernel"] is False


@pytest.mark.parametrize(
    "change",
    [
        "device",
        "runtime",
        "model_type",
        "architecture",
        "reranker",
        "hidden",
        "head_dim",
        "dtype",
        "runner",
        "tp",
    ],
)
def test_profile_rejects_non_matching_configs(platform, change):
    kwargs = {}
    if change == "device":
        platform.torch_device_fn.get_device_name = lambda _: "MTT S4000"
    elif change == "runtime":
        platform._use_upstream_musa_graph_runtime = False
    elif change == "model_type":
        kwargs["model_type"] = "qwen2"
    elif change == "architecture":
        kwargs["architecture"] = "Qwen3ForCausalLM"
    elif change == "reranker":
        kwargs["is_reranker"] = False
    elif change == "hidden":
        kwargs["hidden"] = 2048
    elif change == "head_dim":
        kwargs["head_dim"] = 64
    elif change == "dtype":
        kwargs["dtype"] = torch.float16
    elif change == "runner":
        kwargs["runner"] = "generate"
    elif change == "tp":
        kwargs["tp"] = 2

    config = _config(**kwargs)
    options = config.compilation_config.inductor_compile_config
    options.update(combo_kernels=False, benchmark_combo_kernel=False)

    assert qwen3_reranker.apply_compilation_overrides(config, platform) is False
    assert options == {"combo_kernels": False, "benchmark_combo_kernel": False}


def test_worker_defaults_set_and_clear_native_rmsnorm(monkeypatch, platform):
    calls = []
    from vllm_fl.ops import layernorm

    monkeypatch.setattr(
        layernorm,
        "set_native_rmsnorm_hidden_sizes",
        lambda sizes: calls.append(tuple(sizes)),
    )

    assert qwen3_reranker.apply_worker_defaults(_config(), platform, 0) is True
    assert calls == [(128,)]

    calls.clear()
    config = _config(architecture="Qwen3ForCausalLM", is_reranker=False)
    assert qwen3_reranker.apply_worker_defaults(config, platform, 0) is False
    assert calls == [()]


def test_ir_priority_profile_only_matches_reranker(platform):
    assert qwen3_reranker.supports_ir_priority_profile(_config(), platform) is True
    assert qwen3_reranker.supports_ir_priority_profile(_config(tp=2), platform) is False
