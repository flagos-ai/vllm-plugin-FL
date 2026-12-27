# Copyright (c) 2026 BAAI. All rights reserved.
"""Tests for the LPU kernel_warmup guard (CUDA-only capability-gated warmups)."""

from __future__ import annotations

import types

import pytest

from vllm_fl.dispatch.backends.vendor.evas.patches import (
    kernel_warmup_guard as guard,
)


@pytest.fixture()
def kw():
    """Import the upstream warmup module and restore the guarded names after."""
    import vllm.model_executor.warmup.kernel_warmup as module

    saved = {
        name: getattr(module, name, None)
        for name in guard._GATED_NAMES + guard._DEVICE_GATED_NAMES
    }
    missing = [name for name, value in saved.items() if value is None]
    if missing:
        pytest.skip(f"upstream kernel_warmup lacks {missing}")

    missing_flag = object()
    saved_flag = getattr(module, guard._PATCH_FLAG, missing_flag)
    yield module

    for name, value in saved.items():
        setattr(module, name, value)
    if saved_flag is missing_flag:
        if hasattr(module, guard._PATCH_FLAG):
            delattr(module, guard._PATCH_FLAG)
    else:
        setattr(module, guard._PATCH_FLAG, saved_flag)


class _FakePlatform:
    """Reports SM90 like the LPU platform does; never CUDA-alike by itself."""

    @classmethod
    def has_device_capability(cls, capability, device_id=0):
        return int(capability) == 90

    @classmethod
    def is_device_capability_family(cls, capability, device_id=0):
        return False

    @classmethod
    def is_cuda(cls):
        return True

    @classmethod
    def is_rocm(cls):
        return False


def _fake_worker():
    kernel_config = types.SimpleNamespace(
        enable_jit_warmup=False,
        enable_cutedsl_warmup=True,
        enable_flashinfer_autotune=True,
    )
    vllm_config = types.SimpleNamespace(
        kernel_config=kernel_config,
        compilation_config=types.SimpleNamespace(cudagraph_capture_sizes=[]),
        model_config=object(),
    )

    return types.SimpleNamespace(
        use_v2_model_runner=True,
        vllm_config=vllm_config,
        model_runner=types.SimpleNamespace(
            is_pooling_model=True, extensible_kv_cache=None
        ),
        get_model=object,
    )


def _recorder(records, name):
    def _record(*args, **kwargs):
        records.append(name)

    return _record


_WARMUP_NAMES = (
    "qwen_triton_warmup",
    "qwen_vl_triton_warmup",
    "replayssm_lifecycle_warmup",
    "_warmup_skinny_gemm",
    "b12x_warmup",
    "flashinfer_sparse_mla_decode_autotune_warmup",
    "deepseek_v4_sparse_mla_attention_warmup",
    "_warmup_gemm_rs_ar",
    "cutedsl_warmup",
    "deep_gemm_warmup",
)


def _stub_kernel_warmup(monkeypatch, kw, records):
    monkeypatch.setattr(kw, "current_platform", _FakePlatform())
    from vllm.distributed import parallel_state

    monkeypatch.setattr(
        parallel_state, "get_pp_group", lambda: types.SimpleNamespace(world_size=1)
    )
    monkeypatch.setattr(kw, "has_flashinfer", lambda: True)
    monkeypatch.setattr(kw, "is_deep_gemm_supported", lambda: False)
    monkeypatch.setattr(
        kw,
        "envs",
        types.SimpleNamespace(
            VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=False,
            VLLM_DEEP_GEMM_WARMUP="skip",
            VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=None,
        ),
    )
    for name in _WARMUP_NAMES:
        monkeypatch.setattr(kw, name, _recorder(records, name))
    import sys

    import vllm.model_executor.warmup.minimax_m3_msa_warmup as mini
    import vllm.model_executor.warmup.step5_dsa_warmup as step5

    monkeypatch.setattr(
        step5, "step5_dsa_warmup", _recorder(records, "step5_dsa_warmup")
    )

    monkeypatch.setitem(
        sys.modules,
        "vllm.models.minimax_m3",
        types.ModuleType("vllm.models.minimax_m3"),
    )

    monkeypatch.setattr(mini, "minimax_m3_msa_warmup", _recorder(records, "minimax"))


def test_guard_rebinds_only_gated_names(monkeypatch, kw):
    monkeypatch.setattr(guard, "_is_cuda_alike", lambda: False)
    untouched = {
        name: getattr(kw, name)
        for name in ("kernel_warmup", "cutedsl_warmup", "deep_gemm_warmup")
    }

    assert guard.patch_kernel_warmup_guard() is True
    assert kw._warmup_ll_bf16_router_gemm is guard._noop
    assert kw.flashinfer_autotune is guard._noop
    for name in guard._DEVICE_GATED_NAMES:
        assert getattr(kw, name) is guard._noop
    for name, fn in untouched.items():
        assert getattr(kw, name) is fn
    assert guard.patch_kernel_warmup_guard() is False


def test_non_cuda_skips_capability_gated_warmups(monkeypatch, kw):
    records = []
    monkeypatch.setattr(guard, "_is_cuda_alike", lambda: False)
    monkeypatch.setattr(guard, "_noop", _recorder(records, "guarded"))
    assert guard.patch_kernel_warmup_guard() is True
    _stub_kernel_warmup(monkeypatch, kw, records)

    kw.kernel_warmup(_fake_worker())

    assert records.count("guarded") == 2
    for name in (
        "qwen_triton_warmup",
        "qwen_vl_triton_warmup",
        "replayssm_lifecycle_warmup",
        "step5_dsa_warmup",
        "_warmup_skinny_gemm",
        "b12x_warmup",
        "_warmup_gemm_rs_ar",
        "cutedsl_warmup",
        "minimax",
        "flashinfer_sparse_mla_decode_autotune_warmup",
        "deepseek_v4_sparse_mla_attention_warmup",
    ):
        assert name in records
    assert "deep_gemm_warmup" not in records


def test_cuda_behaviour_unchanged(monkeypatch, kw):
    records = []
    monkeypatch.setattr(guard, "_is_cuda_alike", lambda: True)
    originals = {name: getattr(kw, name) for name in guard._GATED_NAMES}

    assert guard.patch_kernel_warmup_guard() is False
    assert {name: getattr(kw, name) for name in guard._GATED_NAMES} == originals

    _stub_kernel_warmup(monkeypatch, kw, records)
    monkeypatch.setattr(
        kw, "_warmup_ll_bf16_router_gemm", _recorder(records, "ll_bf16")
    )
    monkeypatch.setattr(kw, "flashinfer_autotune", _recorder(records, "flashinfer"))

    kw.kernel_warmup(_fake_worker())

    assert "ll_bf16" in records
    assert "flashinfer" in records
