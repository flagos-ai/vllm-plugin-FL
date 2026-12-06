# Copyright (c) 2026 BAAI. All rights reserved.
"""PlatformFL.check_and_update_config vendor gates on stub platforms."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

from vllm.config import CUDAGraphMode  # noqa: E402
from vllm.config.compilation import CompilationMode  # noqa: E402

import vllm_fl.platform as pl  # noqa: E402


def _config(**overrides):
    base = dict(
        is_mm_encoder_only=False,
        model_config=SimpleNamespace(
            is_hybrid=False,
            is_mm_prefix_lm=False,
            use_mla=False,
            architecture="LlamaForCausalLM",
        ),
        speculative_config=None,
        cache_config=SimpleNamespace(mamba_cache_mode=None, block_size=128),
        parallel_config=SimpleNamespace(
            worker_cls=None,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            world_size_across_dp=None,
            distributed_executor_backend="mp",
            all2all_backend="deepep_low_latency",
        ),
        scheduler_config=SimpleNamespace(
            is_multimodal_model=False, async_scheduling=False
        ),
        compilation_config=SimpleNamespace(
            backend="eager",
            mode=CompilationMode.NONE,
            compile_sizes=None,
            cudagraph_mode=CUDAGraphMode.NONE,
            inductor_compile_config={},
        ),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _platform(monkeypatch, device_type="cuda", vendor="nvidia", dist_backend="nccl"):
    stub = SimpleNamespace(
        device_type=device_type,
        vendor_name=vendor,
        dist_backend=dist_backend,
    )
    monkeypatch.setattr(pl.PlatformFL, "device_type", device_type, raising=False)
    monkeypatch.setattr(pl.PlatformFL, "vendor_name", vendor, raising=False)
    monkeypatch.setattr(pl.PlatformFL, "dist_backend", dist_backend, raising=False)
    return stub


class TestCheckAndUpdateConfig:
    def test_ptpu_encoder_only_rejected(self, monkeypatch):
        _platform(monkeypatch, device_type="ptpu", vendor="sunrise")
        cfg = _config(is_mm_encoder_only=True)
        with pytest.raises(NotImplementedError, match="encoder-only"):
            pl.PlatformFL.check_and_update_config(cfg)

    def test_gcu_hybrid_speculative_align_rejected(self, monkeypatch):
        _platform(monkeypatch, device_type="gcu", vendor="enflame")
        cfg = _config(
            model_config=SimpleNamespace(
                is_hybrid=True,
                is_mm_prefix_lm=False,
                use_mla=False,
                architecture="Qwen3Next",
            ),
            speculative_config=SimpleNamespace(),
            cache_config=SimpleNamespace(mamba_cache_mode="align", block_size=128),
        )
        with pytest.raises(ValueError, match="mamba_cache_mode='align'"):
            pl.PlatformFL.check_and_update_config(cfg)

    def test_gcu_compilation_config_combo_kernels_off(self, monkeypatch):
        _platform(monkeypatch, device_type="gcu", vendor="enflame")
        icc = {}
        cfg = _config(
            compilation_config=SimpleNamespace(
                backend="inductor",
                mode=CompilationMode.VLLM_COMPILE,
                compile_sizes=None,
                cudagraph_mode=CUDAGraphMode.NONE,
                inductor_compile_config=icc,
            )
        )
        # Stub the gcu compilation_config module the branch imports
        gcu_mod = ModuleType("vllm_fl.dispatch.backends.vendor.gcu.compilation_config")
        gcu_mod.configure_codegen_cache = lambda cc: setattr(
            cc, "codegen_cache_called", True
        )
        for name in (
            "vllm_fl.dispatch.backends.vendor.gcu.compilation_config",
            "vllm_fl.dispatch.backends.vendor.gcu",
            "vllm_fl.dispatch.backends.vendor",
            "vllm_fl.dispatch.backends",
        ):
            sys.modules.setdefault(name, ModuleType(name))
        sys.modules["vllm_fl.dispatch.backends.vendor.gcu.compilation_config"] = gcu_mod
        try:
            monkeypatch.setattr(
                "vllm_fl.attention.utils.patch_mm_encoder_attention",
                lambda: None,
            )
            pl.PlatformFL.check_and_update_config(cfg)
            assert cfg.compilation_config.inductor_compile_config == {
                "combo_kernels": False,
                "benchmark_combo_kernel": False,
            }
        finally:
            sys.modules.pop(
                "vllm_fl.dispatch.backends.vendor.gcu.compilation_config", None
            )

    def test_txda_context_parallel_rejected(self, monkeypatch):
        _platform(monkeypatch, device_type="txda", vendor="tsingmicro")
        cfg = _config(
            parallel_config=SimpleNamespace(
                worker_cls=None,
                prefill_context_parallel_size=2,
                decode_context_parallel_size=1,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                world_size_across_dp=None,
                distributed_executor_backend="mp",
            )
        )
        with pytest.raises(ValueError, match="context parallelism"):
            pl.PlatformFL.check_and_update_config(cfg)

    def test_txda_multi_device_without_flagcx_rejected(self, monkeypatch):
        _platform(monkeypatch, device_type="txda", vendor="tsingmicro")
        cfg = _config(
            parallel_config=SimpleNamespace(
                worker_cls=None,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                tensor_parallel_size=2,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                world_size_across_dp=None,
                distributed_executor_backend="mp",
            )
        )
        with pytest.raises(ValueError, match="requires FlagCX"):
            pl.PlatformFL.check_and_update_config(cfg)

    def test_txda_compilation_rejected(self, monkeypatch):
        _platform(monkeypatch, device_type="txda", vendor="tsingmicro")
        cfg = _config(
            compilation_config=SimpleNamespace(
                backend="eager",
                mode=CompilationMode.VLLM_COMPILE,
                compile_sizes=None,
                cudagraph_mode=CUDAGraphMode.NONE,
                inductor_compile_config={},
            )
        )
        with pytest.raises(ValueError, match="eager execution only"):
            pl.PlatformFL.check_and_update_config(cfg)

    def test_worker_cls_by_platform(self, monkeypatch):
        cases = [
            ("ptpu", "sunrise", "vllm_fl.worker.sunrise_worker.SunriseWorker"),
            (
                "gcu",
                "enflame",
                "vllm_fl.dispatch.backends.vendor.gcu.worker.worker.WorkerGCU",
            ),
            (
                "cuda",
                "iluvatar",
                "vllm_fl.dispatch.backends.vendor.iluvatar.worker.worker.IluvatarWorkerFL",
            ),
            ("cuda", "nvidia", "vllm_fl.worker.worker.WorkerFL"),
        ]
        for device_type, vendor, expected in cases:
            _platform(monkeypatch, device_type, vendor)
            cfg = _config()
            pl.PlatformFL.check_and_update_config(cfg)
            assert cfg.parallel_config.worker_cls == expected

    def test_mla_block_size_forced_to_64(self, monkeypatch):
        _platform(monkeypatch)
        cfg = _config(
            model_config=SimpleNamespace(
                is_hybrid=False,
                is_mm_prefix_lm=False,
                use_mla=True,
                architecture="DeepseekV3ForCausalLM",
            ),
            cache_config=SimpleNamespace(mamba_cache_mode=None, block_size=100),
        )
        pl.PlatformFL.check_and_update_config(cfg)
        assert cfg.cache_config.block_size == 64

    def test_musa_combo_kernels_disabled(self, monkeypatch):
        _platform(monkeypatch, device_type="musa", vendor="mthreads")
        cfg = _config()
        pl.PlatformFL.check_and_update_config(cfg)
        assert cfg.compilation_config.inductor_compile_config["combo_kernels"] is False

    def test_compile_sizes_none_becomes_empty_list(self, monkeypatch):
        _platform(monkeypatch)
        cfg = _config()
        pl.PlatformFL.check_and_update_config(cfg)
        assert cfg.compilation_config.compile_sizes == []

    def test_iluvatar_compilation_hook(self, monkeypatch):
        _platform(monkeypatch, device_type="cuda", vendor="iluvatar")
        called = []
        fake = ModuleType("vllm_fl.dispatch.backends.vendor.iluvatar.compilation")
        fake.configure_compilation = lambda cc, mc: called.append((cc, mc))
        for name in (
            "vllm_fl.dispatch.backends.vendor.iluvatar.compilation",
            "vllm_fl.dispatch.backends.vendor.iluvatar",
            "vllm_fl.dispatch.backends.vendor",
            "vllm_fl.dispatch.backends",
        ):
            sys.modules.setdefault(name, ModuleType(name))
        sys.modules["vllm_fl.dispatch.backends.vendor.iluvatar.compilation"] = fake
        try:
            cfg = _config()
            pl.PlatformFL.check_and_update_config(cfg)
            assert called and called[0][0] is cfg.compilation_config
        finally:
            sys.modules.pop(
                "vllm_fl.dispatch.backends.vendor.iluvatar.compilation", None
            )
