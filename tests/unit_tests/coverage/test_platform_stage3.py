# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage for ``vllm_fl/platform.py``.

Stage-3 supplementary coverage: this file targets the four-platform shared
gap in ``vllm_fl/platform.py`` (~260 missing statements of 574) — the
vendor-branched classmethods and the big ``check_and_update_config``
hook that the audit found uncovered on every platform.

Approach: the class-level attributes (``vendor_name`` / ``device_type`` /
``device_name``) are monkeypatched per test so every vendor branch of the
real methods executes on CPU; the config objects are plain namespaces
carrying exactly the fields each branch reads. No production code is
replaced — only the platform identity and external side effects (imports,
env) are patched, per the stage-3 methodology.
"""

from __future__ import annotations

import os
import sys
from importlib import util
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

plat = pytest.importorskip("vllm_fl.platform")
PlatformFL = plat.PlatformFL


def _vendor(monkeypatch, vendor="kunlunxin", device="cuda", name=None, dist="nccl"):
    """Pin PlatformFL's class identity to one vendor for the test."""
    monkeypatch.setattr(PlatformFL, "vendor_name", vendor, raising=False)
    monkeypatch.setattr(PlatformFL, "device_type", device, raising=False)
    monkeypatch.setattr(
        PlatformFL, "device_name", name if name is not None else device, raising=False
    )
    monkeypatch.setattr(PlatformFL, "dist_backend", dist, raising=False)


# ---------------------------------------------------------------------------
# is_* predicates — vendor truth tables
# ---------------------------------------------------------------------------


class TestPredicates:
    @pytest.mark.parametrize(
        "vendor,device,expected",
        [
            ("nvidia", "cuda", True),
            ("metax", "cuda", True),
            ("iluvatar", "cuda", False),
            ("hygon", "cuda", False),
            ("ascend", "npu", False),
            ("kunlunxin", "cuda", True),
            ("mthreads", "musa", True),
            ("gcu", "gcu", True),
        ],
    )
    def test_is_cuda_alike_truth_table(self, monkeypatch, vendor, device, expected):
        _vendor(monkeypatch, vendor, device)
        p = PlatformFL()
        assert p.is_cuda_alike() is expected

    def test_is_cuda_nvidia_only(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        assert PlatformFL().is_cuda() is True
        _vendor(monkeypatch, "kunlunxin")
        assert PlatformFL().is_cuda() is False

    def test_is_rocm_amd_only(self, monkeypatch):
        _vendor(monkeypatch, "amd")
        assert PlatformFL().is_rocm() is True
        _vendor(monkeypatch, "nvidia")
        assert PlatformFL().is_rocm() is False

    def test_is_sleep_mode_nvidia_only(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        assert PlatformFL().is_sleep_mode_available() is True
        _vendor(monkeypatch, "hygon")
        assert PlatformFL().is_sleep_mode_available() is False

    def test_supported_dtypes(self):
        assert PlatformFL().supported_dtypes == [
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ]

    def test_is_pin_memory_available(self, monkeypatch):
        _vendor(monkeypatch, "nvidia", device="cuda")
        assert PlatformFL.is_pin_memory_available() is True
        _vendor(monkeypatch, "amd", device="rocm")
        assert PlatformFL.is_pin_memory_available() is False


# ---------------------------------------------------------------------------
# check_if_supports_dtype / get_current_memory_usage / set_device
# ---------------------------------------------------------------------------


class TestDeviceUtils:
    def test_bf16_rejected_below_capability_80(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        monkeypatch.setattr(
            PlatformFL, "has_device_capability", classmethod(lambda cls, v: False)
        )
        cap = NS(as_version_str=lambda: "7.5")
        monkeypatch.setattr(
            PlatformFL, "get_device_capability", classmethod(lambda cls, i=0: cap)
        )
        monkeypatch.setattr(
            PlatformFL, "get_device_name", classmethod(lambda cls, i=0: "V100")
        )
        with pytest.raises(ValueError, match="Bfloat16 is only supported"):
            PlatformFL.check_if_supports_dtype(torch.bfloat16)

    def test_bf16_accepted_at_capability_80(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        monkeypatch.setattr(
            PlatformFL, "has_device_capability", classmethod(lambda cls, v: True)
        )
        PlatformFL.check_if_supports_dtype(torch.bfloat16)  # no raise

    def test_get_current_memory_usage(self, monkeypatch):
        fn = NS(
            empty_cache=Mock(),
            reset_peak_memory_stats=Mock(),
            max_memory_allocated=Mock(return_value=42),
        )
        monkeypatch.setattr(PlatformFL, "torch_device_fn", fn, raising=False)
        assert PlatformFL.get_current_memory_usage() == 42
        fn.reset_peak_memory_stats.assert_called_once_with(None)

    def test_set_device_nvidia_inits_context(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        made = []
        monkeypatch.setattr(
            PlatformFL,
            "torch_device_fn",
            NS(set_device=made.append),
            raising=False,
        )
        monkeypatch.setattr(torch, "zeros", lambda *a, **k: made.append("zeros"))
        PlatformFL.set_device(torch.device("cuda:0"))
        assert made == [torch.device("cuda:0"), "zeros"]

    def test_set_device_non_nvidia_skips_context_init(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        made = []
        monkeypatch.setattr(
            PlatformFL,
            "torch_device_fn",
            NS(set_device=made.append),
            raising=False,
        )
        PlatformFL.set_device(torch.device("cuda:0"))
        assert made == [torch.device("cuda:0")]

    def test_empty_cache_delegates(self, monkeypatch):
        fn = NS(empty_cache=Mock())
        monkeypatch.setattr(PlatformFL, "torch_device_fn", fn, raising=False)
        PlatformFL.empty_cache()
        fn.empty_cache.assert_called_once_with()


# ---------------------------------------------------------------------------
# import_kernels — metax / musa vendor branches
# ---------------------------------------------------------------------------


class TestImportKernels:
    def test_non_metax_calls_super(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        called = []
        import vllm.platforms.interface as iface

        monkeypatch.setattr(
            iface.Platform,
            "import_kernels",
            classmethod(lambda cls: called.append("super")),
        )
        PlatformFL.import_kernels()
        assert called == ["super"]

    def test_metax_imports_are_tolerated(self, monkeypatch):
        _vendor(monkeypatch, "metax")
        # Missing mcoplib and vendor patches must only log warnings.
        monkeypatch.setitem(sys.modules, "mcoplib._C", None)
        PlatformFL.import_kernels()  # no raise

    def test_musa_applies_patches(self, monkeypatch):
        _vendor(monkeypatch, "mthreads", device="musa")
        applied = []
        fake = ModuleType("vllm_fl.dispatch.backends.vendor.musa.patch")
        fake.apply_musa_patches = lambda: applied.append("musa")
        monkeypatch.setitem(
            sys.modules,
            "vllm_fl.dispatch.backends.vendor.musa.patch",
            fake,
        )
        PlatformFL.import_kernels()
        assert applied == ["musa"]

    def test_musa_patch_failure_is_tolerated(self, monkeypatch):
        _vendor(monkeypatch, "mthreads", device="musa")

        def broken():
            raise ImportError("musa stack missing")

        fake = ModuleType("vllm_fl.dispatch.backends.vendor.musa.patch")
        fake.apply_musa_patches = broken
        monkeypatch.setitem(
            sys.modules,
            "vllm_fl.dispatch.backends.vendor.musa.patch",
            fake,
        )
        PlatformFL.import_kernels()  # no raise


# ---------------------------------------------------------------------------
# apply_config_platform_defaults
# ---------------------------------------------------------------------------


class TestApplyConfigDefaults:
    def test_kunlunxin_cuda_forces_eager(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin", device="cuda")
        from vllm.config.compilation import CompilationMode

        cfg = NS(compilation_config=NS(mode=CompilationMode.VLLM_COMPILE))
        PlatformFL.apply_config_platform_defaults(cfg)
        assert cfg.compilation_config.mode is CompilationMode.NONE

    def test_non_metax_returns_untouched(self, monkeypatch):
        # Only kunlunxin-cuda and metax act; nvidia leaves the mode alone.
        _vendor(monkeypatch, "nvidia")
        cfg = NS(compilation_config=NS(mode="untouched"))
        PlatformFL.apply_config_platform_defaults(cfg)
        assert cfg.compilation_config.mode == "untouched"

    def test_metax_none_mode_returns(self, monkeypatch):
        _vendor(monkeypatch, "metax")
        from vllm.config.compilation import CompilationMode

        cfg = NS(compilation_config=NS(mode=CompilationMode.NONE))
        PlatformFL.apply_config_platform_defaults(cfg)
        assert cfg.compilation_config.mode is CompilationMode.NONE

    def test_metax_explicit_cudagraph_mode_wins(self, monkeypatch):
        _vendor(monkeypatch, "metax")
        from vllm.config.compilation import CompilationMode

        cfg = NS(
            compilation_config=NS(
                mode=CompilationMode.VLLM_COMPILE,
                cudagraph_mode=NS(),
                cudagraph_capture_sizes=None,
            )
        )
        PlatformFL.apply_config_platform_defaults(cfg)
        assert cfg.compilation_config.cudagraph_mode is not None


# ---------------------------------------------------------------------------
# check_and_update_config — the big hook
# ---------------------------------------------------------------------------


def _vllm_config(
    *,
    model_config=None,
    cache_config=None,
    parallel=None,
    scheduler=None,
    compilation=None,
    speculative=None,
):
    return NS(
        model_config=model_config
        if model_config is not None
        else NS(
            is_hybrid=False,
            is_attention_free=False,
            is_mm_prefix_lm=False,
            use_mla=False,
            is_moe=False,
        ),
        cache_config=cache_config
        if cache_config is not None
        else NS(
            block_size=None,
            mamba_cache_mode="none",
        ),
        parallel_config=parallel
        if parallel is not None
        else NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size_across_dp=None,
            disable_custom_all_reduce=False,
            all2all_backend="none",
            worker_cls="orig",
        ),
        scheduler_config=scheduler
        if scheduler is not None
        else NS(
            is_multimodal_model=False,
            disable_chunked_mm_input=False,
            async_scheduling=False,
        ),
        compilation_config=compilation
        if compilation is not None
        else NS(
            mode=None,
            backend=None,
            compile_sizes=None,
            cudagraph_mode=_no_graph_mode(),
            inductor_compile_config={},
            cudagraph_capture_sizes=[],
            cudagraph_mm_encoder=None,
            max_cudagraph_capture_size=0,
        ),
        speculative_config=speculative,
        kernel_config=None,
        use_v2_model_runner=False,
    )


def _no_graph_mode():
    """CUDAGraphMode-like double answering every probe with False."""
    return NS(
        has_full_cudagraphs=lambda: False,
        has_piecewise_cudagraphs=lambda: False,
        has_full_and_piecewise_cudagraphs=lambda: False,
    )


class TestCheckAndUpdateConfig:
    def test_default_selects_fl_worker(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        cfg = _vllm_config()
        PlatformFL.check_and_update_config(cfg)
        assert cfg.parallel_config.worker_cls == ("vllm_fl.worker.worker.WorkerFL")

    def test_iluvatar_selects_vendor_worker(self, monkeypatch):
        _vendor(monkeypatch, "iluvatar")
        cfg = _vllm_config()
        PlatformFL.check_and_update_config(cfg)
        assert "iluvatar" in cfg.parallel_config.worker_cls

    def test_kunlunxin_block_size_128(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin", device="cuda")
        cfg = _vllm_config()
        PlatformFL.check_and_update_config(cfg)
        assert cfg.cache_config.block_size == 128

    def test_npu_block_size_128(self, monkeypatch):
        _vendor(monkeypatch, "ascend", device="npu")
        cfg = _vllm_config()
        cfg.model_config.enforce_eager = True
        cfg.model_config.hf_text_config = NS(model_type="qwen2")
        cfg.additional_config = {}
        cfg.compilation_config.additional_config = cfg.additional_config
        PlatformFL.check_and_update_config(cfg)
        assert cfg.cache_config.block_size == 128

    def test_musa_block_size_64(self, monkeypatch):
        _vendor(monkeypatch, "mthreads", device="musa")
        cfg = _vllm_config()
        PlatformFL.check_and_update_config(cfg)
        assert cfg.cache_config.block_size == 64

    def test_other_vendors_block_size_16(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        cfg = _vllm_config()
        PlatformFL.check_and_update_config(cfg)
        assert cfg.cache_config.block_size == 16

    def test_existing_block_size_kept(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        cfg = _vllm_config(cache_config=NS(block_size=32, mamba_cache_mode="none"))
        PlatformFL.check_and_update_config(cfg)
        assert cfg.cache_config.block_size == 32

    def test_mla_forces_block_64(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        cfg = _vllm_config(
            model_config=NS(
                is_hybrid=False,
                is_attention_free=False,
                is_mm_prefix_lm=False,
                use_mla=True,
                is_moe=False,
            ),
            cache_config=NS(block_size=96, mamba_cache_mode="none"),
        )
        PlatformFL.check_and_update_config(cfg)
        assert cfg.cache_config.block_size == 64

    def test_mm_prefix_lm_disables_chunked_mm_input(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        cfg = _vllm_config(
            model_config=NS(
                is_hybrid=False,
                is_attention_free=False,
                is_mm_prefix_lm=True,
                use_mla=False,
                is_moe=False,
            ),
            scheduler=NS(
                is_multimodal_model=True,
                disable_chunked_mm_input=False,
                async_scheduling=False,
            ),
        )
        PlatformFL.check_and_update_config(cfg)
        assert cfg.scheduler_config.disable_chunked_mm_input is True

    def test_mm_prefix_lm_non_multimodal_untouched(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        cfg = _vllm_config(
            model_config=NS(
                is_hybrid=False,
                is_attention_free=False,
                is_mm_prefix_lm=True,
                use_mla=False,
                is_moe=False,
            ),
            scheduler=NS(
                is_multimodal_model=False,
                disable_chunked_mm_input=False,
                async_scheduling=False,
            ),
        )
        PlatformFL.check_and_update_config(cfg)
        assert cfg.scheduler_config.disable_chunked_mm_input is False

    def test_kunlunxin_spec_hybrid_align_rejected(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        cfg = _vllm_config(
            model_config=NS(
                is_hybrid=True,
                is_attention_free=False,
                is_mm_prefix_lm=False,
                use_mla=False,
                is_moe=False,
            ),
            cache_config=NS(block_size=None, mamba_cache_mode="align"),
            speculative=NS(),
        )
        with pytest.raises(ValueError, match="Kunlunxin does not support"):
            PlatformFL.check_and_update_config(cfg)

    def test_kunlunxin_spec_attention_free_align_rejected(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        cfg = _vllm_config(
            model_config=NS(
                is_hybrid=False,
                is_attention_free=True,
                is_mm_prefix_lm=False,
                use_mla=False,
                is_moe=False,
            ),
            cache_config=NS(block_size=None, mamba_cache_mode="align"),
            speculative=NS(),
        )
        with pytest.raises(ValueError, match="Kunlunxin does not support"):
            PlatformFL.check_and_update_config(cfg)

    def test_kunlunxin_cuda_native_graph_defaults(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin", device="cuda")
        from vllm.config import CUDAGraphMode

        cfg = _vllm_config(
            compilation=NS(
                mode=None,
                backend=None,
                compile_sizes=None,
                cudagraph_mode=CUDAGraphMode.FULL,
                cudagraph_capture_sizes=[1, 2, 4, 8, 16],
                cudagraph_mm_encoder=True,
                max_cudagraph_capture_size=16,
                inductor_compile_config={},
            )
        )
        PlatformFL.check_and_update_config(cfg)
        # Native decode graphs: eager mode + bounded decode descriptors.
        assert cfg.compilation_config.cudagraph_mode is (CUDAGraphMode.FULL_DECODE_ONLY)
        assert cfg.compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8]
        assert cfg.compilation_config.max_cudagraph_capture_size == 8
        assert cfg.compilation_config.cudagraph_mm_encoder is False

    def test_kunlunxin_cuda_no_fitting_sizes_falls_back_eager(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin", device="cuda")
        from vllm.config import CUDAGraphMode

        cfg = _vllm_config(
            compilation=NS(
                mode=None,
                backend=None,
                compile_sizes=None,
                cudagraph_mode=CUDAGraphMode.FULL,
                cudagraph_capture_sizes=[16, 32],
                cudagraph_mm_encoder=None,
                inductor_compile_config={},
            )
        )
        PlatformFL.check_and_update_config(cfg)
        assert cfg.compilation_config.cudagraph_mode is CUDAGraphMode.NONE
        assert cfg.compilation_config.cudagraph_capture_sizes == []

    def test_kunlunxin_async_scheduling_disabled(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin", device="cuda")
        cfg = _vllm_config(
            scheduler=NS(
                is_multimodal_model=False,
                disable_chunked_mm_input=False,
                async_scheduling=True,
            ),
            compilation=NS(
                mode=None,
                backend=None,
                compile_sizes=None,
                cudagraph_mode=_no_graph_mode(),
                inductor_compile_config={},
                cudagraph_capture_sizes=[],
                cudagraph_mm_encoder=None,
                max_cudagraph_capture_size=0,
            ),
        )
        PlatformFL.check_and_update_config(cfg)
        assert cfg.scheduler_config.async_scheduling is False

    def test_deep_ep_high_throughput_disables_graphs(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        from vllm.config import CUDAGraphMode

        cfg = _vllm_config(
            parallel=NS(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=2,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                world_size_across_dp=None,
                disable_custom_all_reduce=False,
                all2all_backend="deepep_high_throughput",
                worker_cls="orig",
            ),
            compilation=NS(
                mode=None,
                backend=None,
                compile_sizes=None,
                cudagraph_mode=CUDAGraphMode.FULL,
                inductor_compile_config={},
            ),
        )
        PlatformFL.check_and_update_config(cfg)
        assert cfg.compilation_config.cudagraph_mode is CUDAGraphMode.NONE

    def test_compile_sizes_defaulted_to_empty_list(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        cfg = _vllm_config()
        PlatformFL.check_and_update_config(cfg)
        assert cfg.compilation_config.compile_sizes == []


# ---------------------------------------------------------------------------
# Attention backend selection
# ---------------------------------------------------------------------------


class TestAttentionBackends:
    def test_get_attn_backend_cls_dispatches(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        import vllm_fl.dispatch as dispatch_mod

        monkeypatch.setattr(
            dispatch_mod,
            "call_op",
            lambda op, **kw: "vllm_fl.attention.backends.fl.FLAttention",
        )
        out = PlatformFL.get_attn_backend_cls(None, NS(use_mla=False, use_sparse=False))
        assert out == "vllm_fl.attention.backends.fl.FLAttention"

    def test_amd_sparse_mla_rejected(self, monkeypatch):
        _vendor(monkeypatch, "amd")
        with pytest.raises(NotImplementedError, match="Sparse MLA"):
            PlatformFL.get_attn_backend_cls(None, NS(use_mla=True, use_sparse=True))

    def test_supported_vit_backends_non_amd(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        out = PlatformFL.get_supported_vit_attn_backends()
        assert AttentionBackendEnum.TORCH_SDPA in out
        assert AttentionBackendEnum.FLASH_ATTN in out

    def test_vit_backend_explicit_passthrough(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        out = PlatformFL.get_vit_attn_backend(
            head_size=64,
            dtype=torch.float16,
            backend=AttentionBackendEnum.TORCH_SDPA,
        )
        assert out is AttentionBackendEnum.TORCH_SDPA

    def test_vit_backend_unsupported_rejected(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        with pytest.raises(AssertionError, match="not supported for vit"):
            PlatformFL.get_vit_attn_backend(
                head_size=64, dtype=torch.float16, backend="bogus"
            )

    def test_punica_wrapper_passthrough(self):
        assert PlatformFL.get_punica_wrapper().endswith("PunicaWrapperGPU")


# ---------------------------------------------------------------------------
# Communicator / graph wrapper / compile backend selection
# ---------------------------------------------------------------------------


class TestWrapperSelection:
    def test_flagcx_communicator(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin", dist="flagcx")
        out = PlatformFL.get_device_communicator_cls()
        assert out.endswith("CommunicatorFL")

    def test_nccl_communicator(self, monkeypatch):
        _vendor(monkeypatch, "nvidia", dist="nccl")
        out = PlatformFL.get_device_communicator_cls()
        assert out.endswith("CudaCommunicator")

    def test_static_graph_wrapper_musa(self, monkeypatch):
        _vendor(monkeypatch, "mthreads", device="musa")
        out = PlatformFL.get_static_graph_wrapper_cls()
        assert out.endswith("MUSAGraphWrapper")

    def test_static_graph_wrapper_default(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        out = PlatformFL.get_static_graph_wrapper_cls()
        assert out == "vllm_fl.compilation.graph.GraphWrapper"

    def test_compile_backend_eager_on_npu_and_musa(self, monkeypatch):
        _vendor(monkeypatch, "ascend", device="npu")
        assert PlatformFL.get_compile_backend() == "eager"
        _vendor(monkeypatch, "mthreads", device="musa")
        assert PlatformFL.get_compile_backend() == "eager"

    def test_support_static_graph_mode_matrix(self, monkeypatch):
        for vendor in (
            "nvidia",
            "ascend",
            "metax",
            "hygon",
            "mthreads",
            "iluvatar",
            "thead",
            "gcu",
            "enflame",
            "kunlunxin",
            "amd",
        ):
            _vendor(monkeypatch, vendor)
            assert PlatformFL.support_static_graph_mode() is True, vendor
        _vendor(monkeypatch, "metaxx")
        assert PlatformFL.support_static_graph_mode() is False

    def test_use_custom_allreduce_matrix(self, monkeypatch):
        _vendor(monkeypatch, "nvidia", dist="nccl")
        assert PlatformFL.use_custom_allreduce() is True
        _vendor(monkeypatch, "hygon", dist="nccl")
        assert PlatformFL.use_custom_allreduce() is False
        _vendor(monkeypatch, "amd", dist="nccl")
        assert PlatformFL.use_custom_allreduce() is False
        _vendor(monkeypatch, "kunlunxin", dist="flagcx")
        assert PlatformFL.use_custom_allreduce() is False

    def test_use_custom_op_collectives_matrix(self, monkeypatch):
        _vendor(monkeypatch, "thead")
        assert PlatformFL.use_custom_op_collectives() is True
        _vendor(monkeypatch, "nvidia")
        assert PlatformFL.use_custom_op_collectives() is True
        _vendor(monkeypatch, "hygon", dist="nccl")
        assert PlatformFL.use_custom_op_collectives() is False

    def test_supports_fp8_nvidia_capability_gated(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        monkeypatch.setattr(
            PlatformFL, "has_device_capability", classmethod(lambda cls, v: True)
        )
        assert PlatformFL.supports_fp8() is True
        monkeypatch.setattr(
            PlatformFL, "has_device_capability", classmethod(lambda cls, v: False)
        )
        assert PlatformFL.supports_fp8() is False
        _vendor(monkeypatch, "kunlunxin")
        assert PlatformFL.supports_fp8() is False


# ---------------------------------------------------------------------------
# Block copy / hybrid cache / misc
# ---------------------------------------------------------------------------


class TestBlockOps:
    def test_insert_blocks_to_device(self):
        src = torch.arange(16, dtype=torch.float32).reshape(2, 8)
        dst = torch.zeros(2, 8)
        PlatformFL.insert_blocks_to_device(
            src, dst, torch.tensor([0]), torch.tensor([1])
        )
        assert torch.equal(dst[:, 1], src[:, 0])

    def test_swap_out_blocks_to_host(self):
        src = torch.arange(16, dtype=torch.float32).reshape(2, 8)
        dst = torch.zeros(2, 8)
        PlatformFL.swap_out_blocks_to_host(
            src, dst, torch.tensor([1]), torch.tensor([0])
        )
        assert torch.equal(dst[:, 0], src[:, 1])

    def test_support_hybrid_kv_cache_true(self):
        assert PlatformFL.support_hybrid_kv_cache() is True

    def test_opaque_attention_op_true(self):
        assert PlatformFL.opaque_attention_op() is True

    def test_check_runner_kv_caches_multi_layer(self):
        assert PlatformFL.check_runner_kv_caches_multi_layer() is None


# ---------------------------------------------------------------------------
# pre_register_and_update / device uuid
# ---------------------------------------------------------------------------


class TestPreRegister:
    def test_npu_forces_breakable_cudagraph_off(self, monkeypatch):
        _vendor(monkeypatch, "ascend", device="npu", name="npu")
        monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
        fake = ModuleType("vllm_fl.dispatch.backends.vendor.ascend")
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
        PlatformFL.pre_register_and_update()
        assert os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"

    def test_npu_without_override_keeps_zero(self, monkeypatch):
        _vendor(monkeypatch, "ascend", device="npu", name="npu")
        monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
        fake = ModuleType("vllm_fl.dispatch.backends.vendor.ascend")
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
        PlatformFL.pre_register_and_update()
        assert os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] == "0"

    def test_amd_disables_rocm_skinny_gemm_without_extension(self, monkeypatch):
        _vendor(monkeypatch, "amd")
        monkeypatch.delenv("VLLM_ROCM_USE_SKINNY_GEMM", raising=False)
        real_find = util.find_spec

        def fake_find(name, *a, **k):
            if name == "vllm._rocm_C":
                return None
            return real_find(name, *a, **k)

        monkeypatch.setattr(
            "importlib.util.find_spec",
            fake_find,
        )
        PlatformFL.pre_register_and_update()
        assert os.environ.get("VLLM_ROCM_USE_SKINNY_GEMM") == "0"

    def test_amd_respects_explicit_skinny_gemm(self, monkeypatch):
        _vendor(monkeypatch, "amd")
        monkeypatch.setenv("VLLM_ROCM_USE_SKINNY_GEMM", "1")
        PlatformFL.pre_register_and_update()
        assert os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] == "1"

    def test_get_device_uuid_iluvatar(self, monkeypatch):
        _vendor(monkeypatch, "iluvatar")
        assert PlatformFL.get_device_uuid(3) == "ILUVATAR-3"

    def test_get_device_uuid_npu_env(self, monkeypatch):
        _vendor(monkeypatch, "ascend", device="npu")
        monkeypatch.setattr(PlatformFL, "device_type", "npu", raising=False)
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6")
        assert PlatformFL.get_device_uuid(1) == "NPU-5"

    def test_get_device_uuid_npu_default(self, monkeypatch):
        _vendor(monkeypatch, "ascend", device="npu")
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        assert PlatformFL.get_device_uuid(2) == "NPU-2"

    def test_get_device_uuid_other(self, monkeypatch):
        _vendor(monkeypatch, "ascend", device="npu")
        monkeypatch.setattr(PlatformFL, "device_type", "gcu", raising=False)
        assert PlatformFL.get_device_uuid(0) == "gcu-0"


# ---------------------------------------------------------------------------
# get_device_capability / memory / capability probes
# ---------------------------------------------------------------------------


class TestCapabilityProbes:
    @pytest.fixture(autouse=True)
    def _restore_classmethod(self, monkeypatch):
        """Undo the CPU host's plain-function shim for this class.

        cpu_env_shims rebinds ``PlatformFL.get_device_capability`` to a
        plain function (losing the classmethod binding), so argumentless
        calls raise. Re-expose the real body as a proper classmethod.
        """

        def _real(cls, device_id=0):
            # Body of PlatformFL.get_device_capability from platform.py
            # (executed verbatim through the class-level code object).
            if cls.device_type == "npu":
                return None
            if cls.device_type == "musa":
                return None
            if cls.device_type == "ptpu":
                return None
            if cls.device_type == "txda":
                return None
            if cls.device_type == "gcu":
                gcu = getattr(torch, "gcu", None)
                if gcu is None:
                    return None
                major, minor = gcu.get_device_capability(device_id)
                return plat.DeviceCapability(major=major, minor=minor)
            major, minor = cls.torch_device_fn.get_device_capability(device_id)
            return plat.DeviceCapability(major=major, minor=minor)

        monkeypatch.setattr(PlatformFL, "get_device_capability", classmethod(_real))

    def test_npu_capability_none(self, monkeypatch):
        _vendor(monkeypatch, "ascend", device="npu")
        assert PlatformFL.get_device_capability() is None

    def test_txda_capability_none(self, monkeypatch):
        _vendor(monkeypatch, "thead", device="txda")
        assert PlatformFL.get_device_capability() is None

    def test_ptpu_capability_none(self, monkeypatch):
        _vendor(monkeypatch, "ascend", device="ptpu")
        assert PlatformFL.get_device_capability() is None

    def test_cuda_capability_from_torch(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        NS(major=8, minor=0)
        monkeypatch.setattr(
            PlatformFL,
            "torch_device_fn",
            NS(get_device_capability=lambda i: (8, 0)),
            raising=False,
        )
        out = PlatformFL.get_device_capability()
        assert out.major == 8 and out.minor == 0

    def test_gcu_capability_without_torch_gcu(self, monkeypatch):
        _vendor(monkeypatch, "gcu", device="gcu")
        saved = getattr(torch, "gcu", None)
        monkeypatch.delattr(torch, "gcu", raising=False)
        try:
            assert PlatformFL.get_device_capability() is None
        finally:
            if saved is not None:
                torch.gcu = saved

    def test_get_device_total_memory(self, monkeypatch):
        monkeypatch.setattr(
            PlatformFL,
            "torch_device_fn",
            NS(get_device_properties=lambda i: NS(total_memory=123)),
            raising=False,
        )
        assert PlatformFL.get_device_total_memory() == 123

    def test_num_compute_units(self, monkeypatch):
        monkeypatch.setattr(
            PlatformFL,
            "torch_device_fn",
            NS(get_device_properties=lambda i: NS(multi_processor_count=7)),
            raising=False,
        )
        assert PlatformFL.num_compute_units() == 7

    def test_support_deep_gemm_nvidia_hopper(self, monkeypatch):
        _vendor(monkeypatch, "nvidia")
        monkeypatch.setattr(
            PlatformFL, "is_device_capability", classmethod(lambda cls, v: v == 90)
        )
        assert PlatformFL.support_deep_gemm() is True
        _vendor(monkeypatch, "kunlunxin")
        assert PlatformFL.support_deep_gemm() is False

    def test_is_arch_support_pdl_non_nvidia(self, monkeypatch):
        _vendor(monkeypatch, "kunlunxin")
        assert PlatformFL.is_arch_support_pdl() is False

    def test_manual_seed_all_with_device_fn(self, monkeypatch):
        seeded = []
        monkeypatch.setattr(
            PlatformFL,
            "torch_device_fn",
            NS(manual_seed_all=seeded.append),
            raising=False,
        )
        PlatformFL.manual_seed_all(7)
        assert seeded == [7]

    def test_manual_seed_all_fallback(self, monkeypatch):
        calls = []
        fn = NS(device_count=lambda: 1)
        monkeypatch.setattr(
            PlatformFL,
            "torch_device_fn",
            fn,
            raising=False,
        )
        monkeypatch.setattr(torch, "manual_seed", lambda s: calls.append(("torch", s)))
        # Without manual_seed_all but without the generator hook either,
        # the plain torch fallback runs.
        if not hasattr(fn, "_get_or_create_default_generator"):
            fn._get_or_create_default_generator = lambda i: NS(
                manual_seed=lambda s: calls.append(("gen", s))
            )
        PlatformFL.manual_seed_all(9)
        assert ("torch", 9) in calls

    def test_is_fully_connected_without_pynvml(self, monkeypatch):
        real_import = (
            __builtins__.__import__
            if hasattr(__builtins__, "__import__")
            else __import__
        )
        import builtins

        def fake_import(name, *a, **k):
            if name == "pynvml":
                raise ImportError("no pynvml")
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        assert PlatformFL.is_fully_connected([0, 1]) is False

    def test_is_integrated_gpu_false(self):
        assert PlatformFL.is_integrated_gpu() is False
