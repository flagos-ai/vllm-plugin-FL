# Copyright (c) 2026 BAAI. All rights reserved.
"""PlatformFL stateless predicates and backend-selection helpers on CPU.

Every case drives the real classmethod/staticmethod on a stubbed
``current_platform`` stand-in, with only the torch device-function boundary
faked. Expected values come from the vendor table in ``vllm_fl/platform.py``
rather than from the code under test.
"""

from types import SimpleNamespace
from typing import Any

import pytest

# ---------------------------------------------------------------------------
# Import surface
# ---------------------------------------------------------------------------


pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl.platform as pl  # noqa: E402


class _FakeTorchDeviceFn:
    """Recording stand-in for a platform's torch device-function module."""

    def __init__(self):
        self.calls: list[tuple[str, tuple, dict]] = []

    def _record(self, name):
        def inner(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return None

        return inner

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return self._record(name)


@pytest.fixture
def platform_stub(monkeypatch):
    """A PlatformFL-shaped namespace with only the attributes under test."""
    stub = SimpleNamespace(
        vendor_name=None,
        device_type=None,
        device_name=None,
        dist_backend=None,
        torch_device_fn=_FakeTorchDeviceFn(),
    )
    return stub


# ---------------------------------------------------------------------------
# _metax_uses_v2_runner
# ---------------------------------------------------------------------------


class TestMetaxUsesV2Runner:
    """The V2-runner probe reads the live global vLLM config."""

    def test_true_when_config_reports_v2(self, monkeypatch):
        fake_config_mod = SimpleNamespace(
            get_current_vllm_config_or_none=lambda: SimpleNamespace(
                use_v2_model_runner=True
            )
        )
        import sys as _sys
        from types import ModuleType

        fake = ModuleType("vllm.config")
        fake.get_current_vllm_config_or_none = (
            fake_config_mod.get_current_vllm_config_or_none
        )
        monkeypatch.setitem(_sys.modules, "vllm.config", fake)
        assert pl._metax_uses_v2_runner() is True

    def test_false_when_no_config(self, monkeypatch):
        import sys as _sys
        from types import ModuleType

        fake = ModuleType("vllm.config")
        fake.get_current_vllm_config_or_none = lambda: None
        monkeypatch.setitem(_sys.modules, "vllm.config", fake)
        assert pl._metax_uses_v2_runner() is False

    def test_false_when_v1_runner(self, monkeypatch):
        import sys as _sys
        from types import ModuleType

        fake = ModuleType("vllm.config")
        fake.get_current_vllm_config_or_none = lambda: SimpleNamespace(
            use_v2_model_runner=False
        )
        monkeypatch.setitem(_sys.modules, "vllm.config", fake)
        assert pl._metax_uses_v2_runner() is False


# ---------------------------------------------------------------------------
# _vllm_c_available
# ---------------------------------------------------------------------------


class TestVllmCAvailable:
    def test_reports_spec_probe(self):
        # The result depends on the host install; assert both accepted
        # outcomes and that the call itself does not raise.
        result = pl._vllm_c_available()
        assert result in (True, False)


# ---------------------------------------------------------------------------
# _safe_device_type
# ---------------------------------------------------------------------------


class TestSafeDeviceType:
    def test_detected_value_wins(self):
        info = SimpleNamespace(device_type="cuda")
        assert pl._safe_device_type(info, "nvidia") == "cuda"

    def test_empty_detection_with_no_vendor_returns_empty(self):
        info = SimpleNamespace(device_type="")
        assert pl._safe_device_type(info, "") == ""

    def test_empty_detection_falls_back_to_vendor_map(self, monkeypatch):
        monkeypatch.setattr(pl, "get_device_type", lambda vendor: "xpu")
        info = SimpleNamespace(device_type="")
        assert pl._safe_device_type(info, "kunlunxin") == "xpu"

    def test_unknown_vendor_warns_and_returns_empty(self, caplog, monkeypatch):
        def _raise(vendor):
            raise ValueError(vendor)

        import vllm_fl.utils as utils

        monkeypatch.setattr(utils, "get_device_type", _raise)
        info = SimpleNamespace(device_type="")
        assert pl._safe_device_type(info, "no-such-vendor") == ""
        assert any("not in VENDOR_DEVICE_MAP" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# _use_flagcx
# ---------------------------------------------------------------------------


class TestUseFlagcx:
    def test_env_var_short_circuits_true(self, monkeypatch):
        monkeypatch.setenv("FLAGCX_PATH", "/tmp/flagcx")
        assert pl._use_flagcx("nvidia") is True

    def test_non_kunlunxin_without_env_is_false(self, monkeypatch):
        monkeypatch.delenv("FLAGCX_PATH", raising=False)
        assert pl._use_flagcx("nvidia") is False

    def test_kunlunxin_without_importable_flagcx_is_false(self, monkeypatch):
        monkeypatch.delenv("FLAGCX_PATH", raising=False)
        # Poison the flagcx import path.
        import builtins

        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if name.startswith("flagcx"):
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        assert pl._use_flagcx("kunlunxin") is False

    def test_kunlunxin_with_callable_library_is_true(self, monkeypatch):
        monkeypatch.delenv("FLAGCX_PATH", raising=False)
        import sys as _sys
        from types import ModuleType

        api = ModuleType("flagcx.api")
        api.FLAGCXLibrary = lambda: None
        flagcx = ModuleType("flagcx")
        monkeypatch.setitem(_sys.modules, "flagcx", flagcx)
        monkeypatch.setitem(_sys.modules, "flagcx.api", api)
        assert pl._use_flagcx("kunlunxin") is True


# ---------------------------------------------------------------------------
# PlatformFL.is_cuda_alike / is_cuda / is_rocm / sleep / musa / gcu
# ---------------------------------------------------------------------------


class TestVendorPredicates:
    @pytest.mark.parametrize(
        "vendor,device_type,expected",
        [
            ("iluvatar", "cuda", False),  # CoreX answers not-cuda-alike
            ("nvidia", "cuda", True),
            ("mthreads", "musa", True),  # musa is cuda-alike regardless of vendor
            ("hygon", "cuda", False),
            ("gcu", "gcu", True),
            ("enflame", "gcu", True),
            ("kunlunxin", "xpu", False),  # xpu is not cuda
        ],
    )
    def test_is_cuda_alike(self, platform_stub, vendor, device_type, expected):
        platform_stub.vendor_name = vendor
        platform_stub.device_type = device_type
        assert pl.PlatformFL.is_cuda_alike(platform_stub) is expected

    def test_is_cuda_requires_nvidia_and_cuda(self, platform_stub):
        platform_stub.vendor_name = "nvidia"
        platform_stub.device_type = "cuda"
        assert pl.PlatformFL.is_cuda(platform_stub) is True
        platform_stub.vendor_name = "iluvatar"
        assert pl.PlatformFL.is_cuda(platform_stub) is False

    def test_is_rocm_only_for_amd(self, platform_stub):
        platform_stub.vendor_name = "amd"
        assert pl.PlatformFL.is_rocm(platform_stub) is True
        platform_stub.vendor_name = "nvidia"
        assert pl.PlatformFL.is_rocm(platform_stub) is False

    def test_sleep_mode_only_for_nvidia(self, platform_stub):
        platform_stub.vendor_name = "nvidia"
        assert pl.PlatformFL.is_sleep_mode_available(platform_stub) is True
        platform_stub.vendor_name = "metax"
        assert pl.PlatformFL.is_sleep_mode_available(platform_stub) is False


# ---------------------------------------------------------------------------
# check_if_supports_dtype
# ---------------------------------------------------------------------------


class TestCheckIfSupportsDtype:
    def _make_cls_state(self, monkeypatch, capability, name):
        monkeypatch.setattr(pl.PlatformFL, "vendor_name", "nvidia", raising=False)
        monkeypatch.setattr(
            pl.PlatformFL,
            "has_device_capability",
            classmethod(lambda cls, floor: capability >= floor),
            raising=False,
        )
        monkeypatch.setattr(
            pl.PlatformFL,
            "get_device_capability",
            classmethod(
                lambda cls=None, device_id=0: SimpleNamespace(
                    as_version_str=lambda: f"{capability}.0"
                )
            ),
            raising=False,
        )
        monkeypatch.setattr(
            pl.PlatformFL,
            "get_device_name",
            classmethod(lambda cls, d=0: name),
            raising=False,
        )

    def test_bf16_below_sm80_raises(self, monkeypatch):
        import torch

        self._make_cls_state(monkeypatch, 75, "T4")
        with pytest.raises(ValueError, match="Bfloat16"):
            pl.PlatformFL.check_if_supports_dtype(torch.bfloat16)

    def test_bf16_on_sm80_passes(self, monkeypatch):
        import torch

        self._make_cls_state(monkeypatch, 80, "A100")
        pl.PlatformFL.check_if_supports_dtype(torch.bfloat16)  # no raise

    def test_fp16_always_passes(self, monkeypatch):
        import torch

        self._make_cls_state(monkeypatch, 75, "T4")
        pl.PlatformFL.check_if_supports_dtype(torch.float16)  # no raise


# ---------------------------------------------------------------------------
# Memory / device helpers
# ---------------------------------------------------------------------------


class TestDeviceHelpers:
    def test_get_current_memory_usage_reads_max_allocated(self, platform_stub):
        fn = platform_stub.torch_device_fn
        fn.max_memory_allocated = lambda device=None: 128.0
        value = pl.PlatformFL.get_current_memory_usage.__func__(platform_stub)
        assert value == 128.0
        names = [c[0] for c in fn.calls]
        assert "empty_cache" in names and "reset_peak_memory_stats" in names

    def test_set_device_initializes_context_for_nvidia(
        self, platform_stub, monkeypatch
    ):
        import torch

        platform_stub.vendor_name = "nvidia"
        seen = {}

        real_zeros = torch.zeros

        def fake_zeros(*shape, device=None):
            seen["device"] = device
            return real_zeros(*shape)

        monkeypatch.setattr(torch, "zeros", fake_zeros)
        pl.PlatformFL.set_device.__func__(platform_stub, "cuda:1")
        assert seen["device"] == "cuda:1"
        assert platform_stub.torch_device_fn.calls[0][0] == "set_device"

    def test_set_device_skips_context_for_others(self, platform_stub, monkeypatch):
        import torch

        platform_stub.vendor_name = "metax"
        called = []
        monkeypatch.setattr(torch, "zeros", lambda *a, device=None: called.append(1))
        pl.PlatformFL.set_device.__func__(platform_stub, "cuda:1")
        assert called == []

    def test_empty_cache_delegates(self, platform_stub):
        pl.PlatformFL.empty_cache.__func__(platform_stub)
        assert platform_stub.torch_device_fn.calls[-1][0] == "empty_cache"

    def test_get_device_name_returns_class_field(self, platform_stub):
        platform_stub.device_name = "H20"
        assert pl.PlatformFL.get_device_name.__func__(platform_stub) == "H20"

    def test_insert_blocks_to_device_copies_selected(self):
        import torch

        src = torch.arange(24, dtype=torch.float32).reshape(2, 2, 6)
        dst = torch.zeros(2, 2, 6)
        pl.PlatformFL.insert_blocks_to_device(
            src, dst, torch.tensor([1]), torch.tensor([0])
        )
        assert torch.equal(dst[:, 0], src[:, 1])

    def test_swap_out_blocks_to_host_moves_to_cpu(self):
        import torch

        src = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)
        dst = torch.zeros(1, 2, 6)
        pl.PlatformFL.swap_out_blocks_to_host(
            src, dst, torch.tensor([1]), torch.tensor([0])
        )
        assert torch.equal(dst[0, 0], src[0, 1])

    def test_get_device_total_memory_reads_properties(self, platform_stub):
        platform_stub.torch_device_fn.get_device_properties = lambda device_id: (
            SimpleNamespace(total_memory=64 * 1024**3)
        )
        assert pl.PlatformFL.get_device_total_memory.__func__(platform_stub) == (
            64 * 1024**3
        )

    def test_num_compute_units_reads_properties(self, platform_stub):
        platform_stub.torch_device_fn.get_device_properties = lambda device_id: (
            SimpleNamespace(multi_processor_count=132)
        )
        assert pl.PlatformFL.num_compute_units.__func__(platform_stub) == 132


# ---------------------------------------------------------------------------
# get_device_uuid
# ---------------------------------------------------------------------------


class TestGetDeviceUuid:
    def test_iluvatar_synthetic_uuid(self, platform_stub):
        platform_stub.device_type = "cuda"
        platform_stub.vendor_name = "iluvatar"
        assert pl.PlatformFL.get_device_uuid.__func__(platform_stub, 3) == "ILUVATAR-3"

    def test_npu_with_visible_devices_env(self, platform_stub, monkeypatch):
        platform_stub.device_type = "npu"
        monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6")
        assert pl.PlatformFL.get_device_uuid.__func__(platform_stub, 1) == "NPU-5"

    def test_npu_without_env_uses_index(self, platform_stub, monkeypatch):
        platform_stub.device_type = "npu"
        monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
        assert pl.PlatformFL.get_device_uuid.__func__(platform_stub, 2) == "NPU-2"

    def test_other_device_uses_type_prefix(self, platform_stub):
        platform_stub.device_type = "xpu"
        assert pl.PlatformFL.get_device_uuid.__func__(platform_stub, 0) == "xpu-0"


# ---------------------------------------------------------------------------
# get_device_capability
# ---------------------------------------------------------------------------


class TestGetDeviceCapability:
    def _stub(self, monkeypatch, device_type, torch_device_fn=None):
        if torch_device_fn is None:
            # The production fall-through reaches torch.cuda lazy init on
            # CPU-only hosts; keep the torch boundary explicit.
            torch_device_fn = SimpleNamespace(
                get_device_capability=lambda device_id: (9, 0)
            )
        stub = SimpleNamespace(device_type=device_type, torch_device_fn=torch_device_fn)
        return stub

    @staticmethod
    def _production_gdc(device_type=None, torch_device_fn=None):
        """Load get_device_capability fresh from the production source.

        WSL measurement sessions wrap the classmethod with a CUDA-less
        fallback (_safe_gdc); executing the source directly sidesteps any
        wrapper. The freshly-exec'd class resolves device_type at ITS import
        time (the host's), so patch the fresh class attributes for the
        device under test before returning the bound method.
        """
        import importlib.util as _ilu
        from pathlib import Path as _Path

        spec = _ilu.spec_from_file_location("_fl_platform_gdc_test", _Path(pl.__file__))
        module = _ilu.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception:
            pytest.skip("platform source cannot execute standalone")
        cls = module.PlatformFL
        if device_type is not None:
            cls.device_type = device_type
        if torch_device_fn is not None:
            cls.torch_device_fn = torch_device_fn
        return cls.get_device_capability

    def test_npu_returns_none(self, monkeypatch):
        gdc = self._production_gdc(device_type="npu")
        assert gdc(0) is None

    def test_ptpu_returns_none(self, monkeypatch):
        assert self._production_gdc(device_type="ptpu")(0) is None

    def test_txda_returns_none(self, monkeypatch):
        assert self._production_gdc(device_type="txda")(0) is None

    def test_gcu_without_torch_gcu_returns_none(self, monkeypatch):
        import torch

        stub = self._stub(monkeypatch, "gcu")
        # Some host shims (hygon vendor patch) attach torch.gcu regardless;
        # None clears both the attribute and the fall-through.
        monkeypatch.setattr(torch, "gcu", None, raising=False)
        assert self._production_gdc(device_type="gcu")(0) is None

    def test_gcu_with_capability(self, monkeypatch):
        import torch

        stub = self._stub(monkeypatch, "gcu")
        fake_gcu = SimpleNamespace(get_device_capability=lambda device_id: (2, 1))
        monkeypatch.setattr(torch, "gcu", fake_gcu, raising=False)
        cap = self._production_gdc(device_type="gcu")(0)
        assert (cap.major, cap.minor) == (2, 1)


# ---------------------------------------------------------------------------
# Backend / communicator selection
# ---------------------------------------------------------------------------


class TestBackendSelection:
    def test_punica_wrapper_is_upstream_gpu(self):
        assert (
            pl.PlatformFL.get_punica_wrapper()
            == "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"
        )

    def test_communicator_flagcx_default(self, platform_stub, monkeypatch, caplog):
        platform_stub.dist_backend = "flagcx"
        platform_stub.vendor_name = "kunlunxin"
        platform_stub.device_type = "xpu"
        monkeypatch.setattr(pl, "_metax_uses_v2_runner", lambda: False)
        path = pl.PlatformFL.get_device_communicator_cls.__func__(platform_stub)
        assert path.endswith("distributed.communicator.CommunicatorFL")

    def test_communicator_flagcx_metax_v2(self, platform_stub, monkeypatch):
        platform_stub.dist_backend = "flagcx"
        platform_stub.vendor_name = "metax"
        monkeypatch.setattr(pl, "_metax_uses_v2_runner", lambda: True)
        path = pl.PlatformFL.get_device_communicator_cls.__func__(platform_stub)
        assert path.endswith("metax_communicator.MetaxCommunicatorFL")

    def test_communicator_flagcx_amd(self, platform_stub, monkeypatch):
        platform_stub.dist_backend = "flagcx"
        platform_stub.vendor_name = "amd"
        platform_stub.device_type = "cuda"
        monkeypatch.setattr(pl, "_metax_uses_v2_runner", lambda: False)
        path = pl.PlatformFL.get_device_communicator_cls.__func__(platform_stub)
        assert path.endswith("cuda_flagcx_communicator.CudaFlagcxCommunicatorFL")

    def test_communicator_non_flagcx_returns_cuda(self, platform_stub):
        platform_stub.dist_backend = "nccl"
        path = pl.PlatformFL.get_device_communicator_cls.__func__(platform_stub)
        assert path.endswith("cuda_communicator.CudaCommunicator")

    def test_static_graph_wrapper_musa(self, platform_stub):
        platform_stub.device_type = "musa"
        path = pl.PlatformFL.get_static_graph_wrapper_cls.__func__(platform_stub)
        assert path.endswith("vendor.musa.graph.MUSAGraphWrapper")

    def test_static_graph_wrapper_metax(self, platform_stub):
        platform_stub.vendor_name = "metax"
        path = pl.PlatformFL.get_static_graph_wrapper_cls.__func__(platform_stub)
        assert path.endswith("compilation.graph.make_metax_graph_wrapper")

    def test_compile_backend_eager_for_npu_and_musa(self, platform_stub):
        platform_stub.device_type = "npu"
        assert pl.PlatformFL.get_compile_backend.__func__(platform_stub) == "eager"
        platform_stub.device_type = "musa"
        assert pl.PlatformFL.get_compile_backend.__func__(platform_stub) == "eager"

    def test_support_static_graph_mode_vendor_table(self, platform_stub):
        platform_stub.vendor_name = "sunrise"
        assert pl.PlatformFL.support_static_graph_mode.__func__(platform_stub) is True
        platform_stub.vendor_name = "no-such-vendor"
        assert pl.PlatformFL.support_static_graph_mode.__func__(platform_stub) is False

    def test_use_custom_allreduce_exclusions(self, platform_stub):
        for vendor in ("hygon", "amd"):
            platform_stub.vendor_name = vendor
            platform_stub.dist_backend = "nccl"
            assert pl.PlatformFL.use_custom_allreduce.__func__(platform_stub) is False
        platform_stub.vendor_name = "nvidia"
        platform_stub.dist_backend = "nccl"
        assert pl.PlatformFL.use_custom_allreduce.__func__(platform_stub) is True
        platform_stub.dist_backend = "flagcx"
        assert pl.PlatformFL.use_custom_allreduce.__func__(platform_stub) is False

    def test_use_custom_op_collectives_matrix(self, platform_stub):
        cases = [
            ("nvidia", "cuda", "nccl", True),
            ("thead", "ptpu", "tccl", True),
            ("iluvatar", "cuda", "nccl", True),
            ("enflame", "gcu", "eccl", True),
            ("mthreads", "musa", "mccl", True),
            ("mthreads", "musa", "flagcx", False),
            ("amd", "cuda", "flagcx", True),
            ("amd", "cuda", "rccl", False),
            ("metax", "maca", "flagcx", True),
            ("kunlunxin", "xpu", "flagcx", False),
        ]
        for vendor, dtype_, backend, expected in cases:
            platform_stub.vendor_name = vendor
            platform_stub.device_type = dtype_
            platform_stub.dist_backend = backend
            assert (
                pl.PlatformFL.use_custom_op_collectives.__func__(platform_stub)
                is expected
            ), (vendor, dtype_, backend)

    def test_supports_fp8_only_nvidia_sm89(self, platform_stub):
        platform_stub.vendor_name = "nvidia"
        platform_stub.has_device_capability = lambda floor: floor <= 89
        assert pl.PlatformFL.supports_fp8.__func__(platform_stub) is True
        platform_stub.vendor_name = "metax"
        assert pl.PlatformFL.supports_fp8.__func__(platform_stub) is False

    def test_opaque_attention_op_is_true(self):
        assert pl.PlatformFL.opaque_attention_op() is True

    def test_support_hybrid_kv_cache_is_true(self):
        assert pl.PlatformFL.support_hybrid_kv_cache() is True

    def test_check_runner_kv_caches_multi_layer_returns_none(self):
        assert pl.PlatformFL.check_runner_kv_caches_multi_layer() is None

    def test_is_integrated_gpu_is_false(self):
        assert pl.PlatformFL.is_integrated_gpu() is False


# ---------------------------------------------------------------------------
# _disable_rocm_native_kernels
# ---------------------------------------------------------------------------


class TestDisableRocmNativeKernels:
    def test_sets_skinny_gemm_off_when_missing(self, monkeypatch):
        monkeypatch.delenv("VLLM_ROCM_USE_SKINNY_GEMM", raising=False)
        # Force find_spec to report the extension absent.
        monkeypatch.setattr(
            pl.importlib.util, "find_spec", lambda name: None, raising=False
        )
        pl.PlatformFL._disable_rocm_native_kernels()
        import os

        assert os.environ.get("VLLM_ROCM_USE_SKINNY_GEMM") == "0"

    def test_keeps_explicit_override(self, monkeypatch):
        monkeypatch.setenv("VLLM_ROCM_USE_SKINNY_GEMM", "1")
        monkeypatch.setattr(
            pl.importlib.util, "find_spec", lambda name: None, raising=False
        )
        pl.PlatformFL._disable_rocm_native_kernels()
        import os

        assert os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] == "1"

    def test_noop_when_extension_present(self, monkeypatch):
        monkeypatch.delenv("VLLM_ROCM_USE_SKINNY_GEMM", raising=False)
        monkeypatch.setattr(
            pl.importlib.util,
            "find_spec",
            lambda name: SimpleNamespace() if name == "vllm._rocm_C" else None,
            raising=False,
        )
        pl.PlatformFL._disable_rocm_native_kernels()
        import os

        assert "VLLM_ROCM_USE_SKINNY_GEMM" not in os.environ


# ---------------------------------------------------------------------------
# manual_seed_all
# ---------------------------------------------------------------------------


class TestManualSeedAll:
    def test_uses_native_manual_seed_all_when_present(self, platform_stub):
        called = []
        platform_stub.torch_device_fn.manual_seed_all = lambda seed: called.append(seed)
        pl.PlatformFL.manual_seed_all.__func__(platform_stub, 7)
        assert called == [7]

    def test_falls_back_to_per_device_generators(self, platform_stub):
        seeds = []

        class _Gen:
            def manual_seed(self, seed):
                seeds.append(seed)

        class _Fn:
            device_count = lambda: 2
            _get_or_create_default_generator = lambda device_id: _Gen()

        platform_stub.torch_device_fn = _Fn

        pl.PlatformFL.manual_seed_all.__func__(platform_stub, 11)
        assert seeds == [11, 11]


# ---------------------------------------------------------------------------
# dist backend map
# ---------------------------------------------------------------------------


def test_dist_backend_dict_values():
    assert pl.dist_backend_dict == {
        "npu": "hccl",
        "cuda": "nccl",
        "musa": "mccl",
        "gcu": "eccl",
        "txda": "tccl",
    }
