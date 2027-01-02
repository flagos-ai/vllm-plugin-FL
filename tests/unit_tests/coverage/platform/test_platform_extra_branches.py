# Copyright (c) 2026 BAAI. All rights reserved.
"""Deep CPU branch coverage for the remaining ``vllm_fl.platform`` paths.

The existing platform suites cover the stateless predicates, the vendor
defaults hook and most of ``check_and_update_config``. The branches added
here are the ones they leave untouched:

* ``is_musa`` / ``is_gcu`` / ``supported_dtypes`` / pin-memory probing;
* the ``DeviceCapability``-less bfloat16 message;
* the NVML-backed ``get_device_uuid`` path;
* every vendor arm of ``import_kernels`` (metax, musa, txda, base fallback)
  and both arms of ``import_ir_kernels``;
* ``_align_hybrid_block_size`` for Ascend's dense hybrid cache;
* ``get_mla_prefill_backend_cls``;
* the generic ``get_vit_attn_backend`` capability fallback;
* the metax / amd / nvidia arms of ``get_default_ir_op_priority`` and all
  guard branches of ``_vllm_c_is_registered_provider``;
* ``is_fully_connected`` success and NVML failure paths;
* the remaining ``apply_config_platform_defaults`` and
  ``check_and_update_config`` gates (block-size defaults, mm-prefix LM,
  Kunlunxin align rejection and async scheduling, GCU arch probe, TXDA
  FlagCX world size, metax attention config, WideEP graph disabling).

Hosts with a real ``vllm`` wheel import the production module directly.
Hosts without one (the Windows measurement box) fabricate the minimal
``vllm`` surface — plus a FlagGems runtime stub so the real
``vllm_fl.utils.DeviceInfo`` can resolve — and then import the real plugin
source against it. Nothing is installed at collection time; every stub used
by a single test goes through ``monkeypatch``.
"""

import enum
import importlib
import importlib.util
import logging
import sys
from dataclasses import dataclass, field, fields
from types import ModuleType, SimpleNamespace

import pytest
import torch

# ---------------------------------------------------------------------------
# Fabricated vllm tree (used only when no real vllm wheel is installed)
# ---------------------------------------------------------------------------


class _LoggerAdapter:
    def __init__(self, name):
        self._logger = logging.getLogger(name)

    def __getattr__(self, name):
        return getattr(self._logger, name)

    def debug(self, *args, **kwargs):
        self._logger.debug(*args, **kwargs)

    def info(self, *args, **kwargs):
        self._logger.info(*args, **kwargs)

    def info_once(self, *args, **kwargs):
        self._logger.info(*args, **kwargs)

    def warning(self, *args, **kwargs):
        self._logger.warning(*args, **kwargs)

    def warning_once(self, *args, **kwargs):
        self._logger.warning(*args, **kwargs)

    def error(self, *args, **kwargs):
        self._logger.error(*args, **kwargs)

    def exception(self, *args, **kwargs):
        self._logger.exception(*args, **kwargs)


class _FakeCUDAGraphMode(enum.Enum):
    NONE = "none"
    PIECEWISE = "piecewise"
    FULL = "full"
    FULL_DECODE_ONLY = "full_decode_only"
    FULL_AND_PIECEWISE = "full_and_piecewise"

    def has_full_cudagraphs(self):
        return self in (
            _FakeCUDAGraphMode.FULL,
            _FakeCUDAGraphMode.FULL_DECODE_ONLY,
            _FakeCUDAGraphMode.FULL_AND_PIECEWISE,
        )

    def has_piecewise_cudagraphs(self):
        return self in (
            _FakeCUDAGraphMode.PIECEWISE,
            _FakeCUDAGraphMode.FULL_AND_PIECEWISE,
        )


class _FakeCompilationMode(enum.Enum):
    NONE = "none"
    VLLM_COMPILE = "vllm_compile"


class _FakeDeviceCapability:
    def __init__(self, major=0, minor=0):
        self.major = major
        self.minor = minor

    def as_version_str(self):
        return f"{self.major}.{self.minor}"


class _FakePlatformEnum(enum.Enum):
    OOT = "oot"


@dataclass
class _FakeIrOpPriorityConfig:
    rms_norm: list = field(default_factory=list)
    fused_add_rms_norm: list = field(default_factory=list)
    gelu_and_mul: list = field(default_factory=list)

    @classmethod
    def with_default(cls, default, **overrides):
        values = {item.name: list(default) for item in fields(cls)}
        values.update(overrides)
        return cls(**values)


class _FakePlatform:
    device_type = "cpu"
    vendor_name = ""

    @classmethod
    def import_kernels(cls):
        return None

    @classmethod
    def get_compile_backend(cls):
        return "inductor"

    @classmethod
    def _align_hybrid_block_size(cls, vllm_config, backend_cls):
        return None

    @classmethod
    def get_mla_prefill_backend_cls(cls, mla_selector_config):
        return "BASE"

    @classmethod
    def get_supported_vit_attn_backends(cls):
        return []

    @classmethod
    def get_vit_attn_backend(cls, head_size, dtype, backend=None):
        return "BASE"


class _FakeAttentionBackendEnum(enum.Enum):
    TORCH_SDPA = "TORCH_SDPA"
    FLASH_ATTN = "FLASH_ATTN"

    def get_class(self):
        class _Backend:
            @staticmethod
            def supports_head_size(head_size):
                return head_size > 0

            @staticmethod
            def supports_dtype(dtype):
                return dtype is not None

        return _Backend


class _FakeBackendModule:
    def set_torch_backend_device_fn(self, vendor_name):
        return None

    def gen_torch_device_object(self):
        return SimpleNamespace(
            empty_cache=lambda *a, **k: None,
            reset_peak_memory_stats=lambda *a, **k: None,
            max_memory_allocated=lambda *a, **k: 0,
            set_device=lambda *a, **k: None,
            manual_seed_all=lambda seed: None,
            device_count=lambda: 0,
            get_device_properties=lambda device_id: SimpleNamespace(
                total_memory=1, multi_processor_count=1
            ),
            get_device_capability=lambda device_id: (8, 0),
        )


def _install_platform_vllm_tree():
    entries: dict[str, ModuleType] = {}
    previous: dict[str, ModuleType | None] = {}

    def put(name, **attrs):
        if name not in previous:
            previous[name] = sys.modules.get(name)
        module = ModuleType(name)
        module.__path__ = []
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module
        entries[name] = module
        parent_name, _, leaf = name.rpartition(".")
        if parent_name:
            parent = sys.modules.get(parent_name)
            if parent is not None:
                setattr(parent, leaf, module)
        return module

    put("vllm")
    put("vllm.logger", init_logger=lambda name: _LoggerAdapter(name))
    put(
        "vllm.platforms",
        Platform=_FakePlatform,
        PlatformEnum=_FakePlatformEnum,
        current_platform=SimpleNamespace(),
    )
    put("vllm.platforms.interface", DeviceCapability=_FakeDeviceCapability)
    put(
        "vllm.config",
        CUDAGraphMode=_FakeCUDAGraphMode,
        CompilationMode=_FakeCompilationMode,
        VllmConfig=object,
        get_current_vllm_config_or_none=lambda: None,
    )
    put("vllm.config.compilation", CompilationMode=_FakeCompilationMode)
    put("vllm.config.kernel", IrOpPriorityConfig=_FakeIrOpPriorityConfig)
    put("vllm.envs", VLLM_USE_BREAKABLE_CUDAGRAPH=False)
    put("vllm.ir")
    put("vllm.ir.op", IrOp=type("IrOp", (), {"registry": {}}))
    put("vllm.ir.ops")
    put("vllm.v1")
    put("vllm.v1.attention")
    put("vllm.v1.attention.backends")
    put(
        "vllm.v1.attention.backends.registry",
        AttentionBackendEnum=_FakeAttentionBackendEnum,
    )
    put("vllm.v1.attention.backends.mla")
    put("vllm.v1.attention.backends.mla.prefill")
    put(
        "vllm.v1.attention.backends.mla.prefill.registry",
        MLAPrefillBackendEnum=SimpleNamespace(FLASH_ATTN="FLASH_ATTN"),
    )
    # Real vllm_fl.utils.DeviceInfo imports these at construction time.
    put("flag_gems")
    put(
        "flag_gems.runtime",
        backend=_FakeBackendModule(),
        device=SimpleNamespace(vendor_name="nvidia", name="cuda", dispatch_key="cuda"),
    )
    return entries, previous


@pytest.fixture(scope="module")
def platform_module():
    """Import ``vllm_fl.platform`` on real-vllm and stub-vllm hosts alike."""
    try:
        real_vllm = importlib.util.find_spec("vllm") is not None
    except (ImportError, ValueError):
        real_vllm = False
    if real_vllm:
        yield importlib.import_module("vllm_fl.platform")
        return
    entries, previous = _install_platform_vllm_tree()
    try:
        yield importlib.import_module("vllm_fl.platform")
    finally:
        for name in entries:
            sys.modules.pop(name, None)
        for name, previous_obj in previous.items():
            if previous_obj is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous_obj


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pin_platform(
    monkeypatch, module, *, device_type="cuda", vendor="nvidia", dist_backend="nccl"
):
    monkeypatch.setattr(module.PlatformFL, "device_type", device_type, raising=False)
    monkeypatch.setattr(module.PlatformFL, "vendor_name", vendor, raising=False)
    monkeypatch.setattr(module.PlatformFL, "dist_backend", dist_backend, raising=False)
    return module.PlatformFL


def _base_cls(module):
    return module.PlatformFL.__mro__[1]


def _config_enums():
    from vllm.config import CUDAGraphMode
    from vllm.config.compilation import CompilationMode

    return CUDAGraphMode, CompilationMode


def _install_stub(monkeypatch, name, **attrs):
    """Register a fabricated module plus any missing parent packages.

    Parents are only invented when absent; real packages are left intact.
    The leaf is also bound on its parent through monkeypatch so
    ``from package import leaf`` resolves the stub and the binding is undone
    with the rest of the test.
    """
    parts = name.split(".")
    for depth in range(1, len(parts)):
        parent = ".".join(parts[:depth])
        if sys.modules.get(parent) is None:
            fabricated = ModuleType(parent)
            fabricated.__path__ = []
            monkeypatch.setitem(sys.modules, parent, fabricated)
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    parent_name, _, leaf = name.rpartition(".")
    parent = sys.modules.get(parent_name) if parent_name else None
    if parent is not None:
        monkeypatch.setattr(parent, leaf, module, raising=False)
    return module


def _config(module, **overrides):
    """A VllmConfig-shaped namespace with every field the hook reads."""
    cuda_mode, compilation_mode = _config_enums()
    base = dict(
        is_mm_encoder_only=False,
        model_config=SimpleNamespace(
            is_hybrid=False,
            is_mm_prefix_lm=False,
            is_attention_free=False,
            use_mla=False,
            architecture="LlamaForCausalLM",
            disable_cascade_attn=False,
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
            all2all_backend="deepep_low_latency",
            disable_custom_all_reduce=False,
        ),
        scheduler_config=SimpleNamespace(
            is_multimodal_model=False,
            disable_chunked_mm_input=False,
            async_scheduling=False,
        ),
        compilation_config=SimpleNamespace(
            backend="eager",
            mode=compilation_mode.NONE,
            compile_sizes=None,
            cudagraph_mode=cuda_mode.NONE,
            inductor_compile_config={},
            cudagraph_capture_sizes=[1],
            max_cudagraph_capture_size=1,
            use_inductor_graph_partition=False,
            cudagraph_mm_encoder=False,
            splitting_ops=[],
        ),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _stub_metax_patches(monkeypatch, failures=None):
    calls = []

    def _ensure_patches():
        calls.append(1)
        return list(failures or [])

    _install_stub(
        monkeypatch,
        "vllm_fl.dispatch.backends.vendor.metax.patches",
        ensure_patches=_ensure_patches,
    )
    return calls


def _stub_attention_utils(monkeypatch):
    calls = []
    _install_stub(
        monkeypatch,
        "vllm_fl.attention.utils",
        patch_mm_encoder_attention=lambda: calls.append(1),
    )
    return calls


def _stub_ascend(monkeypatch, *, dense_fallback=False):
    calls = {"refresh": [], "compilation": [], "dense": []}

    _install_stub(
        monkeypatch,
        "vllm_fl.dispatch.backends.vendor.ascend.patches.ascend_glm_dsa",
        prepare_glm_dsa_dense_fallback=lambda model_config: (
            calls["dense"].append(model_config) or dense_fallback
        ),
    )
    _install_stub(
        monkeypatch,
        "vllm_fl.dispatch.backends.vendor.ascend.patch",
        refresh_block_size=lambda vllm_config: calls["refresh"].append(vllm_config),
    )
    _install_stub(
        monkeypatch,
        "vllm_fl.dispatch.backends.vendor.ascend.patches.compilation",
        _configure_ascend_compilation=lambda vllm_config: calls["compilation"].append(
            vllm_config
        ),
    )
    return calls


def _stub_gcu_impl(monkeypatch, arch):
    calls = []

    _install_stub(
        monkeypatch,
        "vllm_fl.dispatch.backends.vendor.gcu.compilation_config",
        configure_codegen_cache=lambda compilation_config: calls.append(
            ("codegen", compilation_config)
        ),
    )
    _install_stub(
        monkeypatch,
        "vllm_fl.dispatch.backends.vendor.gcu.impl.device_arch",
        get_gcu_arch=lambda: arch,
    )
    _install_stub(
        monkeypatch,
        "vllm_fl.dispatch.backends.vendor.gcu.impl.platform_config",
        adjust_compilation_config_for_gcu=lambda model_config, cc: calls.append(
            ("adjust", model_config, cc)
        ),
    )
    _stub_attention_utils(monkeypatch)
    return calls


# ---------------------------------------------------------------------------
# Stateless predicates
# ---------------------------------------------------------------------------


class TestSmallPredicates:
    def test_supported_dtypes_property(self, platform_module):
        prop = platform_module.PlatformFL.__dict__["supported_dtypes"]
        assert prop.fget(None) == [torch.bfloat16, torch.float16, torch.float32]

    @pytest.mark.parametrize("available", [True, False])
    def test_is_musa_follows_torch_runtime(
        self, platform_module, monkeypatch, available
    ):
        monkeypatch.setattr(
            torch,
            "musa",
            SimpleNamespace(is_available=lambda: available),
            raising=False,
        )
        assert platform_module.PlatformFL.is_musa(SimpleNamespace()) is available

    def test_is_musa_without_torch_musa(self, platform_module, monkeypatch):
        monkeypatch.delattr(torch, "musa", raising=False)
        assert platform_module.PlatformFL.is_musa(SimpleNamespace()) is False

    @pytest.mark.parametrize("available", [True, False])
    def test_is_gcu_follows_torch_runtime(
        self, platform_module, monkeypatch, available
    ):
        monkeypatch.setattr(
            torch,
            "gcu",
            SimpleNamespace(is_available=lambda: available),
            raising=False,
        )
        assert platform_module.PlatformFL.is_gcu(SimpleNamespace()) is available

    def test_is_gcu_without_torch_gcu(self, platform_module, monkeypatch):
        monkeypatch.delattr(torch, "gcu", raising=False)
        assert platform_module.PlatformFL.is_gcu(SimpleNamespace()) is False

    @pytest.mark.parametrize(
        "device_type,expected",
        [
            ("cuda", True),
            ("xpu", True),
            ("npu", True),
            ("musa", True),
            ("gcu", True),
            ("txda", False),
            ("ptpu", False),
        ],
    )
    def test_is_pin_memory_available(
        self, platform_module, monkeypatch, device_type, expected
    ):
        _pin_platform(monkeypatch, platform_module, device_type=device_type)
        assert platform_module.PlatformFL.is_pin_memory_available() is expected


# ---------------------------------------------------------------------------
# check_if_supports_dtype / get_device_uuid
# ---------------------------------------------------------------------------


class TestCheckIfSupportsDtypeExtra:
    def test_bf16_below_sm80_without_capability_names_gpu(
        self, platform_module, monkeypatch
    ):
        _pin_platform(monkeypatch, platform_module, vendor="nvidia")
        monkeypatch.setattr(
            platform_module.PlatformFL,
            "has_device_capability",
            classmethod(lambda cls, floor: False),
            raising=False,
        )
        monkeypatch.setattr(
            platform_module.PlatformFL,
            "get_device_capability",
            classmethod(lambda cls, device_id=0: None),
            raising=False,
        )
        monkeypatch.setattr(
            platform_module.PlatformFL,
            "get_device_name",
            classmethod(lambda cls, device_id=0: "MysteryGPU"),
        )
        with pytest.raises(ValueError) as excinfo:
            platform_module.PlatformFL.check_if_supports_dtype(torch.bfloat16)
        message = str(excinfo.value)
        assert "MysteryGPU" in message
        assert "does not have a compute capability" in message

    def test_non_nvidia_bf16_is_not_gated(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, vendor="metax")
        monkeypatch.setattr(
            platform_module.PlatformFL,
            "has_device_capability",
            classmethod(lambda cls, floor: False),
            raising=False,
        )
        platform_module.PlatformFL.check_if_supports_dtype(torch.bfloat16)


class TestGetDeviceUuidNvml:
    def _stub_pynvml(self, monkeypatch):
        calls = []

        module = ModuleType("pynvml")
        module.nvmlInit = lambda: calls.append("init")
        module.nvmlShutdown = lambda: calls.append("shutdown")

        def _handle(index):
            calls.append(("handle", index))
            return SimpleNamespace(index=index)

        module.nvmlDeviceGetHandleByIndex = _handle
        module.nvmlDeviceGetUUID = lambda handle: f"GPU-{handle.index}"
        monkeypatch.setitem(sys.modules, "pynvml", module)
        return calls

    def test_cuda_nvidia_reads_nvml_uuid(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        calls = self._stub_pynvml(monkeypatch)
        monkeypatch.setattr(
            platform_module.PlatformFL,
            "visible_device_id_to_physical_device_id",
            classmethod(lambda cls, device_id: device_id + 10),
            raising=False,
        )
        assert platform_module.PlatformFL.get_device_uuid(2) == "GPU-12"
        assert calls == ["init", ("handle", 12), "shutdown"]


# ---------------------------------------------------------------------------
# import_kernels / import_ir_kernels
# ---------------------------------------------------------------------------


class TestImportKernels:
    def _base_recorder(self, monkeypatch, module):
        calls = []
        monkeypatch.setattr(
            _base_cls(module),
            "import_kernels",
            classmethod(lambda cls: calls.append(1)),
        )
        return calls

    def test_metax_imports_modules_and_patches(
        self, platform_module, monkeypatch, caplog
    ):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="metax")
        base_calls = self._base_recorder(monkeypatch, platform_module)
        _install_stub(monkeypatch, "mcoplib")
        _install_stub(monkeypatch, "mcoplib._C")
        _install_stub(monkeypatch, "mcoplib._moe_C")
        _install_stub(monkeypatch, "vllm_fl.dispatch.backends.vendor.metax.patches")
        with caplog.at_level(logging.WARNING):
            platform_module.PlatformFL.import_kernels()
        assert base_calls == []
        assert not any("Failed to import" in r.message for r in caplog.records)

    def test_metax_missing_extension_warnings(
        self, platform_module, monkeypatch, caplog
    ):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="metax")
        self._base_recorder(monkeypatch, platform_module)
        monkeypatch.setitem(sys.modules, "mcoplib._C", None)
        monkeypatch.setitem(sys.modules, "mcoplib._moe_C", None)
        _install_stub(monkeypatch, "vllm_fl.dispatch.backends.vendor.metax.patches")
        with caplog.at_level(logging.WARNING):
            platform_module.PlatformFL.import_kernels()
        messages = [r.message for r in caplog.records]
        assert any("mcoplib._C" in message for message in messages)
        assert any("mcoplib._moe_C" in message for message in messages)

    def test_metax_patch_import_failure_warns(
        self, platform_module, monkeypatch, caplog
    ):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="metax")
        self._base_recorder(monkeypatch, platform_module)
        _install_stub(monkeypatch, "mcoplib._C")
        _install_stub(monkeypatch, "mcoplib._moe_C")
        monkeypatch.setitem(
            sys.modules,
            "vllm_fl.dispatch.backends.vendor.metax.patches",
            None,
        )
        with caplog.at_level(logging.WARNING):
            platform_module.PlatformFL.import_kernels()
        assert any("maca patches" in r.message for r in caplog.records)

    def test_musa_patches_applied(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="musa", vendor="nvidia")
        base_calls = self._base_recorder(monkeypatch, platform_module)
        applied = []
        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.musa.patch",
            apply_musa_patches=lambda: applied.append(1),
        )
        platform_module.PlatformFL.import_kernels()
        assert base_calls == [1]
        assert applied == [1]

    def test_musa_patch_failure_warns(self, platform_module, monkeypatch, caplog):
        _pin_platform(monkeypatch, platform_module, device_type="musa", vendor="nvidia")
        self._base_recorder(monkeypatch, platform_module)
        monkeypatch.setitem(
            sys.modules, "vllm_fl.dispatch.backends.vendor.musa.patch", None
        )
        with caplog.at_level(logging.WARNING):
            platform_module.PlatformFL.import_kernels()
        assert any("MUSA patches" in r.message for r in caplog.records)

    def test_txda_patches_applied(self, platform_module, monkeypatch):
        _pin_platform(
            monkeypatch, platform_module, device_type="txda", vendor="tsingmicro"
        )
        base_calls = self._base_recorder(monkeypatch, platform_module)
        applied = []
        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.txda.patch",
            apply_txda_patches=lambda: applied.append(1),
        )
        platform_module.PlatformFL.import_kernels()
        assert base_calls == [1]
        assert applied == [1]

    def test_txda_patch_failure_propagates(self, platform_module, monkeypatch):
        _pin_platform(
            monkeypatch, platform_module, device_type="txda", vendor="tsingmicro"
        )
        self._base_recorder(monkeypatch, platform_module)

        def _boom():
            raise RuntimeError("rollback")

        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.txda.patch",
            apply_txda_patches=_boom,
        )
        with pytest.raises(RuntimeError, match="rollback"):
            platform_module.PlatformFL.import_kernels()

    def test_other_vendor_defers_to_base(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        base_calls = self._base_recorder(monkeypatch, platform_module)
        platform_module.PlatformFL.import_kernels()
        assert base_calls == [1]


class TestImportIrKernels:
    def test_ptpu_imports_ir_ops(self, platform_module, monkeypatch):
        _pin_platform(
            monkeypatch, platform_module, device_type="ptpu", vendor="sunrise"
        )
        _install_stub(monkeypatch, "vllm.ir.ops")
        # A None entry makes the import fail: proves the kernels branch is
        # not taken for PTPU.
        monkeypatch.setitem(sys.modules, "vllm.kernels", None)
        platform_module.PlatformFL.import_ir_kernels()

    def test_other_device_imports_vllm_kernels(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        _install_stub(monkeypatch, "vllm.kernels")
        monkeypatch.setitem(sys.modules, "vllm.ir.ops", None)
        platform_module.PlatformFL.import_ir_kernels()


# ---------------------------------------------------------------------------
# _align_hybrid_block_size / get_mla_prefill_backend_cls
# ---------------------------------------------------------------------------


class TestAlignHybridBlockSize:
    def _base_recorder(self, monkeypatch, module):
        calls = []
        monkeypatch.setattr(
            _base_cls(module),
            "_align_hybrid_block_size",
            classmethod(
                lambda cls, vllm_config, backend_cls: calls.append(
                    (vllm_config, backend_cls)
                )
            ),
        )
        return calls

    def test_ascend_dense_hybrid_aligns_and_skips_base(
        self, platform_module, monkeypatch
    ):
        _pin_platform(monkeypatch, platform_module, device_type="npu", vendor="ascend")
        base_calls = self._base_recorder(monkeypatch, platform_module)
        aligned = []
        _install_stub(
            monkeypatch,
            "vllm_fl.kv_cache.ascend.hybrid",
            uses_dense_hybrid_cache=lambda model_config: True,
            align_hybrid_block_size=lambda vllm_config: aligned.append(vllm_config),
        )
        config = SimpleNamespace(model_config=SimpleNamespace())
        platform_module.PlatformFL._align_hybrid_block_size(config, "backend")
        assert aligned == [config]
        assert base_calls == []

    def test_ascend_non_dense_defers_to_base(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="npu", vendor="ascend")
        base_calls = self._base_recorder(monkeypatch, platform_module)
        _install_stub(
            monkeypatch,
            "vllm_fl.kv_cache.ascend.hybrid",
            uses_dense_hybrid_cache=lambda model_config: False,
            align_hybrid_block_size=lambda vllm_config: pytest.fail("must not align"),
        )
        config = SimpleNamespace(model_config=SimpleNamespace())
        platform_module.PlatformFL._align_hybrid_block_size(config, "backend")
        assert base_calls == [(config, "backend")]

    def test_non_ascend_defers_to_base(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        base_calls = self._base_recorder(monkeypatch, platform_module)
        config = SimpleNamespace(model_config=SimpleNamespace())
        platform_module.PlatformFL._align_hybrid_block_size(config, "backend")
        assert base_calls == [(config, "backend")]


class TestMlaPrefillBackendCls:
    def test_musa_returns_dense_sdpa_backend(self, platform_module, monkeypatch):
        _pin_platform(
            monkeypatch, platform_module, device_type="musa", vendor="mthreads"
        )
        marker = type("MusaSDPAMLAPrefillBackend", (), {})
        _install_stub(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.musa.mla_prefill",
            MusaSDPAMLAPrefillBackend=marker,
        )
        assert (
            platform_module.PlatformFL.get_mla_prefill_backend_cls(SimpleNamespace())
            is marker
        )

    def test_non_musa_defers_to_base(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        calls = []
        monkeypatch.setattr(
            _base_cls(platform_module),
            "get_mla_prefill_backend_cls",
            classmethod(lambda cls, config: calls.append(config) or "BASE"),
            raising=False,
        )
        config = SimpleNamespace()
        assert platform_module.PlatformFL.get_mla_prefill_backend_cls(config) == "BASE"
        assert calls == [config]


# ---------------------------------------------------------------------------
# get_vit_attn_backend generic capability fallback
# ---------------------------------------------------------------------------


class TestVitAttnGenericFallback:
    def _patch_mm(self, monkeypatch):
        return _stub_attention_utils(monkeypatch)

    def _pin_capability(self, monkeypatch, module, capability):
        monkeypatch.setattr(
            module.PlatformFL,
            "get_device_capability",
            classmethod(lambda cls, device_id=0: capability),
        )

    def _patch_backend_class(self, monkeypatch, module, backend_cls):
        enum_cls = module.AttentionBackendEnum
        monkeypatch.setattr(enum_cls.FLASH_ATTN, "get_class", lambda: backend_cls)
        return enum_cls

    def test_supported_shape_selects_flash_attn(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        patched = self._patch_mm(monkeypatch)
        self._pin_capability(monkeypatch, platform_module, SimpleNamespace(major=8))

        class _Backend:
            @staticmethod
            def supports_head_size(head_size):
                return head_size == 64

            @staticmethod
            def supports_dtype(dtype):
                return dtype is torch.bfloat16

        enum_cls = self._patch_backend_class(monkeypatch, platform_module, _Backend)
        result = platform_module.PlatformFL.get_vit_attn_backend(64, torch.bfloat16)
        assert result is enum_cls.FLASH_ATTN
        assert patched == [1]

    def test_unsupported_head_size_falls_back_to_sdpa(
        self, platform_module, monkeypatch
    ):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        self._patch_mm(monkeypatch)
        self._pin_capability(monkeypatch, platform_module, SimpleNamespace(major=9))

        class _Backend:
            @staticmethod
            def supports_head_size(head_size):
                return False

            @staticmethod
            def supports_dtype(dtype):
                return True

        enum_cls = self._patch_backend_class(monkeypatch, platform_module, _Backend)
        result = platform_module.PlatformFL.get_vit_attn_backend(64, torch.float16)
        assert result is enum_cls.TORCH_SDPA

    def test_import_error_falls_back_to_sdpa(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        self._patch_mm(monkeypatch)
        self._pin_capability(monkeypatch, platform_module, SimpleNamespace(major=8))
        enum_cls = platform_module.AttentionBackendEnum

        def _raising():
            raise ImportError("no kernel")

        monkeypatch.setattr(enum_cls.FLASH_ATTN, "get_class", _raising)
        result = platform_module.PlatformFL.get_vit_attn_backend(64, torch.bfloat16)
        assert result is enum_cls.TORCH_SDPA

    def test_low_capability_falls_back_to_sdpa(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        self._patch_mm(monkeypatch)
        self._pin_capability(monkeypatch, platform_module, SimpleNamespace(major=7))
        enum_cls = platform_module.AttentionBackendEnum
        monkeypatch.setattr(
            enum_cls.FLASH_ATTN,
            "get_class",
            lambda: pytest.fail("must not probe below sm80"),
        )
        result = platform_module.PlatformFL.get_vit_attn_backend(64, torch.bfloat16)
        assert result is enum_cls.TORCH_SDPA


# ---------------------------------------------------------------------------
# get_default_ir_op_priority / _vllm_c_is_registered_provider
# ---------------------------------------------------------------------------


class _IrOpBase:
    registry: dict = {}


def _stub_ir_registry(monkeypatch, impls_by_field):
    module = _install_stub(
        monkeypatch,
        "vllm.ir.op",
        IrOp=type("IrOp", (_IrOpBase,), {"registry": {}}),
    )
    ir_ops = _install_stub(monkeypatch, "vllm.ir.ops")
    for name, impls in impls_by_field.items():
        op = SimpleNamespace(impls=list(impls))
        setattr(ir_ops, name, op)
        module.IrOp.registry[name] = op
    _install_stub(
        monkeypatch,
        "vllm.config.kernel",
        IrOpPriorityConfig=_FakeIrOpPriorityConfig,
    )
    return module


class TestGetDefaultIrOpPriorityExtra:
    def _cfg(self, backend, mode):
        _, compilation_mode = _config_enums()
        mode_value = (
            compilation_mode.NONE if mode == "none" else compilation_mode.VLLM_COMPILE
        )
        return SimpleNamespace(
            compilation_config=SimpleNamespace(backend=backend, mode=mode_value)
        )

    def test_metax_filters_registered_impls(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="metax")
        _stub_ir_registry(
            monkeypatch,
            {
                "rms_norm": ["vllm_c", "native"],
                "fused_add_rms_norm": ["native"],
                "gelu_and_mul": [],
            },
        )
        priority = platform_module.PlatformFL.get_default_ir_op_priority(
            self._cfg("eager", "none")
        )
        assert priority.rms_norm == ["vllm_c", "native"]
        assert priority.fused_add_rms_norm == ["native"]
        assert priority.gelu_and_mul == []

    def test_metax_inductor_prefers_native(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="metax")
        _stub_ir_registry(
            monkeypatch,
            {
                "rms_norm": ["vllm_c", "native"],
                "fused_add_rms_norm": ["native"],
                "gelu_and_mul": [],
            },
        )
        priority = platform_module.PlatformFL.get_default_ir_op_priority(
            self._cfg("inductor", "compile")
        )
        assert priority.rms_norm == ["native"]

    def test_nvidia_uses_vllm_c_when_available(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        _stub_ir_registry(monkeypatch, {})
        monkeypatch.setattr(platform_module, "_vllm_c_available", lambda: True)
        priority = platform_module.PlatformFL.get_default_ir_op_priority(
            self._cfg("eager", "none")
        )
        assert priority.rms_norm == ["vllm_c", "native"]
        assert priority.fused_add_rms_norm == ["vllm_c", "native"]

    def test_nvidia_native_only_without_vllm_c(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        _stub_ir_registry(monkeypatch, {})
        monkeypatch.setattr(platform_module, "_vllm_c_available", lambda: False)
        priority = platform_module.PlatformFL.get_default_ir_op_priority(
            self._cfg("eager", "none")
        )
        assert priority.rms_norm == ["native"]

    def test_amd_consults_registered_providers(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="amd")
        _stub_ir_registry(monkeypatch, {})
        monkeypatch.setattr(
            platform_module.PlatformFL,
            "_vllm_c_is_registered_provider",
            staticmethod(lambda: True),
        )
        priority = platform_module.PlatformFL.get_default_ir_op_priority(
            self._cfg("eager", "none")
        )
        assert priority.rms_norm == ["vllm_c", "native"]

    def test_amd_unregistered_providers_stay_native(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="amd")
        _stub_ir_registry(monkeypatch, {})
        monkeypatch.setattr(
            platform_module.PlatformFL,
            "_vllm_c_is_registered_provider",
            staticmethod(lambda: False),
        )
        priority = platform_module.PlatformFL.get_default_ir_op_priority(
            self._cfg("eager", "none")
        )
        assert priority.rms_norm == ["native"]

    def test_inductor_never_requests_vllm_c(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="nvidia")
        _stub_ir_registry(monkeypatch, {})
        monkeypatch.setattr(
            platform_module,
            "_vllm_c_available",
            lambda: pytest.fail("inductor mode must not probe vllm._C"),
        )
        priority = platform_module.PlatformFL.get_default_ir_op_priority(
            self._cfg("inductor", "compile")
        )
        assert priority.rms_norm == ["native"]


class TestVllmCRegisteredProviderExtra:
    def _install(self, monkeypatch, ops_module_attrs, config_cls=None):
        config_cls = config_cls or _FakeIrOpPriorityConfig
        op_module = _install_stub(monkeypatch, "vllm.ir.op", IrOp=type("IrOp", (), {}))
        ops_module = _install_stub(monkeypatch, "vllm.ir.ops")
        for name, value in ops_module_attrs.items():
            setattr(ops_module, name, value)
        _install_stub(monkeypatch, "vllm.config.kernel", IrOpPriorityConfig=config_cls)
        return op_module

    def _op(self, ir_op, impls):
        return ir_op.IrOp(), SimpleNamespace(impls=impls)

    def test_all_providers_registered(self, platform_module, monkeypatch):
        op_module = self._install(monkeypatch, {})
        for name in ("rms_norm", "fused_add_rms_norm", "gelu_and_mul"):
            setattr(
                sys.modules["vllm.ir.ops"],
                name,
                _impl_holder(op_module, ["vllm_c"]),
            )
        assert platform_module.PlatformFL._vllm_c_is_registered_provider() is True

    def test_one_missing_vllm_c_returns_false(self, platform_module, monkeypatch):
        op_module = self._install(monkeypatch, {})
        for name in ("rms_norm", "fused_add_rms_norm", "gelu_and_mul"):
            impls = ["native"] if name == "gelu_and_mul" else ["vllm_c"]
            setattr(
                sys.modules["vllm.ir.ops"],
                name,
                _impl_holder(op_module, impls),
            )
        assert platform_module.PlatformFL._vllm_c_is_registered_provider() is False

    def test_non_ir_op_attribute_returns_false(self, platform_module, monkeypatch):
        self._install(monkeypatch, {})
        for name in ("rms_norm", "fused_add_rms_norm", "gelu_and_mul"):
            setattr(sys.modules["vllm.ir.ops"], name, object())
        assert platform_module.PlatformFL._vllm_c_is_registered_provider() is False

    def test_raising_impls_returns_false(self, platform_module, monkeypatch):
        op_module = self._install(monkeypatch, {})

        class _RaisingImpls:
            @property
            def impls(self):
                raise RuntimeError("boom")

        sys.modules["vllm.ir.ops"].rms_norm = op_module.IrOp()
        sys.modules["vllm.ir.ops"].fused_add_rms_norm = op_module.IrOp()
        sys.modules["vllm.ir.ops"].gelu_and_mul = _RaisingImpls()
        assert platform_module.PlatformFL._vllm_c_is_registered_provider() is False

    def test_non_dataclass_config_returns_false(self, platform_module, monkeypatch):
        self._install(monkeypatch, {}, config_cls=object)
        assert platform_module.PlatformFL._vllm_c_is_registered_provider() is False

    def test_empty_config_returns_false(self, platform_module, monkeypatch):
        @dataclass
        class _EmptyConfig:
            pass

        self._install(monkeypatch, {}, config_cls=_EmptyConfig)
        assert platform_module.PlatformFL._vllm_c_is_registered_provider() is False


def _impl_holder(op_module, impls):
    holder = op_module.IrOp()
    holder.impls = list(impls)
    return holder


# ---------------------------------------------------------------------------
# is_fully_connected
# ---------------------------------------------------------------------------


class TestIsFullyConnected:
    def _stub(self, monkeypatch, statuses=None, p2p_failure=False, init_error=None):
        calls = []

        class _NVMLError(Exception):
            pass

        module = ModuleType("pynvml")
        module.NVML_P2P_CAPS_INDEX_NVLINK = 3
        module.NVML_P2P_STATUS_OK = 0
        module.NVMLError = _NVMLError

        def _init():
            if init_error is not None:
                raise init_error
            calls.append("init")

        def _handle(index):
            calls.append(("handle", index))
            return SimpleNamespace(index=index)

        def _p2p(handle, peer, caps):
            calls.append(("p2p", handle.index, peer.index))
            if p2p_failure:
                raise _NVMLError("no nvlink")
            return (statuses or {}).get((handle.index, peer.index), 0)

        module.nvmlInit = _init
        module.nvmlDeviceGetHandleByIndex = _handle
        module.nvmlDeviceGetP2PStatus = _p2p
        monkeypatch.setitem(sys.modules, "pynvml", module)
        return calls

    def test_fully_connected_true(self, platform_module, monkeypatch):
        calls = self._stub(monkeypatch)
        assert platform_module.PlatformFL.is_fully_connected([0, 1]) is True
        assert calls == [
            "init",
            ("handle", 0),
            ("handle", 1),
            ("p2p", 0, 1),
        ]

    def test_bad_link_returns_false(self, platform_module, monkeypatch):
        self._stub(monkeypatch, statuses={(0, 1): 1})
        assert platform_module.PlatformFL.is_fully_connected([0, 1]) is False

    def test_nvml_p2p_error_logs_and_returns_false(
        self, platform_module, monkeypatch, caplog
    ):
        calls = self._stub(monkeypatch, p2p_failure=True)
        with caplog.at_level(logging.ERROR):
            result = platform_module.PlatformFL.is_fully_connected([0, 1])
        assert result is False
        assert calls[:1] == ["init"]
        assert any("NVLink detection failed" in r.message for r in caplog.records)

    def test_nvml_init_failure_returns_false(self, platform_module, monkeypatch):
        self._stub(monkeypatch, init_error=RuntimeError("driver missing"))
        assert platform_module.PlatformFL.is_fully_connected([0, 1]) is False


# ---------------------------------------------------------------------------
# apply_config_platform_defaults remaining branches
# ---------------------------------------------------------------------------


class TestApplyConfigDefaultsExtra:
    def _metax_config(self, mode=None, **cc_overrides):
        _, compilation_mode = _config_enums()
        cuda_mode, _ = _config_enums()
        compilation_config = SimpleNamespace(
            mode=compilation_mode.VLLM_COMPILE if mode is None else mode,
            backend="",
            cudagraph_mode=None,
            cudagraph_capture_sizes=None,
            use_inductor_graph_partition=False,
        )
        for key, value in cc_overrides.items():
            setattr(compilation_config, key, value)
        return SimpleNamespace(
            compilation_config=compilation_config,
            parallel_config=SimpleNamespace(use_ubatching=False),
            optimization_level=1,
            model_config=SimpleNamespace(enforce_eager=False),
        ), cuda_mode

    def test_missing_compilation_config_returns_after_patches(
        self, platform_module, monkeypatch
    ):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="metax")
        calls = _stub_metax_patches(monkeypatch, failures=["patch_a"])
        config = SimpleNamespace(compilation_config=None)
        platform_module.PlatformFL.apply_config_platform_defaults(config)
        assert calls == [1]

    def test_preset_capture_sizes_are_kept(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="metax")
        _stub_metax_patches(monkeypatch)
        config, cuda_mode = self._metax_config(
            cudagraph_capture_sizes=[2, 4],
            cudagraph_mm_encoder=True,
            pass_config=SimpleNamespace(fuse_rope_kvcache_cat_mla=True),
        )
        platform_module.PlatformFL.apply_config_platform_defaults(config)
        assert config.compilation_config.cudagraph_capture_sizes == [2, 4]
        assert config.compilation_config.cudagraph_mode == cuda_mode.PIECEWISE
        assert config.compilation_config.cudagraph_mm_encoder is False
        assert config.compilation_config.pass_config.fuse_rope_kvcache_cat_mla is False

    def test_optional_graph_fields_absent(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="metax")
        _stub_metax_patches(monkeypatch)
        config, cuda_mode = self._metax_config()
        platform_module.PlatformFL.apply_config_platform_defaults(config)
        compilation_config = config.compilation_config
        assert compilation_config.cudagraph_mode == cuda_mode.PIECEWISE
        assert not hasattr(compilation_config, "cudagraph_mm_encoder")
        assert not hasattr(compilation_config, "pass_config")


# ---------------------------------------------------------------------------
# check_and_update_config remaining branches
# ---------------------------------------------------------------------------


class TestCheckAndUpdateConfigExtra:
    def test_npu_block_size_default(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="npu", vendor="ascend")
        calls = _stub_ascend(monkeypatch)
        config = _config(platform_module)
        config.cache_config.block_size = None
        platform_module.PlatformFL.check_and_update_config(config)
        assert config.cache_config.block_size == 128
        assert calls["refresh"] == [config]
        assert calls["compilation"] == [config]

    def test_kunlunxin_block_size_default(self, platform_module, monkeypatch):
        _pin_platform(
            monkeypatch, platform_module, device_type="cuda", vendor="kunlunxin"
        )
        config = _config(platform_module)
        config.cache_config.block_size = None
        platform_module.PlatformFL.check_and_update_config(config)
        assert config.cache_config.block_size == 128

    def test_musa_block_size_default(self, platform_module, monkeypatch):
        _pin_platform(
            monkeypatch, platform_module, device_type="musa", vendor="mthreads"
        )
        config = _config(platform_module)
        config.cache_config.block_size = None
        platform_module.PlatformFL.check_and_update_config(config)
        assert config.cache_config.block_size == 64
        assert (
            config.compilation_config.inductor_compile_config["combo_kernels"] is False
        )

    def test_default_block_size_is_16(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module)
        config = _config(platform_module)
        config.cache_config.block_size = None
        platform_module.PlatformFL.check_and_update_config(config)
        assert config.cache_config.block_size == 16

    def test_mm_prefix_lm_disables_chunked_mm_input(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module)
        config = _config(platform_module)
        config.model_config.is_mm_prefix_lm = True
        config.scheduler_config.is_multimodal_model = True
        platform_module.PlatformFL.check_and_update_config(config)
        assert config.scheduler_config.disable_chunked_mm_input is True

    def test_kunlunxin_align_speculative_rejected(self, platform_module, monkeypatch):
        _pin_platform(
            monkeypatch, platform_module, device_type="cuda", vendor="kunlunxin"
        )
        config = _config(platform_module)
        config.speculative_config = SimpleNamespace()
        config.model_config.is_hybrid = True
        config.cache_config.mamba_cache_mode = "align"
        with pytest.raises(ValueError, match="Mamba"):
            platform_module.PlatformFL.check_and_update_config(config)

    def test_gcu400_uses_fl_worker(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="gcu", vendor="enflame")
        calls = _stub_gcu_impl(monkeypatch, "gcu400")
        config = _config(platform_module)
        platform_module.PlatformFL.check_and_update_config(config)
        assert config.parallel_config.worker_cls == "vllm_fl.worker.worker.WorkerFL"
        assert config.parallel_config.disable_custom_all_reduce is True
        assert any(call[0] == "adjust" for call in calls)

    def test_gcu_unknown_arch_raises(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="gcu", vendor="enflame")
        _stub_gcu_impl(monkeypatch, None)
        config = _config(platform_module)
        with pytest.raises(RuntimeError, match="architecture probe failed"):
            platform_module.PlatformFL.check_and_update_config(config)

    def test_txda_world_size_across_dp_passes(self, platform_module, monkeypatch):
        _pin_platform(
            monkeypatch,
            platform_module,
            device_type="txda",
            vendor="tsingmicro",
            dist_backend="flagcx",
        )
        config = _config(platform_module)
        config.parallel_config.world_size_across_dp = 2
        platform_module.PlatformFL.check_and_update_config(config)
        assert config.parallel_config.disable_custom_all_reduce is True

    def test_metax_attention_config_normalized(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module, device_type="cuda", vendor="metax")
        marker = "FLASH_ATTN"
        _install_stub(
            monkeypatch,
            "vllm.v1.attention.backends.mla.prefill.registry",
            MLAPrefillBackendEnum=SimpleNamespace(FLASH_ATTN=marker),
        )
        config = _config(platform_module)
        config.attention_config = SimpleNamespace(
            use_trtllm_attention=True, mla_prefill_backend=None
        )
        platform_module.PlatformFL.check_and_update_config(config)
        assert config.model_config.disable_cascade_attn is True
        assert config.attention_config.use_trtllm_attention is False
        assert config.attention_config.mla_prefill_backend == marker

    def test_kunlunxin_async_scheduling_disabled(
        self, platform_module, monkeypatch, caplog
    ):
        _pin_platform(
            monkeypatch, platform_module, device_type="cuda", vendor="kunlunxin"
        )
        config = _config(platform_module)
        config.scheduler_config.async_scheduling = True
        with caplog.at_level(logging.WARNING):
            platform_module.PlatformFL.check_and_update_config(config)
        assert config.scheduler_config.async_scheduling is False
        assert any("disabling async scheduling" in r.message for r in caplog.records)

    def test_wideep_disables_cudagraphs(self, platform_module, monkeypatch):
        _pin_platform(monkeypatch, platform_module)
        cuda_mode, _ = _config_enums()
        non_none = next(mode for mode in cuda_mode if mode is not cuda_mode.NONE)
        config = _config(platform_module)
        config.parallel_config.all2all_backend = "deepep_high_throughput"
        config.parallel_config.data_parallel_size = 2
        config.compilation_config.cudagraph_mode = non_none
        platform_module.PlatformFL.check_and_update_config(config)
        assert config.compilation_config.cudagraph_mode is cuda_mode.NONE

    def test_npu_glm_dense_fallback_revalidates(
        self, platform_module, monkeypatch, caplog
    ):
        _pin_platform(monkeypatch, platform_module, device_type="npu", vendor="ascend")
        calls = _stub_ascend(monkeypatch, dense_fallback=True)
        verified = []
        config = _config(platform_module)
        config.model_config.verify_with_parallel_config = verified.append
        with caplog.at_level(logging.WARNING):
            platform_module.PlatformFL.check_and_update_config(config)
        assert calls["dense"] == [config.model_config]
        assert verified == [config.parallel_config]
        assert any("dense attention for GLM DSA" in r.message for r in caplog.records)
