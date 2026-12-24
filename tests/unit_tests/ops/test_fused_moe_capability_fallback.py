# Copyright (c) 2025 BAAI. All rights reserved.

"""CPU-only unit tests for OOT fused_moe blacklist linkage, capability gating,
and native vLLM MoE fallback (Issue #745)."""

from __future__ import annotations

import importlib.util
import sys
import types
from enum import Enum
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_modules_with_stubs():
    """Load custom_ops and fused_moe_utils in isolation without GPU/torch."""
    saved_modules = dict(sys.modules)

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
        return mod

    # Minimal torch stub
    torch_mod = _pkg("torch")
    torch_mod.Tensor = object

    # Minimal vllm stubs
    _pkg("vllm")
    envs_mod = types.ModuleType("vllm.envs")
    envs_mod.is_set = lambda name: False
    envs_mod.VLLM_ROCM_USE_AITER = False
    envs_mod.VLLM_ROCM_USE_AITER_MOE = False
    sys.modules["vllm.envs"] = envs_mod

    logger_mod = types.ModuleType("vllm.logger")

    class _DummyLogger:
        def __init__(self):
            self.infos: list[str] = []
            self.warnings: list[str] = []
            self.debugs: list[str] = []

        def info(self, msg, *args):
            self.infos.append(msg % args if args else str(msg))

        def info_once(self, msg, *args):
            self.infos.append(msg % args if args else str(msg))

        def warning(self, msg, *args):
            self.warnings.append(msg % args if args else str(msg))

        def warning_once(self, msg, *args):
            self.warnings.append(msg % args if args else str(msg))

        def debug(self, msg, *args):
            self.debugs.append(msg % args if args else str(msg))

        def debug_once(self, msg, *args):
            self.debugs.append(msg % args if args else str(msg))

    logger_mod.init_logger = lambda name: _DummyLogger()
    sys.modules["vllm.logger"] = logger_mod

    _pkg("vllm.platforms")
    platforms_mod = sys.modules["vllm.platforms"]

    class _DummyPlatform:
        device_type = "cuda"
        vendor_name = "nvidia"
        dist_backend = "nccl"

        def is_cpu(self):
            return False

        def is_tpu(self):
            return False

        def is_rocm(self):
            return False

        def is_cuda(self):
            return True

        def is_xpu(self):
            return False

        def is_out_of_tree(self):
            return True

    platforms_mod.current_platform = _DummyPlatform()

    _pkg("vllm.triton_utils")
    sys.modules["vllm.triton_utils"].tl = types.SimpleNamespace(
        bfloat16="bf16", float16="fp16", float32="fp32"
    )

    _pkg("vllm.model_executor")
    custom_op_mod = types.ModuleType("vllm.model_executor.custom_op")

    class CustomOp:
        registered: list[tuple[type, str]] = []

        @classmethod
        def register_oot(cls, _decorated_op_cls, name):
            cls.registered.append((_decorated_op_cls, name))

    class PluggableLayer:
        registered: list[tuple[type, str]] = []

        @classmethod
        def register_oot(cls, _decorated_layer_cls, name):
            cls.registered.append((_decorated_layer_cls, name))

    custom_op_mod.CustomOp = CustomOp
    custom_op_mod.PluggableLayer = PluggableLayer
    sys.modules["vllm.model_executor.custom_op"] = custom_op_mod

    _pkg("vllm.model_executor.layers")
    fused_moe_pkg = _pkg("vllm.model_executor.layers.fused_moe")

    def _native_fused_moe_factory(*args, **kwargs):
        return "native"

    fused_moe_pkg.FusedMoE = _native_fused_moe_factory
    layer_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.layer")
    layer_mod.FusedMoE = _native_fused_moe_factory
    sys.modules["vllm.model_executor.layers.fused_moe.layer"] = layer_mod

    mk_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.modular_kernel")

    class FusedMoEActivationFormat(Enum):
        Standard = "standard"
        BatchedExperts = "batched"

    class FusedMoEExperts:
        pass

    mk_mod.FusedMoEActivationFormat = FusedMoEActivationFormat
    mk_mod.FusedMoEExperts = FusedMoEExperts
    mk_mod.ExpertTokensMetadata = object
    sys.modules["vllm.model_executor.layers.fused_moe.modular_kernel"] = mk_mod

    act_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.activation")

    class MoEActivation(Enum):
        SILU = "silu"

    act_mod.MoEActivation = MoEActivation
    sys.modules["vllm.model_executor.layers.fused_moe.activation"] = act_mod

    cfg_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.config")
    cfg_mod.FusedMoEConfig = object
    sys.modules["vllm.model_executor.layers.fused_moe.config"] = cfg_mod

    _pkg("vllm.model_executor.layers.fused_moe.experts")
    triton_moe_mod = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.experts.triton_moe"
    )

    class NativeTritonExperts(FusedMoEExperts):
        supported_result: tuple[bool, str | None] = (True, None)

        @classmethod
        def is_supported_config(cls, self_cls, config, *args, **kwargs):
            return cls.supported_result

    class NativeBatchedTritonExperts(FusedMoEExperts):
        @classmethod
        def is_supported_config(cls, self_cls, config, *args, **kwargs):
            return True, None

    triton_moe_mod.TritonExperts = NativeTritonExperts
    sys.modules["vllm.model_executor.layers.fused_moe.experts.triton_moe"] = (
        triton_moe_mod
    )

    fm_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.fused_moe")
    fm_mod.try_get_optimal_moe_config = lambda *a, **kw: {}
    sys.modules["vllm.model_executor.layers.fused_moe.fused_moe"] = fm_mod

    _pkg("vllm.model_executor.layers.fused_moe.oracle")
    oracle_mod = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.oracle.unquantized"
    )

    class UnquantizedMoeBackend(Enum):
        CPU = "cpu"
        TPU = "tpu"
        XPU = "xpu"
        AITER = "aiter"
        FLASHINFER_TRTLLM = "flashinfer_trtllm"
        FLASHINFER_CUTLASS = "flashinfer_cutlass"
        TRITON = "triton"
        BATCHED_TRITON = "batched_triton"

    class UnsupportedBackend(FusedMoEExperts):
        @classmethod
        def is_supported_config(cls, self_cls, config, *args, **kwargs):
            return False, "not available"

    def backend_to_kernel_cls(backend):
        if backend == UnquantizedMoeBackend.TRITON:
            return NativeTritonExperts
        if backend == UnquantizedMoeBackend.BATCHED_TRITON:
            return NativeBatchedTritonExperts
        return UnsupportedBackend

    oracle_mod.UnquantizedMoeBackend = UnquantizedMoeBackend
    oracle_mod.backend_to_kernel_cls = backend_to_kernel_cls
    oracle_mod.map_unquantized_backend = lambda name: UnquantizedMoeBackend(name)
    oracle_mod.select_unquantized_moe_backend = None
    sys.modules["vllm.model_executor.layers.fused_moe.oracle.unquantized"] = oracle_mod

    method_mod = types.ModuleType(
        "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method"
    )
    method_mod.select_unquantized_moe_backend = None
    sys.modules[
        "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method"
    ] = method_mod

    fm_utils_mod = types.ModuleType("vllm.model_executor.layers.fused_moe.utils")
    fm_utils_mod._resize_cache = lambda *a, **kw: None
    fm_utils_mod.moe_kernel_quantize_input = lambda *a, **kw: (None, None)
    sys.modules["vllm.model_executor.layers.fused_moe.utils"] = fm_utils_mod

    _pkg("vllm.model_executor.layers.quantization")
    _pkg("vllm.model_executor.layers.quantization.utils")
    fi_mod = types.ModuleType(
        "vllm.model_executor.layers.quantization.utils.flashinfer_utils"
    )
    fi_mod.FlashinferMoeBackend = Enum("FlashinferMoeBackend", "CUTLASS TENSORRT_LLM")
    sys.modules["vllm.model_executor.layers.quantization.utils.flashinfer_utils"] = (
        fi_mod
    )

    # Minimal vllm_fl package stubs
    _pkg("vllm_fl")
    fl_envs = types.ModuleType("vllm_fl.envs")
    fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM = False
    sys.modules["vllm_fl.envs"] = fl_envs

    dispatch_mod = _pkg("vllm_fl.dispatch")
    dispatch_mod.CachedOp = lambda name: (lambda *a, **kw: None)
    dispatch_cfg = _pkg("vllm_fl.dispatch.config")
    dispatch_cfg_utils = types.ModuleType("vllm_fl.dispatch.config.utils")
    dispatch_cfg_utils.get_platform_name = lambda: "nvidia"
    sys.modules["vllm_fl.dispatch.config.utils"] = dispatch_cfg_utils

    state = {
        "oot_enabled": True,
        "oot_whitelist": None,
        "oot_blacklist": None,
        "flaggems_enabled": True,
        "flaggems_blacklist": set(),
    }

    utils_mod = types.ModuleType("vllm_fl.utils")
    utils_mod.has_native_triton_moe = lambda: True
    utils_mod.use_flaggems = lambda default=True: state["flaggems_enabled"]
    utils_mod.use_flaggems_op = (
        lambda op_name, default=True: state["flaggems_enabled"]
        and op_name not in state["flaggems_blacklist"]
    )
    utils_mod.is_oot_enabled = lambda: state["oot_enabled"]
    utils_mod.get_oot_whitelist = lambda: state["oot_whitelist"]
    utils_mod.get_oot_blacklist = lambda: state["oot_blacklist"]
    sys.modules["vllm_fl.utils"] = utils_mod

    _pkg("vllm_fl.ops")
    _pkg("vllm_fl.ops.fused_moe")

    act_fl = types.ModuleType("vllm_fl.ops.fused_moe.activation")
    act_fl.apply_moe_activation = lambda *a, **kw: None
    sys.modules["vllm_fl.ops.fused_moe.activation"] = act_fl

    # Load real fused_moe_utils.py
    spec_utils = importlib.util.spec_from_file_location(
        "vllm_fl.ops.fused_moe.fused_moe_utils",
        REPO_ROOT / "vllm_fl" / "ops" / "fused_moe" / "fused_moe_utils.py",
    )
    fmu_mod = importlib.util.module_from_spec(spec_utils)
    sys.modules["vllm_fl.ops.fused_moe.fused_moe_utils"] = fmu_mod
    spec_utils.loader.exec_module(fmu_mod)

    # Stub sibling ops imported by custom_ops.py
    class _DummyOp(CustomOp):
        pass

    for mod_name, exports in [
        (
            "vllm_fl.ops.activation",
            {
                "SiluAndMulFL": _DummyOp,
                "SiluAndMulWithClampFL": _DummyOp,
                "GeluAndMulFL": _DummyOp,
            },
        ),
        ("vllm_fl.ops.layernorm", {"RMSNormFL": _DummyOp}),
        ("vllm_fl.ops.rotary_embedding", {"RotaryEmbeddingFL": _DummyOp}),
    ]:
        m = types.ModuleType(mod_name)
        for k, v in exports.items():
            setattr(m, k, v)
        sys.modules[mod_name] = m

    def _fl_fused_moe_factory(*args, **kwargs):
        return "fl"

    sys.modules["vllm_fl.ops.fused_moe"].FusedMoEFL = _fl_fused_moe_factory

    spec_custom = importlib.util.spec_from_file_location(
        "vllm_fl.ops.custom_ops",
        REPO_ROOT / "vllm_fl" / "ops" / "custom_ops.py",
    )
    custom_ops_mod = importlib.util.module_from_spec(spec_custom)
    sys.modules["vllm_fl.ops.custom_ops"] = custom_ops_mod
    spec_custom.loader.exec_module(custom_ops_mod)

    return {
        "saved_modules": saved_modules,
        "state": state,
        "fmu": fmu_mod,
        "custom_ops": custom_ops_mod,
        "oracle_mod": oracle_mod,
        "layer_mod": layer_mod,
        "native_factory": _native_fused_moe_factory,
        "fl_factory": _fl_fused_moe_factory,
        "NativeTritonExperts": NativeTritonExperts,
        "NativeBatchedTritonExperts": NativeBatchedTritonExperts,
        "UnquantizedMoeBackend": UnquantizedMoeBackend,
    }


def _restore_modules(saved_modules):
    sys.modules.clear()
    sys.modules.update(saved_modules)


def _make_moe_config(*, moe_backend="auto", batched=False, lora=False):
    return types.SimpleNamespace(
        moe_backend=moe_backend,
        is_lora_enabled=lora,
        num_experts=8,
        moe_parallel_config=types.SimpleNamespace(
            dp_size=1,
            ep_size=1,
            pcp_size=1,
            use_ep=False,
            enable_eplb=False,
            is_sequence_parallel=False,
            all2all_backend="allgather_reducescatter",
            use_batched_activation_format=batched,
        ),
    )


def test_flagos_blacklist_disables_oot_fused_moe_and_falls_back_to_native():
    import logging

    env = _load_modules_with_stubs()
    records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = _CaptureHandler()
    env["custom_ops"].logger.addHandler(handler)
    env["custom_ops"].logger.setLevel(logging.INFO)
    try:
        env["state"]["flaggems_blacklist"] = {"fused_moe"}
        env["custom_ops"].register_oot_ops()

        # Factory must remain native when fused_moe is in VLLM_FL_FLAGOS_BLACKLIST
        assert env["layer_mod"].FusedMoE is env["native_factory"]

        # Oracle must be patched with prefer_flaggems_experts=False
        backend, cls = env["oracle_mod"].select_unquantized_moe_backend(
            _make_moe_config()
        )
        assert backend == env["UnquantizedMoeBackend"].TRITON
        assert cls is env["NativeTritonExperts"]
        assert any("VLLM_FL_FLAGOS_BLACKLIST" in msg for msg in records)
    finally:
        env["custom_ops"].logger.removeHandler(handler)
        _restore_modules(env["saved_modules"])


def test_select_backend_respects_flaggems_op_blacklist_even_when_preferred():
    env = _load_modules_with_stubs()
    try:
        env["state"]["flaggems_blacklist"] = {"fused_moe"}
        backend, cls = env["fmu"].select_unquantized_moe_backend_oot(
            _make_moe_config(),
            prefer_flaggems_experts=True,
        )
        assert backend == env["UnquantizedMoeBackend"].TRITON
        assert cls is env["NativeTritonExperts"]
        assert cls is not env["fmu"].TritonExpertsFL
    finally:
        _restore_modules(env["saved_modules"])


def test_select_backend_falls_back_on_batched_activation_format():
    env = _load_modules_with_stubs()
    try:
        cfg = _make_moe_config(batched=True)
        supported, reason = env["fmu"].is_flaggems_fused_moe_supported(cfg)
        assert not supported
        assert "batched" in (reason or "").lower()

        # NativeTritonExperts declines batched so priority falls through to BATCHED_TRITON
        env["NativeTritonExperts"].supported_result = (False, "standard only")
        backend, cls = env["fmu"].select_unquantized_moe_backend_oot(
            cfg,
            prefer_flaggems_experts=True,
        )
        assert backend == env["UnquantizedMoeBackend"].BATCHED_TRITON
        assert cls is env["NativeBatchedTritonExperts"]
        assert any(
            "falling back to native vLLM MoE backend" in msg
            for msg in env["fmu"].logger.warnings
        )
    finally:
        _restore_modules(env["saved_modules"])


def test_select_backend_falls_back_when_triton_experts_fl_config_unsupported():
    env = _load_modules_with_stubs()
    try:
        # Simulate TritonExpertsFL reporting unsupported config while native batched supports it
        orig_check = env["fmu"].TritonExpertsFL.is_supported_config

        @classmethod
        def _reject_fl(cls, self_cls, config, *args, **kwargs):
            return False, "unsupported model activation"

        env["fmu"].TritonExpertsFL.is_supported_config = _reject_fl
        backend, cls = env["fmu"].select_unquantized_moe_backend_oot(
            _make_moe_config(),
            prefer_flaggems_experts=True,
        )
        assert backend == env["UnquantizedMoeBackend"].TRITON
        assert cls is env["NativeTritonExperts"]
        env["fmu"].TritonExpertsFL.is_supported_config = orig_check
    finally:
        _restore_modules(env["saved_modules"])


def test_select_backend_picks_triton_experts_fl_when_enabled_and_supported():
    env = _load_modules_with_stubs()
    try:
        env["custom_ops"].register_oot_ops()
        assert env["layer_mod"].FusedMoE is env["fl_factory"]

        backend, cls = env["oracle_mod"].select_unquantized_moe_backend(
            _make_moe_config()
        )
        assert backend == env["UnquantizedMoeBackend"].TRITON
        assert cls is env["fmu"].TritonExpertsFL
    finally:
        _restore_modules(env["saved_modules"])
