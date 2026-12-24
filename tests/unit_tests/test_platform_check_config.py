"""CPU-only regression tests for PlatformFL.check_and_update_config."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

_CHECK_CONFIG_PROBE = textwrap.dedent(
    r"""
    import enum
    import importlib.util
    import json
    import os
    import sys
    import types
    from pathlib import Path
    from typing import ParamSpec

    root = Path(os.environ["VLLM_FL_REPO_ROOT"])

    typing_extensions = types.ModuleType("typing_extensions")
    typing_extensions.ParamSpec = ParamSpec
    sys.modules["typing_extensions"] = typing_extensions

    fl_pkg = types.ModuleType("vllm_fl")
    fl_pkg.__path__ = [str(root / "vllm_fl")]
    sys.modules["vllm_fl"] = fl_pkg

    flag_gems = types.ModuleType("flag_gems")
    flag_gems._FULL_CONFIG = ()
    fg_runtime = types.ModuleType("flag_gems.runtime")
    fg_backend = types.ModuleType("flag_gems.runtime.backend")
    fg_device = types.ModuleType("flag_gems.runtime.backend.device")

    class DeviceDetector:
        def __init__(self):
            self.vendor_name = "mthreads"
            self.name = "musa"
            self.dispatch_key = "PrivateUse1"

    class TorchDevice:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    fg_device.DeviceDetector = DeviceDetector
    fg_backend.set_torch_backend_device_fn = lambda _vendor: None
    fg_backend.gen_torch_device_object = lambda: TorchDevice()
    fg_backend.get_torch_backend_device_fn = lambda: TorchDevice()
    fg_runtime.backend = fg_backend
    flag_gems.runtime = fg_runtime
    sys.modules.update(
        {
            "flag_gems": flag_gems,
            "flag_gems.runtime": fg_runtime,
            "flag_gems.runtime.backend": fg_backend,
            "flag_gems.runtime.backend.device": fg_device,
        }
    )

    utils_spec = importlib.util.spec_from_file_location(
        "vllm_fl.utils", root / "vllm_fl" / "utils.py"
    )
    utils = importlib.util.module_from_spec(utils_spec)
    sys.modules["vllm_fl.utils"] = utils
    utils_spec.loader.exec_module(utils)

    torch = types.ModuleType("torch")
    torch.dtype = type("dtype", (), {})
    torch.Tensor = type("Tensor", (), {})
    torch.device = type("device", (), {})
    torch.types = types.SimpleNamespace(Device=type("Device", (), {}))
    torch.bfloat16 = object()
    torch.float16 = object()
    torch.float32 = object()
    torch.cuda = types.SimpleNamespace()
    sys.modules["torch"] = torch

    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.init_logger = lambda _name: types.SimpleNamespace(
        debug=lambda *a, **k: None,
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
    )
    platforms = types.ModuleType("vllm.platforms")

    class PlatformEnum(enum.Enum):
        CUDA = enum.auto()
        ROCM = enum.auto()
        CPU = enum.auto()
        OOT = enum.auto()

    class Platform:
        pass

    platforms.Platform = Platform
    platforms.PlatformEnum = PlatformEnum
    interface = types.ModuleType("vllm.platforms.interface")
    interface.DeviceCapability = tuple
    registry = types.ModuleType("vllm.v1.attention.backends.registry")

    class AttentionBackendEnum(enum.Enum):
        TORCH_SDPA = "torch_sdpa"
        FLASH_ATTN = "flash_attn"

    registry.AttentionBackendEnum = AttentionBackendEnum
    v1 = types.ModuleType("vllm.v1")
    v1.__path__ = []
    attention = types.ModuleType("vllm.v1.attention")
    attention.__path__ = []
    backends = types.ModuleType("vllm.v1.attention.backends")
    backends.__path__ = []

    class CUDAGraphMode(enum.Enum):
        NONE = "NONE"
        PIECEWISE = "PIECEWISE"
        FULL = "FULL"

        def has_full_cudagraphs(self):
            return self is CUDAGraphMode.FULL

        def has_piecewise_cudagraphs(self):
            return self is CUDAGraphMode.PIECEWISE

    vllm_config_mod = types.ModuleType("vllm.config")
    vllm_config_mod.CUDAGraphMode = CUDAGraphMode

    fl_ops = types.ModuleType("vllm_fl.ops")
    fl_ops.__path__ = []
    fl_act = types.ModuleType("vllm_fl.ops.activation")
    fl_act.enable_fused_activations_for_compile = lambda _cfg: None

    fl_models = types.ModuleType("vllm_fl.models")
    fl_models.__path__ = []
    fl_glm5 = types.ModuleType("vllm_fl.models.glm5")
    fl_glm5.__path__ = []
    fl_glm5_rt = types.ModuleType("vllm_fl.models.glm5.runtime")
    fl_glm5_rt.validate_glm5_config = lambda _cfg: None

    sys.modules.update(
        {
            "vllm": vllm,
            "vllm.config": vllm_config_mod,
            "vllm.logger": logger_mod,
            "vllm.platforms": platforms,
            "vllm.platforms.interface": interface,
            "vllm.v1": v1,
            "vllm.v1.attention": attention,
            "vllm.v1.attention.backends": backends,
            "vllm.v1.attention.backends.registry": registry,
            "vllm_fl.ops": fl_ops,
            "vllm_fl.ops.activation": fl_act,
            "vllm_fl.models": fl_models,
            "vllm_fl.models.glm5": fl_glm5,
            "vllm_fl.models.glm5.runtime": fl_glm5_rt,
        }
    )

    platform_spec = importlib.util.spec_from_file_location(
        "vllm_fl.platform", root / "vllm_fl" / "platform.py"
    )
    platform = importlib.util.module_from_spec(platform_spec)
    sys.modules["vllm_fl.platform"] = platform
    platform_spec.loader.exec_module(platform)

    def make_vllm_config(model_config, block_size=16):
        return types.SimpleNamespace(
            parallel_config=types.SimpleNamespace(
                worker_cls=None,
                tensor_parallel_size=1,
                data_parallel_size=1,
                all2all_backend="allgather_reducescatter",
            ),
            model_config=model_config,
            cache_config=types.SimpleNamespace(block_size=block_size),
            compilation_config=types.SimpleNamespace(
                compile_sizes=None,
                cudagraph_mode=CUDAGraphMode.NONE,
            ),
            attention_config=None,
        )

    class EmptyArchModelConfig:
        @property
        def use_mla(self):
            raise IndexError("list index out of range")

    cfg_empty_arch = make_vllm_config(EmptyArchModelConfig(), block_size=16)
    platform.PlatformFL.check_and_update_config(cfg_empty_arch)

    cfg_mla = make_vllm_config(types.SimpleNamespace(use_mla=True), block_size=16)
    platform.PlatformFL.check_and_update_config(cfg_mla)

    cfg_non_mla = make_vllm_config(types.SimpleNamespace(use_mla=False), block_size=16)
    platform.PlatformFL.check_and_update_config(cfg_non_mla)

    print(
        json.dumps(
            {
                "empty_arch_block_size": cfg_empty_arch.cache_config.block_size,
                "mla_block_size": cfg_mla.cache_config.block_size,
                "non_mla_block_size": cfg_non_mla.cache_config.block_size,
            },
            sort_keys=True,
        )
    )
    """
)


def test_check_and_update_config_handles_empty_vl_architectures():
    """Empty VL architectures must not crash check_and_update_config."""
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["VLLM_FL_REPO_ROOT"] = str(root)
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_CONFIG_PROBE],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert payload["empty_arch_block_size"] == 16
    assert payload["mla_block_size"] == 64
    assert payload["non_mla_block_size"] == 16
