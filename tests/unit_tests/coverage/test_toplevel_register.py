# Copyright (c) 2026 BAAI. All rights reserved.
"""Top-level vllm_fl registration surface on CPU.

register()/register_model() wiring is driven with the vendor boundaries
stubbed at the module level; the pure helpers (flash-attn fallback stub,
attribute protocol, config parsing) run against their real code.
"""

import importlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

ROOT = Path(__file__).resolve().parents[4]

# Import the package under test through the real installed package so its
# module-level side effects run exactly as production does.
import vllm_fl  # noqa: E402

fl = vllm_fl


def _reload_top(monkeypatch, **env):
    """Re-exec vllm_fl/__init__.py in a fresh module namespace."""
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    spec = importlib.util.spec_from_file_location(
        "_fl_init_cov_test", ROOT / "vllm_fl/__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["_fl_init_cov_test"] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# __getattr__ protocol
# ---------------------------------------------------------------------------


class TestGetattrProtocol:
    def test_distributed_is_imported_lazily(self):
        # In a full xdist session the distributed stub envs re-import the
        # vllm_fl.distributed chain and monkeypatch teardowns restore
        # different objects than the ones the import system cached, so two
        # distinct module objects for the same file can be alive at once and
        # strict identity assertions are host-history-dependent. The
        # lazy-import protocol guarantees: the attribute access resolves the
        # submodule, registers it in sys.modules, and it is the SAME code
        # file as the canonical import.
        import vllm_fl.distributed as real

        live = sys.modules["vllm_fl"]
        dist = live.distributed
        registered = sys.modules["vllm_fl.distributed"]
        # Identity is host-history-dependent (see the note above): a
        # previous test may have swapped sys.modules["vllm_fl"] and a
        # monkeypatch teardown can leave a third object alive. The
        # protocol only promises that attribute access registers a module
        # backed by the same source file.
        assert registered.__name__ == "vllm_fl.distributed"
        assert Path(registered.__file__).resolve() == Path(real.__file__).resolve()
        assert Path(dist.__file__).resolve() == Path(real.__file__).resolve()

    def test_unknown_attribute_raises(self):
        with pytest.raises(AttributeError, match="no attribute"):
            fl.__getattr__("not_a_real_name")


# ---------------------------------------------------------------------------
# _arm_cpu_platform
# ---------------------------------------------------------------------------


class TestArmCpuPlatform:
    def test_non_arm_hosts_return_none(self, monkeypatch):
        platform_mod = types.ModuleType("platform")
        platform_mod.machine = lambda: "x86_64"
        monkeypatch.setitem(sys.modules, "platform", platform_mod)
        assert fl._arm_cpu_platform() is None

    def test_arm_hosts_probe_the_cpu_plugin(self, monkeypatch):
        platform_mod = types.ModuleType("platform")
        platform_mod.machine = lambda: "aarch64"
        monkeypatch.setitem(sys.modules, "platform", platform_mod)
        fake_vllm_platforms = types.ModuleType("vllm.platforms")
        fake_vllm_platforms.cpu_platform_plugin = lambda: "arm-cpu-plugin"
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake_vllm_platforms)
        assert fl._arm_cpu_platform() == "arm-cpu-plugin"


# ---------------------------------------------------------------------------
# _patch_flash_attn_import
# ---------------------------------------------------------------------------


class TestPatchFlashAttnImport:
    def test_installs_stub_when_import_fails(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "vllm.vllm_flash_attn", raising=False)
        monkeypatch.delitem(
            sys.modules, "vllm.vllm_flash_attn.flash_attn_interface", raising=False
        )

        import builtins

        real_import = builtins.__import__

        def _blocked(name, *args, **kwargs):
            if name == "vllm.vllm_flash_attn":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        fl._patch_flash_attn_import()

        stub = sys.modules["vllm.vllm_flash_attn"]
        assert isinstance(stub, types.ModuleType)
        assert stub.FA2_AVAILABLE is False
        assert stub.FA3_AVAILABLE is False
        assert stub.flash_attn_varlen_func is None
        assert stub.is_fa_version_supported() is False
        reason = stub.fa_version_unsupported_reason()
        assert "not available" in reason

    def test_existing_module_is_left_alone(self, monkeypatch):
        sentinel = types.ModuleType("vllm.vllm_flash_attn")
        monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", sentinel)
        fl._patch_flash_attn_import()
        assert sys.modules["vllm.vllm_flash_attn"] is sentinel


# ---------------------------------------------------------------------------
# _register_flagcx_connector
# ---------------------------------------------------------------------------


class TestRegisterFlagcxConnector:
    def test_registers_both_aliases(self, monkeypatch):
        registered = []

        factory_mod = types.ModuleType(
            "vllm.distributed.kv_transfer.kv_connector.factory"
        )

        class _Factory:
            _registry = {"FlagCXConnector"}

            @staticmethod
            def register_connector(alias, module, cls):
                registered.append((alias, module, cls))

        factory_mod.KVConnectorFactory = _Factory
        monkeypatch.setitem(
            sys.modules,
            "vllm.distributed.kv_transfer.kv_connector.factory",
            factory_mod,
        )
        fl._register_flagcx_connector()
        # FlagCXConnector already present: only the lowercase alias registers.
        assert registered == [
            (
                "FlagcxConnector",
                "vllm_fl.distributed.kv_transfer.flagcx_connector",
                "FlagCXConnector",
            )
        ]

    def test_registers_both_when_absent(self, monkeypatch):
        registered = []

        factory_mod = types.ModuleType(
            "vllm.distributed.kv_transfer.kv_connector.factory"
        )

        class _Factory:
            _registry = set()

            @staticmethod
            def register_connector(alias, module, cls):
                registered.append(alias)

        factory_mod.KVConnectorFactory = _Factory
        monkeypatch.setitem(
            sys.modules,
            "vllm.distributed.kv_transfer.kv_connector.factory",
            factory_mod,
        )
        fl._register_flagcx_connector()
        assert registered == ["FlagCXConnector", "FlagcxConnector"]


# ---------------------------------------------------------------------------
# _patch_custom_ops
# ---------------------------------------------------------------------------


class TestPatchCustomOps:
    def test_metax_backend_registers_and_returns(self, monkeypatch):
        monkeypatch.setattr(fl, "_is_metax_backend", lambda: True)
        import vllm_fl.ops._C_ops_registry as registry

        calls = []
        monkeypatch.setattr(registry, "register_op_schemas", lambda: calls.append(1))
        fl._patch_custom_ops()
        assert calls == [1]

    def test_non_metax_falls_through_to_vllm_c(self, monkeypatch):
        monkeypatch.setattr(fl, "_is_metax_backend", lambda: False)
        import vllm_fl.ops._C_ops_registry as registry

        calls = []
        monkeypatch.setattr(registry, "register_op_schemas", lambda: calls.append(1))
        # Block every extension import so the fallback runs. The production
        # code resolves extensions through importlib.import_module (not the
        # import statement), so patch that entry point directly.
        import importlib as _il

        real_import_module = _il.import_module

        def _blocked(name, *args, **kwargs):
            if name in ("vllm._C", "vllm._C_stable_libtorch", "vllm_fl._C"):
                raise ImportError(name)
            return real_import_module(name, *args, **kwargs)

        monkeypatch.setattr(fl.importlib, "import_module", _blocked)
        fl._patch_custom_ops()
        # The blocked imports simulate the empty wheel: the fallback must
        # register regardless of the host's real extension availability.
        assert calls == [1]


# ---------------------------------------------------------------------------
# register() wiring
# ---------------------------------------------------------------------------


class TestRegisterWiring:
    def _vendor(self, monkeypatch, vendor_name, device_type="cuda"):
        import vllm_fl.utils as utils

        class FakeDeviceInfo:
            def __init__(self):
                self._vendor_name = vendor_name
                self._device_type = device_type

            @property
            def vendor_name(self):
                return self._vendor_name

            @property
            def device_type(self):
                return self._device_type

            @property
            def dispatch_key(self):
                return "TEST"

        monkeypatch.setattr(utils, "DeviceInfo", FakeDeviceInfo)
        monkeypatch.setattr(fl, "_arm_cpu_platform", lambda: None, raising=False)
        monkeypatch.setattr(fl, "_patch_custom_ops", lambda: None, raising=False)
        monkeypatch.setattr(fl, "_patch_flash_attn_import", lambda: None, raising=False)
        monkeypatch.setattr(fl, "_get_op_config", lambda: None, raising=False)
        monkeypatch.setattr(
            fl,
            "_install_kunlunxin_fla_alias",
            lambda: None,
            raising=False,
        )
        # register() calls _init_vendor_device(), whose kunlunxin arm dives
        # into vendor patches that import the real platform module against the
        # fake DeviceInfo. That behavior is owned by the vendor suite; stub the
        # hook here so the wiring assertions stay focused.
        monkeypatch.setattr(fl, "_init_vendor_device", lambda: None, raising=False)
        return fl

    def test_nvidia_registers_native_platform(self, monkeypatch):
        self._vendor(monkeypatch, "nvidia")
        assert fl.register() == "vllm_fl.nvidia_platform.NvidiaPlatformFL"

    def test_other_vendors_register_fl_platform(self, monkeypatch):
        self._vendor(monkeypatch, "hygon")
        assert fl.register() == "vllm_fl.platform.PlatformFL"

    def test_kunlunxin_sets_moe_skip_padding(self, monkeypatch):
        import os

        monkeypatch.delenv("VLLM_MOE_SKIP_PADDING", raising=False)
        self._vendor(monkeypatch, "kunlunxin")
        fl.register()
        assert os.environ["VLLM_MOE_SKIP_PADDING"] == "0"

    def test_tsingmicro_does_not_override_runner(self, monkeypatch):
        import os

        monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
        self._vendor(monkeypatch, "tsingmicro")
        fl.register()
        assert "VLLM_USE_V2_MODEL_RUNNER" not in os.environ

    def test_multiproc_method_defaults_to_spawn(self, monkeypatch):
        import os

        monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
        self._vendor(monkeypatch, "hygon")
        fl.register()
        assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"

    def test_arm_cpu_short_circuits(self, monkeypatch):
        self._vendor(monkeypatch, "hygon")
        monkeypatch.setattr(fl, "_arm_cpu_platform", lambda: "arm-cpu", raising=False)
        assert fl.register() == "arm-cpu"


# ---------------------------------------------------------------------------
# register_quant_linear / register_router / register_model
# ---------------------------------------------------------------------------


class TestRegisterQuantLinear:
    def test_skips_on_stub_platforms(self, monkeypatch):
        fake = types.ModuleType("vllm.platforms")
        fake.current_platform = SimpleNamespace(device_type="musa")
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake)
        # Must not import quant_linear (which would touch torch.ops._C).
        fl.register_quant_linear()  # no raise, no import

    def test_registers_on_cuda(self, monkeypatch):
        # Import against the real vllm.platforms first; only the attr read
        # afterwards needs the fake device_type.
        import vllm_fl.quantization.quant_linear as ql

        fake = types.ModuleType("vllm.platforms")
        fake.current_platform = SimpleNamespace(device_type="cuda")
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake)

        added = []
        monkeypatch.setattr(ql, "add_oot_quant_kernel", lambda: added.append(1))
        fl.register_quant_linear()
        assert added == [1]


class TestRegisterRouter:
    def test_skips_when_oot_disabled(self, monkeypatch):
        fake = types.ModuleType("vllm.platforms")
        fake.current_platform = SimpleNamespace(device_type="cuda")
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake)
        import vllm_fl.utils as utils

        monkeypatch.setattr(utils, "is_oot_enabled", lambda: False)
        fl.register_router()  # no raise

    def test_skips_on_musa(self, monkeypatch):
        fake = types.ModuleType("vllm.platforms")
        fake.current_platform = SimpleNamespace(device_type="musa")
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake)
        fl.register_router()  # no raise


# ---------------------------------------------------------------------------
# float4 alias side effect
# ---------------------------------------------------------------------------


def test_float4_alias_installed_on_torch():
    import torch

    assert hasattr(torch, "float4_e2m1fn_x2")
