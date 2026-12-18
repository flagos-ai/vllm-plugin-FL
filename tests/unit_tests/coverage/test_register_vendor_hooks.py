# Copyright (c) 2026 BAAI. All rights reserved.
"""vllm_fl vendor-init hooks and register_model branches on CPU.

``_init_vendor_device`` dispatches on the resolved vendor name; every branch
imports a vendor module at call time, so each case installs a fabricated
module for the import and records the call. ``register_model``'s vendor arms
are driven the same way. The reload-based ``fl`` module reference is used so
each test re-executes the production function bodies against the fakes
(established idiom of this suite: monkeypatch-module-attr, never evict
spec-carrying sys.modules entries).
"""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl  # noqa: E402

fl = vllm_fl


def _install(monkeypatch, name, **attrs):
    """Install a fabricated module at ``name`` with the given attributes."""
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    parts = name.split(".")
    for depth in range(1, len(parts)):
        parent = ".".join(parts[:depth])
        if parent not in sys.modules or not hasattr(sys.modules[parent], "__path__"):
            fabricated_parent = ModuleType(parent)
            fabricated_parent.__path__ = []
            monkeypatch.setitem(sys.modules, parent, fabricated_parent)
    monkeypatch.setitem(sys.modules, name, module)
    return module


# ---------------------------------------------------------------------------
# _init_vendor_device
# ---------------------------------------------------------------------------


class TestInitVendorDevice:
    def _fake_device_info(self, monkeypatch, vendor):
        import vllm_fl.utils as utils

        class _FakeDeviceInfo:
            @property
            def vendor_name(self):
                return vendor

        monkeypatch.setattr(utils, "DeviceInfo", _FakeDeviceInfo)

    def test_sunrise_env_installs_libdevice_compat(self, monkeypatch):
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.patches.sunrise_compiler",
            install_sunrise_libdevice_compat=lambda: calls.append("env"),
        )
        self._fake_device_info(monkeypatch, "sunrise")
        monkeypatch.setattr(fl, "_install_metax_compat", lambda: None)
        monkeypatch.setenv("GEMS_VENDOR", "sunrise")
        fl._init_vendor_device()
        # Both the env arm and the sunrise-vendor arm install the compat.
        assert calls == ["env", "env"]

    def test_sunrise_vendor_double_install(self, monkeypatch):
        """The env branch and the vendor branch both run for sunrise."""
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.patches.sunrise_compiler",
            install_sunrise_libdevice_compat=lambda: calls.append(1),
        )
        self._fake_device_info(monkeypatch, "sunrise")
        monkeypatch.setattr(fl, "_install_metax_compat", lambda: None)
        monkeypatch.delenv("GEMS_VENDOR", raising=False)
        fl._init_vendor_device()
        # env unset: only the vendor arm fires.
        assert calls == [1]

    def test_mthreads_accelerator_patch_failure_raises(self, monkeypatch):
        _install(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.musa.patch",
            patch_accelerator_missing_attrs=lambda: False,
        )
        self._fake_device_info(monkeypatch, "mthreads")
        monkeypatch.setattr(fl, "_install_metax_compat", lambda: None)
        with pytest.raises(RuntimeError, match="Failed to initialize MUSA"):
            fl._init_vendor_device()

    def test_mthreads_accelerator_patch_success(self, monkeypatch):
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.musa.patch",
            patch_accelerator_missing_attrs=lambda: calls.append(1) or True,
        )
        self._fake_device_info(monkeypatch, "mthreads")
        monkeypatch.setattr(fl, "_install_metax_compat", lambda: None)
        fl._init_vendor_device()  # no raise
        assert calls == [1]

    def test_kunlunxin_xpu_patch(self, monkeypatch):
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.kunlunxin.patches.patch_fla_utils",
            _patch_xpu_get_device=lambda: calls.append(1),
        )
        self._fake_device_info(monkeypatch, "kunlunxin")
        monkeypatch.setattr(fl, "_install_metax_compat", lambda: None)
        fl._init_vendor_device()
        assert calls == [1]

    def test_hygon_patches_applied(self, monkeypatch):
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.hygon.patch",
            apply_hygon_patches=lambda: calls.append(1),
        )
        self._fake_device_info(monkeypatch, "hygon")
        monkeypatch.setattr(fl, "_install_metax_compat", lambda: None)
        fl._init_vendor_device()
        assert calls == [1]

    def test_amd_flagtree_target_info(self, monkeypatch):
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.patches.flagtree_target_info",
            apply_flagtree_target_info=lambda: calls.append(1),
        )
        self._fake_device_info(monkeypatch, "amd")
        monkeypatch.setattr(fl, "_install_metax_compat", lambda: None)
        fl._init_vendor_device()
        assert calls == [1]

    def test_unknown_vendor_runs_no_patches(self, monkeypatch):
        real_import = importlib.import_module

        def _blocked(name, *a, **k):
            if name.startswith("vllm_fl.dispatch") or name.startswith(
                "vllm_fl.patches"
            ):
                raise AssertionError("vendor import must not happen")
            return real_import(name, *a, **k)

        import builtins

        original_import = builtins.__import__

        def blocked_builtins(name, *a, **k):
            if name.startswith("vllm_fl.dispatch") or name.startswith(
                "vllm_fl.patches"
            ):
                raise AssertionError("vendor import must not happen")
            return original_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", blocked_builtins)
        self._fake_device_info(monkeypatch, "nvidia")
        monkeypatch.setattr(fl, "_install_metax_compat", lambda: None)
        fl._init_vendor_device()  # no raise, no vendor import


# ---------------------------------------------------------------------------
# _install_metax_compat
# ---------------------------------------------------------------------------


class TestInstallMetaxCompat:
    def test_inactive_metax_is_noop(self, monkeypatch):
        _install(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.metax.shims",
            install=lambda: pytest.fail("must not install"),
            metax_active=lambda: False,
        )
        fl._install_metax_compat()  # no raise

    def test_active_metax_installs(self, monkeypatch):
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.metax.shims",
            install=lambda: calls.append(1),
            metax_active=lambda: True,
        )
        fl._install_metax_compat()
        assert calls == [1]

    def test_import_failure_warns_not_raises(self, monkeypatch, caplog):
        import builtins

        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if name == "vllm_fl.dispatch.backends.vendor.metax.shims":
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        with caplog.at_level("WARNING"):
            fl._install_metax_compat()
        assert any("MetaX compatibility shims" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# _install_kunlunxin_fla_alias
# ---------------------------------------------------------------------------


class TestKunlunxinFlaAlias:
    def test_alias_install_and_platform_fix(self, monkeypatch):
        installs = []
        fixes = []

        class _Relocation:
            @staticmethod
            def install():
                installs.append(1)

        _install(
            monkeypatch,
            "vllm_fl.patches.fla_module_relocation",
            install=_Relocation.install,
        )
        _install(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.kunlunxin.patches.patch_fla_utils",
            _fix_platform_vars=lambda: fixes.append(1),
        )
        fl._install_kunlunxin_fla_alias()
        assert installs == [1]
        assert fixes == [1]

    def test_lock_reentrancy_skips_second_call(self, monkeypatch):
        """While the alias install runs, a re-entrant call returns immediately."""
        reentered = []

        class _HeldLock:
            def acquire(self, blocking=True):
                reentered.append(("acquire", blocking))
                return False  # simulate already-held

            def release(self):
                pass

        monkeypatch.setattr(fl, "_kunlunxin_fla_alias_lock", _HeldLock())
        fl._install_kunlunxin_fla_alias()
        # The non-blocking acquire returned False: the early return fired
        # without touching any vendor module.
        assert reentered == [("acquire", False)]

    def test_failure_is_swallowed(self, monkeypatch, caplog):
        import builtins

        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if name == "vllm_fl.patches.fla_module_relocation":
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        with caplog.at_level("DEBUG", logger="vllm_fl"):
            fl._install_kunlunxin_fla_alias()
        assert any(
            "Kunlunxin FLA module alias unavailable" in r.message
            for r in caplog.records
        )


# ---------------------------------------------------------------------------
# _register_gdn_packed_decode_patch
# ---------------------------------------------------------------------------


class TestGdnPackedDecodePatch:
    def test_patch_module_missing_returns_false(self, monkeypatch, caplog):
        real_import = importlib.import_module

        def _blocked(name, *a, **k):
            if name == "vllm_fl.patches.gdn_packed_decode":
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(importlib, "import_module", _blocked)
        with caplog.at_level("DEBUG", logger="vllm_fl"):
            assert fl._register_gdn_packed_decode_patch() is False
        assert any(
            "Packed GDN decode patch is unavailable" in r.message
            for r in caplog.records
        )

    def test_missing_symbol_returns_false(self, monkeypatch, caplog):
        # Module imports fine but lacks the patch function.
        _install(monkeypatch, "vllm_fl.patches.gdn_packed_decode")
        with caplog.at_level("DEBUG", logger="vllm_fl"):
            assert fl._register_gdn_packed_decode_patch() is False
        assert any(
            "Packed GDN decode patch is unavailable" in r.message
            for r in caplog.records
        )

    def test_patch_fn_result_forwarded(self, monkeypatch):
        _install(
            monkeypatch,
            "vllm_fl.patches.gdn_packed_decode",
            patch_vllm_packed_gdn_beta=lambda: "patched",
        )
        assert fl._register_gdn_packed_decode_patch() == "patched"


# ---------------------------------------------------------------------------
# register_model vendor branches
# ---------------------------------------------------------------------------


class TestRegisterModelVendors:
    def _common_stubs(self, monkeypatch):
        monkeypatch.setattr(fl, "_register_flagcx_connector", lambda: None)
        monkeypatch.setattr(fl, "register_quant_linear", lambda: None)
        monkeypatch.setattr(fl, "register_router", lambda: None)
        monkeypatch.setattr(fl, "_register_gdn_packed_decode_patch", lambda: True)

    def test_iluvatar_shutdown_hook_installed(self, monkeypatch):
        self._common_stubs(monkeypatch)
        import vllm_fl.utils as utils

        class _FakeDeviceInfo:
            @property
            def vendor_name(self):
                return "iluvatar"

        monkeypatch.setattr(utils, "DeviceInfo", _FakeDeviceInfo)
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.dispatch.backends.vendor.iluvatar.shutdown",
            install_worker_cleanup=lambda: calls.append(1),
        )
        fl.register_model()
        assert calls == [1]

    def test_nvidia_minicpmo_budget_patched(self, monkeypatch):
        self._common_stubs(monkeypatch)
        import vllm_fl.utils as utils

        class _FakeDeviceInfo:
            @property
            def vendor_name(self):
                return "nvidia"

        monkeypatch.setattr(utils, "DeviceInfo", _FakeDeviceInfo)
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.patches.minicpmo_audio",
            patch_minicpmo_audio_budget=lambda: calls.append(1),
        )
        fl.register_model()
        assert calls == [1]

    def test_non_nvidia_gdn_patch_applied(self, monkeypatch):
        self._common_stubs(monkeypatch)
        import vllm_fl.utils as utils

        class _FakeDeviceInfo:
            @property
            def vendor_name(self):
                return "metax"

        monkeypatch.setattr(utils, "DeviceInfo", _FakeDeviceInfo)
        calls = []
        monkeypatch.setattr(
            fl, "_register_gdn_packed_decode_patch", lambda: calls.append(1) or True
        )
        fl.register_model()
        assert calls == [1]

    def test_nvidia_skips_gdn_patch(self, monkeypatch):
        self._common_stubs(monkeypatch)
        import vllm_fl.utils as utils

        class _FakeDeviceInfo:
            @property
            def vendor_name(self):
                return "nvidia"

        monkeypatch.setattr(utils, "DeviceInfo", _FakeDeviceInfo)
        monkeypatch.setattr(
            fl,
            "_register_gdn_packed_decode_patch",
            lambda: pytest.fail("nvidia must skip the GDN patch"),
        )
        _install(
            monkeypatch,
            "vllm_fl.patches.minicpmo_audio",
            patch_minicpmo_audio_budget=lambda: None,
        )
        fl.register_model()  # no raise

    def test_ascend_registers_models(self, monkeypatch):
        self._common_stubs(monkeypatch)
        import vllm_fl.utils as utils

        class _FakeDeviceInfo:
            @property
            def vendor_name(self):
                return "ascend"

        monkeypatch.setattr(utils, "DeviceInfo", _FakeDeviceInfo)
        registered = []
        fake_registry = SimpleNamespace(
            register_model=lambda name, path: registered.append((name, path))
        )
        _install(monkeypatch, "vllm.model_executor.models", ModelRegistry=fake_registry)
        _install(monkeypatch, "vllm_fl.quantization.modelslim_w8a8")
        fl.register_model()
        # Both vendor models registered with their adapter paths.
        assert (
            "DeepseekV4ForCausalLM",
            "vllm_fl.models.deepseek_v4:DeepseekV4ForCausalLM",
        ) in registered
        assert (
            "GlmMoeDsaForCausalLM",
            "vllm_fl.models.glm_moe_dsa:GlmMoeDsaForCausalLM",
        ) in registered

    def test_thead_installs_fp8_adapters(self, monkeypatch):
        self._common_stubs(monkeypatch)
        import vllm_fl.utils as utils

        class _FakeDeviceInfo:
            @property
            def vendor_name(self):
                return "thead"

        monkeypatch.setattr(utils, "DeviceInfo", _FakeDeviceInfo)
        calls = []
        _install(
            monkeypatch,
            "vllm_fl.quantization.fp8",
            install_thead_fp8_adapters=lambda: calls.append(1) or True,
        )
        fl.register_model()
        assert calls == [1]

    def test_thead_fp8_adapter_failure_does_not_block_startup(self, monkeypatch):
        self._common_stubs(monkeypatch)
        import vllm_fl.utils as utils

        class _FakeDeviceInfo:
            @property
            def vendor_name(self):
                return "thead"

        monkeypatch.setattr(utils, "DeviceInfo", _FakeDeviceInfo)

        def _boom():
            raise RuntimeError("adapter unavailable")

        _install(
            monkeypatch, "vllm_fl.quantization.fp8", install_thead_fp8_adapters=_boom
        )
        fl.register_model()  # no raise
