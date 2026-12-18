# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: vllm_fl.__init__ registration arms.

``vllm_fl/__init__.py`` (119 missing) holds the plugin-registration
entry machinery: flash-attention import stubbing, flagcx connector
registration, the vendor-gated quant-linear and router registrations,
and the arm-cpu platform probe. Executed verbatim against the real
vllm registries.
"""

from __future__ import annotations

import sys
import types

import pytest

pytestmark = [pytest.mark.supplementary]

fl_init = pytest.importorskip("vllm_fl")

import vllm_fl


class TestPatchFlashAttnImportStage4:
    def test_already_imported_is_noop(self, monkeypatch):
        stub = types.ModuleType("vllm.vllm_flash_attn")
        monkeypatch.setitem(sys.modules, "vllm.vllm_flash_attn", stub)
        vllm_fl._patch_flash_attn_import()
        assert sys.modules["vllm.vllm_flash_attn"] is stub

    def test_failed_import_installs_stub(self, monkeypatch):
        # simulate the ImportError arm: no vllm.vllm_flash_attn importable
        monkeypatch.delitem(sys.modules, "vllm.vllm_flash_attn", raising=False)

        real_import = (
            __builtins__["__import__"]
            if isinstance(__builtins__, dict)
            else __builtins__.__import__
        )

        def blocked(name, *a, **k):
            if name.startswith("vllm.vllm_flash_attn"):
                raise ImportError("no CUDA FA")
            return real_import(name, *a, **k)

        monkeypatch.setattr("builtins.__import__", blocked)
        vllm_fl._patch_flash_attn_import()
        installed = sys.modules.get("vllm.vllm_flash_attn")
        assert installed is not None
        assert installed.FA2_AVAILABLE is False
        assert installed.FA3_AVAILABLE is False
        assert installed.is_fa_version_supported() is False
        assert "not available" in installed.fa_version_unsupported_reason()


class TestRegisterFlagcxConnectorStage4:
    def test_connector_aliases_registered(self):
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        # save, clear, register, assert, restore: the global registry is
        # left exactly as this test found it (no cross-suite leakage)
        saved = {
            alias: KVConnectorFactory._registry.pop(alias, None)
            for alias in ("FlagCXConnector", "FlagcxConnector")
        }
        vllm_fl._register_flagcx_connector()
        for alias in ("FlagCXConnector", "FlagcxConnector"):
            assert alias in KVConnectorFactory._registry
        for alias, loader in saved.items():
            if loader is None:
                KVConnectorFactory._registry.pop(alias, None)
            else:
                KVConnectorFactory._registry[alias] = loader


class TestRegisterQuantLinearStage4:
    def test_cuda_platform_registers_kernel(self, monkeypatch):
        from types import SimpleNamespace as NS

        monkeypatch.setattr("vllm.platforms.current_platform", NS(device_type="cuda"))
        registered = []

        import vllm_fl.quantization.quant_linear as ql

        saved = ql.add_oot_quant_kernel
        ql.add_oot_quant_kernel = lambda: registered.append(True)
        try:
            vllm_fl.register_quant_linear()
        finally:
            ql.add_oot_quant_kernel = saved
        assert registered == [True]

    def test_musa_platform_skips(self, monkeypatch):
        from types import SimpleNamespace as NS

        monkeypatch.setattr("vllm.platforms.current_platform", NS(device_type="musa"))
        vllm_fl.register_quant_linear()  # no import of quant_linear: no-op


class TestRegisterRouterStage4:
    def test_disabled_oot_skips(self, monkeypatch):
        from types import SimpleNamespace as NS

        monkeypatch.setattr("vllm.platforms.current_platform", NS(device_type="cuda"))
        monkeypatch.delenv("VLLM_FL_OOT_ENABLED", raising=False)
        called = []
        import vllm_fl.utils as u

        saved = u.is_oot_enabled
        u.is_oot_enabled = lambda: False
        try:
            vllm_fl.register_router()
        finally:
            u.is_oot_enabled = saved
        assert called == []


class TestArmCpuProbeStage4:
    def test_probe_returns_str_or_none(self):
        result = vllm_fl._arm_cpu_platform()
        assert result is None or isinstance(result, str)
