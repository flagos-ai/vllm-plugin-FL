# Copyright (c) 2026 BAAI. All rights reserved.
"""register_oot_ops selection logic and the FusedMoE factory patch."""

import sys
from types import ModuleType

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl.ops.custom_ops as co  # noqa: E402


class TestRegisterOotOpsSelection:
    """The op-list resolution and registration loop, boundaries stubbed."""

    @pytest.fixture(autouse=True)
    def _stub_boundaries(self, monkeypatch):
        self.registered = []
        self.oracle_patched = []
        self.factory_patched = []

        # Replace OOT_OPS entries with recording doubles
        class _FakeOp:
            pass

        fake_oot = {
            "rms_norm": (_FakeOp, "fl::rms_norm"),
            "fused_moe": (_FakeOp, "fl::fused_moe"),
        }
        monkeypatch.setattr(co, "OOT_OPS", fake_oot)

        def fake_register_oot(
            _decorated_op_cls=None, _decorated_layer_cls=None, name=None
        ):
            self.registered.append(name)

        class _FakePluggable:
            @staticmethod
            def register_oot(_decorated_layer_cls=None, name=None):
                fake_register_oot(name=name)

        class _FakeCustomOp:
            @staticmethod
            def register_oot(_decorated_op_cls=None, name=None):
                fake_register_oot(name=name)

        monkeypatch.setattr(co, "PluggableLayer", _FakePluggable)
        monkeypatch.setattr(co, "CustomOp", _FakeCustomOp)
        monkeypatch.setattr(
            co,
            "_patch_unquantized_moe_oracle",
            lambda **kw: self.oracle_patched.append(
                "native" if kw.get("native") else 1
            ),
        )
        monkeypatch.setattr(
            co,
            "_patch_fused_moe_factory",
            lambda: self.factory_patched.append(1),
        )
        import vllm_fl.utils as _fl_utils

        monkeypatch.setattr(_fl_utils, "use_flaggems_op", lambda name: True)
        self._fl_utils = _fl_utils
        # neutral platform: no vendor branches
        fake_platforms = ModuleType("vllm.platforms")
        fake_platforms.current_platform = _ns(device_type="cuda", vendor_name="nvidia")
        monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
        import vllm_fl.dispatch.config.utils as cfg_utils

        monkeypatch.setattr(cfg_utils, "get_platform_name", lambda: "nvidia")
        yield

    def test_default_registers_every_oot_op(self, monkeypatch):
        monkeypatch.setattr(self._fl_utils, "is_oot_enabled", lambda: True)
        monkeypatch.setattr(self._fl_utils, "get_oot_blacklist", lambda: [])
        monkeypatch.setattr(self._fl_utils, "get_oot_whitelist", lambda: None)
        co.register_oot_ops()
        assert set(self.registered) == {"fl::rms_norm", "fl::fused_moe"}
        assert self.factory_patched == []
        assert self.oracle_patched == [1]

    def test_oot_disabled_only_patches_oracle(self, monkeypatch):
        monkeypatch.setattr(self._fl_utils, "is_oot_enabled", lambda: False)
        co.register_oot_ops()
        assert self.registered == []
        assert self.oracle_patched == [1]

    def test_explicit_whitelist_preserves_native_moe(self, monkeypatch):
        monkeypatch.setattr(self._fl_utils, "is_oot_enabled", lambda: True)
        monkeypatch.setattr(self._fl_utils, "get_oot_blacklist", lambda: [])
        monkeypatch.setattr(self._fl_utils, "get_oot_whitelist", lambda: None)
        co.register_oot_ops(whitelist=["rms_norm"])
        assert self.registered == ["fl::rms_norm"]
        assert self.oracle_patched == ["native"]

    def test_env_whitelist_drives_selection(self, monkeypatch):
        monkeypatch.setattr(self._fl_utils, "is_oot_enabled", lambda: True)
        monkeypatch.setattr(self._fl_utils, "get_oot_blacklist", lambda: [])
        monkeypatch.setattr(self._fl_utils, "get_oot_whitelist", lambda: ["rms_norm"])
        co.register_oot_ops()
        assert self.registered == ["fl::rms_norm"]
        # fused_moe excluded from the whitelist → oracle patched
        assert self.oracle_patched == [1]

    def test_blacklist_excludes_ops(self, monkeypatch):
        monkeypatch.setattr(self._fl_utils, "is_oot_enabled", lambda: True)
        monkeypatch.setattr(self._fl_utils, "get_oot_blacklist", lambda: ["fused_moe"])
        monkeypatch.setattr(self._fl_utils, "get_oot_whitelist", lambda: None)
        co.register_oot_ops()
        assert self.registered == ["fl::rms_norm"]
        assert self.oracle_patched == [1]

    def test_unknown_op_name_is_skipped(self, monkeypatch, caplog):
        monkeypatch.setattr(self._fl_utils, "is_oot_enabled", lambda: True)
        monkeypatch.setattr(self._fl_utils, "get_oot_blacklist", lambda: [])
        monkeypatch.setattr(self._fl_utils, "get_oot_whitelist", lambda: ["no_such_op"])
        co.register_oot_ops()
        assert self.registered == []
        assert any("not found in OOT_OPS" in r.message for r in caplog.records)


def _ns(**attrs):
    from types import SimpleNamespace

    return SimpleNamespace(**attrs)
