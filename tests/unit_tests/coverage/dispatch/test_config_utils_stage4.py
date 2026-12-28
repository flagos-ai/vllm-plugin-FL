# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: dispatch config resolution.

``vllm_fl/dispatch/config/utils.py`` (60 missing): platform detection
with env override, config path resolution (aliases, the gcu→enflame
remap, arch-specific configs), YAML loading, and the per-op
order/blacklist/whitelist extraction.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

pytestmark = [pytest.mark.supplementary]

cfg_mod = pytest.importorskip("vllm_fl.dispatch.config.utils")

import vllm_fl.dispatch.config.utils as cu


class TestArchConfigNameStage4:
    def test_non_nvidia_returns_none(self):
        assert cu._get_arch_config_name("kunlunxin") is None

    def test_nvidia_without_env_flag_returns_none(self, monkeypatch):
        monkeypatch.delenv("VLLM_FL_HOPPER_LONG_CONTEXT_OPT", raising=False)
        assert cu._get_arch_config_name("nvidia") is None

    def test_nvidia_env_flag_capability_probe(self, monkeypatch):
        monkeypatch.setenv("VLLM_FL_HOPPER_LONG_CONTEXT_OPT", "1")
        monkeypatch.setattr(
            "vllm.platforms.current_platform",
            NS(get_device_capability=lambda: NS(major=9)),
        )
        assert cu._get_arch_config_name("nvidia") == "nvidia_hopper"

    def test_capability_probe_failure_returns_none(self, monkeypatch):
        monkeypatch.setenv("VLLM_FL_HOPPER_LONG_CONTEXT_OPT", "true")

        def boom():
            raise RuntimeError("no device")

        monkeypatch.setattr(
            "vllm.platforms.current_platform",
            NS(get_device_capability=boom),
        )
        assert cu._get_arch_config_name("nvidia") is None


class TestGetPlatformNameStage4:
    def test_current_platform_vendor_reported(self):
        name = cu.get_platform_name()
        assert isinstance(name, str) and name != ""


class TestGetConfigPathStage4:
    def test_known_platform_resolves_yaml(self):
        path = cu.get_config_path("kunlunxin")
        assert path is not None
        assert path.name == "kunlunxin.yaml"

    def test_gcu_remaps_to_enflame(self):
        path = cu.get_config_path("gcu")
        assert path is not None
        assert path.name == "enflame.yaml"

    def test_unknown_platform_returns_none(self):
        assert cu.get_config_path("no_such_platform") is None


class TestLoadPlatformConfigStage4:
    def test_known_platform_loads_dict(self):
        config = cu.load_platform_config("kunlunxin")
        assert isinstance(config, dict)

    def test_unknown_platform_returns_none(self):
        assert cu.load_platform_config("no_such_platform") is None


class TestConfigExtractionStage4:
    def test_get_per_op_order_from_dict(self):
        # top-level "per_op" key; list and single-string backends both
        # normalize to lists
        cfg = {"per_op": {"silu": ["vendor", "flagos"], "gelu": "reference"}}
        assert cu.get_per_op_order(cfg) == {
            "silu": ["vendor", "flagos"],
            "gelu": ["reference"],
        }

    def test_get_per_op_order_empty_returns_none(self):
        assert cu.get_per_op_order({}) is None

    def test_get_per_op_order_none_config(self):
        assert cu.get_per_op_order(None) is None or isinstance(
            cu.get_per_op_order(None), dict
        )

    def test_get_flagos_blacklist(self):
        cfg = {"flagos_blacklist": ["a", "b"]}
        assert cu.get_flagos_blacklist(cfg) == ["a", "b"]

    def test_get_flagos_blacklist_empty(self):
        assert cu.get_flagos_blacklist({}) == []

    def test_get_flagos_whitelist(self):
        cfg = {"flagos_whitelist": ["x"]}
        assert cu.get_flagos_whitelist(cfg) == ["x"]

    def test_get_oot_blacklist(self):
        cfg = {"oot_blacklist": ["y"]}
        assert cu.get_oot_blacklist(cfg) == ["y"]

    def test_non_list_blacklist_returns_none(self):
        assert cu.get_flagos_blacklist({"flagos_blacklist": "oops"}) is None

    def test_get_effective_config_returns_dict(self):
        result = cu.get_effective_config()
        assert isinstance(result, dict)

    def test_get_vendor_device_map_shape(self):
        vdm = cu.get_vendor_device_map()
        assert isinstance(vdm, dict)
        assert "nvidia" in vdm
