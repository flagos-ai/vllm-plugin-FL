# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: vllm_fl.utils env-driven config arms.

``vllm_fl/utils.py`` (123 missing statements) holds the env-parsed op
configuration and whitelist/blacklist merge logic. These are pure
string/env transformations and run verbatim with ``monkeypatch.setenv``.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.supplementary]

utils_mod = pytest.importorskip("vllm_fl.utils")

import vllm_fl.utils as u


class TestOpConfigFromEnvStage4:
    def teardown_method(self):
        u._OP_CONFIG = None

    def test_unset_env_clears_config(self, monkeypatch):
        monkeypatch.delenv("VLLM_FL_OP_CONFIG", raising=False)
        u._load_op_config_from_env()
        assert u.get_op_config() is None

    def test_blank_env_clears_config(self, monkeypatch):
        monkeypatch.setenv("VLLM_FL_OP_CONFIG", "   ")
        u._load_op_config_from_env()
        assert u.get_op_config() is None

    def test_missing_file_raises(self, monkeypatch, tmp_path):
        monkeypatch.setenv("VLLM_FL_OP_CONFIG", str(tmp_path / "nope.json"))
        with pytest.raises(ValueError, match="file not found"):
            u._load_op_config_from_env()

    def test_invalid_json_raises(self, monkeypatch, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        monkeypatch.setenv("VLLM_FL_OP_CONFIG", str(bad))
        with pytest.raises(ValueError, match="Invalid .* JSON"):
            u._load_op_config_from_env()

    def test_non_dict_json_raises(self, monkeypatch, tmp_path):
        arr = tmp_path / "arr.json"
        arr.write_text("[1, 2]", encoding="utf-8")
        monkeypatch.setenv("VLLM_FL_OP_CONFIG", str(arr))
        with pytest.raises(ValueError, match="JSON object"):
            u._load_op_config_from_env()

    def test_non_string_values_raise(self, monkeypatch, tmp_path):
        bad = tmp_path / "vals.json"
        bad.write_text('{"k": 5}', encoding="utf-8")
        monkeypatch.setenv("VLLM_FL_OP_CONFIG", str(bad))
        with pytest.raises(ValueError, match="strings to strings"):
            u._load_op_config_from_env()

    def test_valid_config_loads(self, monkeypatch, tmp_path):
        good = tmp_path / "good.json"
        good.write_text('{"a": "b"}', encoding="utf-8")
        monkeypatch.setenv("VLLM_FL_OP_CONFIG", str(good))
        u._load_op_config_from_env()
        assert u.get_op_config() == {"a": "b"}


class TestWhitelistBlacklistMergeStage4:
    def test_whitelist_env_overrides_everything(self, monkeypatch):
        monkeypatch.setenv("VLLM_FL_FLAGOS_WHITELIST", "silu, gelu")
        monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST", raising=False)
        monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", raising=False)
        wl, bl = u.get_flag_gems_whitelist_blacklist()
        assert wl == ["silu", "gelu"]
        assert bl is None

    def test_whitelist_and_blacklist_conflict_raises(self, monkeypatch):
        monkeypatch.setenv("VLLM_FL_FLAGOS_WHITELIST", "a")
        monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST", "b")
        with pytest.raises(ValueError):
            u.get_flag_gems_whitelist_blacklist()

    def test_blacklist_env_parsed(self, monkeypatch):
        monkeypatch.delenv("VLLM_FL_FLAGOS_WHITELIST", raising=False)
        monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST", " a , b ,")
        monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", raising=False)
        wl, bl = u.get_flag_gems_whitelist_blacklist()
        assert wl is None
        assert bl == ["a", "b"]

    def test_blacklist_append_dedupes_and_extends(self, monkeypatch):
        monkeypatch.delenv("VLLM_FL_FLAGOS_WHITELIST", raising=False)
        monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST", "a, b")
        monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", " c , a , d ")
        _, bl = u.get_flag_gems_whitelist_blacklist()
        # insertion order preserved; dups skipped
        assert bl == ["a", "b", "c", "d"]

    def test_append_alone_extends_platform_blacklist(self, monkeypatch):
        monkeypatch.delenv("VLLM_FL_FLAGOS_WHITELIST", raising=False)
        monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST", raising=False)
        monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", "x, y")
        _, bl = u.get_flag_gems_whitelist_blacklist()
        # env blacklist unset: platform-config blacklist (kunlunxin YAML)
        # supplies the base; the append must extend, not replace, it.
        assert bl is not None
        assert bl[-2:] == ["x", "y"]
        assert len(set(bl)) == len(bl)  # deduped

    def test_blank_tokens_skipped(self, monkeypatch):
        monkeypatch.delenv("VLLM_FL_FLAGOS_WHITELIST", raising=False)
        monkeypatch.setenv("VLLM_FL_FLAGOS_BLACKLIST", " a , , b ")
        monkeypatch.delenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", raising=False)
        _, bl = u.get_flag_gems_whitelist_blacklist()
        assert bl == ["a", "b"]


class TestGetOotListsStage4:
    def test_oot_whitelist_none_by_default(self, monkeypatch):
        # Some vendor images ship OOT lists in the environment; pin the
        # unset default the test asserts on.
        monkeypatch.delenv("VLLM_FL_OOT_WHITELIST", raising=False)
        monkeypatch.delenv("VLLM_FL_OOT_BLACKLIST", raising=False)
        assert u.get_oot_whitelist() is None

    def test_oot_blacklist_none_by_default(self, monkeypatch):
        monkeypatch.delenv("VLLM_FL_OOT_WHITELIST", raising=False)
        monkeypatch.delenv("VLLM_FL_OOT_BLACKLIST", raising=False)
        # Some vendor platform configs ship a default oot_blacklist (metax:
        # masked_fill); stub the config layer so the "nothing set" default is
        # what the test asserts on, on every host.
        from vllm_fl.dispatch import config as dispatch_config

        monkeypatch.setattr(
            dispatch_config, "get_oot_blacklist", lambda: None
        )
        assert u.get_oot_blacklist() is None


class TestVendorMapsStage4:
    def test_get_device_type_known(self):
        assert u.get_device_type("nvidia") == "cuda"

    def test_get_device_name_kunlunxin(self):
        # kunlunxin resolves the cuda-shaped alias per platform.py map
        assert u.get_device_name("kunlunxin") in ("kunlunxin", "cuda")

    def test_get_device_control_env_var_paths(self):
        assert u.get_device_control_env_var("nvidia") == "CUDA_VISIBLE_DEVICES"
        assert u.get_device_control_env_var("kunlunxin") == "CUDA_VISIBLE_DEVICES"
        # ascend is not in the validated map: keeps the base-class placeholder
        assert u.get_device_control_env_var("ascend") == (
            "VLLM_DEVICE_CONTROL_ENV_VAR_PLACEHOLDER"
        )

    def test_device_control_env_var_override(self, monkeypatch):
        monkeypatch.setenv("FLAGOS_DEVICE_CONTROL_ENV_VAR", "MY_VISIBLE")
        assert u.get_device_control_env_var("nvidia") == "MY_VISIBLE"
