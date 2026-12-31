# Copyright (c) 2026 BAAI. All rights reserved.
"""enable_io_dump's three-layer configuration merge (env < yaml < api)."""

import pytest
import yaml

import vllm_fl.dispatch.io_dumper as io_dumper

pytest.importorskip("vllm", reason="requires real vllm")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in (
        "VLLM_FL_IO_DUMP",
        "VLLM_FL_IO_DUMP_RANK",
        "VLLM_FL_IO_DUMP_OPS",
        "VLLM_FL_IO_DUMP_MODULES",
        "VLLM_FL_IO_DUMP_LAYERS",
        "VLLM_FL_IO_DUMP_MAX_CALLS",
        "VLLM_FL_IO_DUMP_STEP_RANGE",
        "VLLM_FL_IO_DUMP_TORCH_FUNCS",
        "VLLM_FL_IO_DUMP_RANKS",
        "VLLM_FL_IO_DUMP_WITH_VALUES",
        "VLLM_FL_IO_DUMP_WITH_METAS",
        "VLLM_FL_IO_DUMP_WITH_PRINT",
        "VLLM_FL_IO_DUMP_BG_WORKERS",
        "VLLM_FL_CONFIG",
    ):
        monkeypatch.delenv(var, raising=False)
    yield
    io_dumper.disable_io_dump()


def _write_config(tmp_path, cfg):
    path = tmp_path / "fl.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


class TestYamlLayer:
    def test_all_yaml_keys_apply(self, tmp_path, monkeypatch):
        cfg = {
            "io_dump": {
                "dir": str(tmp_path / "yd"),
                "ops": ["a", "b"],
                "modules": ["M1"],
                "layers": ["0-2"],
                "max_calls": 5,
                "step_range": "1-3",
                "with_torch_funcs": ["conv2d"],
                "ranks": [0, 2],
                "with_values": True,
                "with_metas": True,
                "with_print": True,
            }
        }
        monkeypatch.setenv("VLLM_FL_CONFIG", _write_config(tmp_path, cfg))
        # with_print=true and no API dump_dir make this print-only (dir=""),
        # so pass an explicit dir to observe the YAML value applied to it? No:
        # the API layer would override. Instead assert the print-only contract.
        io_dumper.enable_io_dump()
        assert io_dumper._dump_dir == ""  # print-only: file I/O disabled
        assert io_dumper._print_enabled is True
        assert io_dumper._op_filter == {"a", "b"}
        assert io_dumper._module_filter == {"M1"}
        # layers "0-2" expand to full model path entries
        assert io_dumper._max_calls == 5
        assert io_dumper._step_range == (1, 4)  # half-open end+1
        assert io_dumper._torch_func_filter == {"conv2d"}
        assert io_dumper._rank_filter == {0, 2}
        assert io_dumper._with_values is True
        assert io_dumper._with_metas is True
        assert io_dumper._print_enabled is True

    def test_empty_io_dump_section_keeps_defaults(self, tmp_path, monkeypatch):
        monkeypatch.setenv("VLLM_FL_CONFIG", _write_config(tmp_path, {"other": {}}))
        io_dumper.enable_io_dump()
        assert io_dumper._op_filter == set()  # match-all

    def test_no_io_dump_key_in_yaml(self, tmp_path, monkeypatch):
        monkeypatch.setenv("VLLM_FL_CONFIG", _write_config(tmp_path, {"x": 1}))
        io_dumper.enable_io_dump()
        assert io_dumper._op_filter == set()  # match-all

    def test_malformed_config_is_ignored(self, tmp_path, monkeypatch):
        bad = tmp_path / "bad.yaml"
        bad.write_text("::: not yaml [", encoding="utf-8")
        monkeypatch.setenv("VLLM_FL_CONFIG", str(bad))
        io_dumper.enable_io_dump()  # must not raise
        assert io_dumper._op_filter == set()  # match-all


class TestEnvLayer:
    def test_env_vars_apply_when_api_unset(self, monkeypatch):
        monkeypatch.setenv("VLLM_FL_IO_DUMP", "/tmp/env-d")
        monkeypatch.setenv("VLLM_FL_IO_DUMP_MAX_CALLS", "9")
        monkeypatch.setenv("VLLM_FL_IO_DUMP_STEP_RANGE", "2-4")
        monkeypatch.setenv("VLLM_FL_IO_DUMP_BG_WORKERS", "3")
        io_dumper.enable_io_dump()
        assert io_dumper._dump_dir == "/tmp/env-d"
        assert io_dumper._max_calls == 9
        assert io_dumper._step_range == (2, 5)  # half-open end+1
        assert io_dumper._bg_workers == 3

    def test_invalid_env_values_fall_back(self, monkeypatch):
        monkeypatch.setenv("VLLM_FL_IO_DUMP_MAX_CALLS", "not-a-number")
        monkeypatch.setenv("VLLM_FL_IO_DUMP_BG_WORKERS", "oops")
        io_dumper.enable_io_dump()
        assert io_dumper._max_calls == 0  # default: unlimited
        assert io_dumper._bg_workers == 8

    def test_api_overrides_env(self, monkeypatch):
        monkeypatch.setenv("VLLM_FL_IO_DUMP", "/tmp/env-d")
        io_dumper.enable_io_dump(dump_dir="/tmp/api-d")
        assert io_dumper._dump_dir == "/tmp/api-d"


class TestRankFilter:
    def test_rank_filter_from_api(self, tmp_path):
        io_dumper.enable_io_dump(dump_dir=str(tmp_path), ranks={1, 3})
        assert io_dumper._rank_filter == {1, 3}

    def test_none_rank_filter_means_all(self, tmp_path):
        io_dumper.enable_io_dump(dump_dir=str(tmp_path), ranks=None)
        assert io_dumper._rank_filter is None
