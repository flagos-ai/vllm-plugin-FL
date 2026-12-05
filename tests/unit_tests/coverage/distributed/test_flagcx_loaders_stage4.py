# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: flagcx loader guards and fake-tensor checks.

``vllm_fl/distributed/device_communicators/flagcx.py`` (70 missing):
the wheel-binding loader's incomplete-API and module-restore arms, the
kunlunxin vendor gate with env precedence, and the trace-tensor
detection protecting collectives from FakeTensor data pointers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

fcx_mod = pytest.importorskip("vllm_fl.distributed.device_communicators.flagcx")

import vllm_fl.distributed.device_communicators.flagcx as fcx


class TestIsKunlunxinStage4:
    def test_env_vendor_wins(self, monkeypatch):
        monkeypatch.setenv("GEMS_VENDOR", "kunlunxin")
        assert fcx._is_kunlunxin() is True

    def test_env_other_vendor(self, monkeypatch):
        monkeypatch.setenv("GEMS_VENDOR", "hygon")
        assert fcx._is_kunlunxin() is False

    def test_platform_fallback(self, monkeypatch):
        monkeypatch.delenv("GEMS_VENDOR", raising=False)
        from types import SimpleNamespace as NS

        monkeypatch.setattr(
            "vllm.platforms.current_platform", NS(vendor_name="kunlunxin")
        )
        assert fcx._is_kunlunxin() is True


class TestIsTraceTensorStage4:
    def test_none_is_not_trace(self):
        assert fcx.is_trace_tensor(None) is False

    def test_plain_object_is_not_trace(self):
        assert fcx.is_trace_tensor("not-a-tensor") is False

    def test_real_tensor_is_not_trace(self):
        assert fcx.is_trace_tensor(torch.ones(2)) is False

    def test_meta_tensor_is_trace(self):
        assert fcx.is_trace_tensor(torch.ones(2, device="meta")) is True


class TestLoadFlagcxWheelBindingsStage4:
    def _write_api(self, tmp_path, complete=True):
        api = tmp_path / "wheel_api.py"
        body = "FLAGCXLibrary = 'LIB'\nbuffer_type = 'BT'\n"
        if complete:
            body += (
                "flagcxComm_t = 'COMM'\n"
                "flagcxDataTypeEnum = 'DTE'\n"
                "flagcxUniqueId = 'UID'\n"
                "flagcxRedOpTypeEnum = 'ROTE'\n"
            )
        api.write_text(body, encoding="utf-8")
        return api

    def test_incomplete_api_raises_import_error(self, tmp_path):
        api = self._write_api(tmp_path, complete=False)
        with pytest.raises(ImportError, match="Incomplete FlagCX API"):
            fcx._load_flagcx_wheel_bindings(api)

    def test_failed_exec_restores_module_entry(self, tmp_path):
        api = tmp_path / "bad_api.py"
        api.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
        mod_name = f"{fcx.__name__}._wheel_api"
        sentinel = object()
        sys.modules[mod_name] = sentinel
        with pytest.raises(RuntimeError, match="boom"):
            fcx._load_flagcx_wheel_bindings(api)
        # the previous module entry was restored
        assert sys.modules[mod_name] is sentinel
        del sys.modules[mod_name]

    def test_complete_api_returns_six_tuple(self, tmp_path):
        api = self._write_api(tmp_path, complete=True)
        result = fcx._load_flagcx_wheel_bindings(api)
        assert result == (
            "LIB",
            "BT",
            "COMM",
            "DTE",
            "UID",
            "ROTE",
        )


class TestLoadAmdFlagcxApiStage4:
    def test_loads_and_restores_on_failure(self, tmp_path):
        good = tmp_path / "amd_api.py"
        good.write_text("VALUE = 42\n", encoding="utf-8")
        api = fcx._load_amd_flagcx_api(Path(good))
        assert api.VALUE == 42

        bad = tmp_path / "bad_amd.py"
        bad.write_text("raise ValueError('nope')\n", encoding="utf-8")
        with pytest.raises(ValueError, match="nope"):
            fcx._load_amd_flagcx_api(Path(bad))
