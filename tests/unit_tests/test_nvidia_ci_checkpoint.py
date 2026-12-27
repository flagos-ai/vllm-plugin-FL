# Copyright (c) 2026 BAAI. All rights reserved.
"""Exercise H20 checkpoint resolution without network or accelerators."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.utils.model_config import ModelConfig

SCRIPT = Path(__file__).resolve().parents[2] / ".github/scripts/nvidia/prepare_qwen4.py"


@pytest.fixture
def helper():
    spec = importlib.util.spec_from_file_location("prepare_qwen4", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _payloads():
    return {
        "config.json": json.dumps(
            {"model_type": "qwen4_moe", "text_config": {"dtype": "bfloat16"}}
        ).encode(),
        "model.safetensors.index.json": b'{"weight_map":{"w":"m.safetensors"}}',
        "m.safetensors": b"verified",
    }


def _manifest(helper, monkeypatch):
    files = {k: (hashlib.sha256(v).hexdigest(), len(v)) for k, v in _payloads().items()}
    monkeypatch.setattr(helper, "manifest", lambda: files)
    return files


def test_bf16_manifest_is_complete(helper):
    files = helper.manifest()
    assert len([f for f in files if f.endswith(".safetensors")]) == 33
    assert (
        sum(s for k, (_, s) in files.items() if k.endswith(".safetensors"))
        == 113646722552
    )
    assert {"config.json", "tokenizer_config.json", helper.INDEX} <= files.keys()
    for digest, size in files.values():
        assert len(bytes.fromhex(digest)) == 32
        assert size > 0


def test_prefer_mount_and_reject_incomplete_checkpoint(tmp_path, helper, monkeypatch):
    _manifest(helper, monkeypatch)
    monkeypatch.setattr(helper, "fetch", lambda *a: pytest.fail("unexpected download"))
    root = tmp_path / "Qwen" / helper.MODEL
    root.mkdir(parents=True)
    for name, data in _payloads().items():
        (root / name).write_bytes(data)
    assert helper.prepare(tmp_path) == root
    (root / "m.safetensors").write_bytes(b"short")
    with pytest.raises(ValueError, match="Wrong size"):
        helper.prepare(tmp_path)


@pytest.mark.parametrize("corrupt", [True, False])
def test_scratch_download_requires_integrity(helper, tmp_path, monkeypatch, corrupt):
    _manifest(helper, monkeypatch)
    monkeypatch.setattr(helper.tempfile, "mkdtemp", lambda **_: str(tmp_path))
    monkeypatch.setattr(
        helper.shutil, "disk_usage", lambda _: SimpleNamespace(free=2**38)
    )

    def download(cmd, check):
        path = Path(cmd[cmd.index("--output") + 1])
        assert check and cmd[-1] == f"{helper.BASE}/{path.name}"
        data = _payloads()[path.name]
        if corrupt and path.name == "m.safetensors":
            data = b"corrupt!"
        path.write_bytes(data)

    monkeypatch.setattr(helper.subprocess, "run", download)
    if corrupt:
        with pytest.raises(ValueError, match="Integrity check"):
            helper.prepare(tmp_path / "models")
    else:
        assert helper.prepare(tmp_path / "models") == tmp_path / helper.MODEL
    assert not (tmp_path / "models").exists()


def test_h20_paths_are_scoped(monkeypatch, tmp_path):
    path = str(tmp_path / "Qwen4-35B-A3B")
    monkeypatch.setenv("FL_CI_QWEN4_BF16", path)
    for mode in ("eager", "graph"):
        case = f"35b_a3b_tp2_{mode}"
        cfg = ModelConfig.load("qwen4", case, platform="nvidia", device="h20")
        assert cfg.engine_kwargs()["model"] == path
        assert (
            ModelConfig.load("qwen4", case, platform="nvidia", device="a100").model
            != path
        )
        assert (
            ModelConfig.load("qwen3_6", case, platform="nvidia", device="h20").model
            != path
        )
