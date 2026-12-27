# Copyright (c) 2026 BAAI. All rights reserved.
"""Check that independent hardware queues preserve every NVIDIA test."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/generate_matrix.py"


def _generate(tmp_path, stage, device=None):
    output = tmp_path / (device or "all")
    args = [sys.executable, str(SCRIPT), "--platform", "nvidia", "--ci-stage", stage]
    if device:
        args.extend(["--device", device])
    subprocess.run(
        args, cwd=ROOT, env={**os.environ, "GITHUB_OUTPUT": str(output)}, check=True
    )
    return {
        name: json.loads(value)
        for name, value in (
            item.split("<<EOF\n")
            for item in output.read_text().split("\nEOF\n")
            if item
        )
    }


@pytest.mark.parametrize("stage", ["pr", "nightly", "weekly"])
def test_device_queues_cover_full_matrix(tmp_path, stage):
    combined = _generate(tmp_path, stage)
    devices = ["h20", "a100"]
    by_device = {dev: _generate(tmp_path, stage, dev) for dev in devices}
    assert set(combined) == {"unit", "functional", "e2e", "benchmark"}
    for name, jobs in combined.items():
        split = []
        for dev, matrix in by_device.items():
            assert all(job["device"] == dev for job in matrix[name])
            split.extend(matrix[name])
        assert Counter(json.dumps(x, sort_keys=True) for x in jobs) == Counter(
            json.dumps(x, sort_keys=True) for x in split
        )
    for matrix in by_device.values():
        assert matrix["unit"]
        assert matrix["e2e"]


def test_unknown_device_is_an_error(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        _generate(tmp_path, "pr", "unknown")


@pytest.mark.parametrize(
    "changed_path",
    [
        "tests/compatibility/vllm_032/test_model_runner.py",
        "vllm_fl/kv_cache/__init__.py",
    ],
)
def test_compatibility_changes_trigger_nvidia(tmp_path, changed_path):
    changes = tmp_path / "changes"
    changes.write_text(changed_path + "\n")
    output = tmp_path / "output"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT.with_name("detect_platforms.py")),
            "--changed-files",
            str(changes),
        ],
        cwd=ROOT,
        env={**os.environ, "GITHUB_OUTPUT": str(output)},
        check=True,
    )
    assert "nvidia" in json.loads(output.read_text().splitlines()[1])
