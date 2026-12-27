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


@pytest.mark.parametrize("stage", ["pr", "nightly", "weekly"])
def test_h20_model_job_preserves_task_case_pairs(tmp_path, stage):
    from tests.utils.platform_config import PlatformConfig

    jobs = _generate(tmp_path, stage, "h20")["e2e"]
    catalog = PlatformConfig.load("nvidia", "h20").get_e2e_tests()
    effective_stage = stage if catalog.tests.get(stage) else "nightly"
    expected = catalog.get_cases(stage=effective_stage)
    selected = []
    assert sum(job["task"] == "qwen4-all" for job in jobs) == 1
    for job in jobs:
        cases = json.loads(job["cases"])
        if job["task"] == "qwen4-all":
            assert job["case_stage"] == effective_stage
            assert {c["model"] for c in cases} == {"qwen4"}
            inventory = catalog.get_cases(stage=job["case_stage"], model="qwen4")
            assert {c["task"] for c in inventory} == {
                "inference",
                "serving",
                "concurrent",
            }
        else:
            assert all(c["model"] != "qwen4" for c in cases)
            inventory = catalog.get_cases(stage="nightly", task=job["task"])
        allowed = {(c["model"], c["case"]) for c in cases}
        selected.extend(c for c in inventory if (c["model"], c["case"]) in allowed)

    def counts(rows):
        return Counter((c["task"], c["model"], c["case"]) for c in rows)

    assert counts(selected) == counts(expected)
    assert len([c for c in selected if c["model"] == "qwen4"]) >= 6
