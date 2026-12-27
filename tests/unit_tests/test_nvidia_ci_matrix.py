# Copyright (c) 2026 BAAI. All rights reserved.
"""Check the NVIDIA task matrix against the original per-task inventory."""

import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/generate_matrix.py"


def test_cuda_image_matches_nvidia_ci():
    config = yaml.safe_load((ROOT / ".github/configs/nvidia.yml").read_text())
    image = config["ci_image"]
    assert re.fullmatch(r"harbor\.baai\.ac\.cn/plugin/[^@:\s]+:[0-9]{12}", image)
    assert f"IMAGE='{image}'" in (ROOT / "docs/usage/nvidia.md").read_text()
    dockerfile = (ROOT / "docker/cuda/Dockerfile").read_text()
    assert (
        next(
            line.split()[1]
            for line in dockerfile.splitlines()
            if line.startswith("FROM ")
        )
        == image
    )


def _generate(tmp_path, stage, changed_file=None):
    output = tmp_path / "matrix"
    args = [sys.executable, str(SCRIPT), "--platform", "nvidia", "--ci-stage", stage]
    if changed_file:
        changes = tmp_path / "changes"
        changes.write_text(changed_file)
        args.extend(["--changed-files", str(changes)])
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
def test_nvidia_hardware_matrix(tmp_path, stage):
    matrix = _generate(tmp_path, stage)
    assert {job["device"] for job in matrix["functional"]} == {"a100", "h20"}
    assert {job["device"] for job in matrix["unit"]} == {"a100", "h20"}
    assert {job["device"] for job in matrix["e2e"]} == {"a100", "h20"}


@pytest.mark.parametrize("stage", ["pr", "nightly", "weekly"])
def test_nvidia_preserves_original_tasks_and_case_counts(tmp_path, stage):
    matrix = _generate(tmp_path, stage)
    expected = {
        ("h20", "inference"): [
            ("qwen3_6", "27b_tp2_eager"),
            ("qwen4", "35b_a3b_tp2_graph"),
        ],
        ("a100", "inference"): [
            ("qwen3", "4b_tp2"),
            ("qwen3", "next_tp8"),
            ("qwen3_5", "35b_tp4"),
            ("minicpm", "o45_tp4"),
        ],
        ("a100", "serving"): [("qwen3", "next_tp8")],
    }
    for task in ("serving", "concurrent"):
        expected["h20", task] = [
            (model, f"{size}_tp2_{mode}")
            for model, size in (("qwen3_6", "27b"), ("qwen4", "35b_a3b"))
            for mode in ("eager", "graph")
        ]
    jobs = matrix["e2e"]
    assert Counter((job["device"], job["task"]) for job in jobs) == Counter(
        expected.keys()
    )
    for job in jobs:
        cases = json.loads(job["cases"])
        assert Counter((c["model"], c["case"]) for c in cases) == Counter(
            expected[job["device"], job["task"]]
        )


def test_shared_tp2_case_changes_select_h20_qwen4(tmp_path):
    matrix = _generate(
        tmp_path, "nightly", "tests/models/qwen3_6/35b_a3b_tp2_graph.yaml"
    )
    cases = [case for job in matrix["e2e"] for case in json.loads(job["cases"])]
    assert {job["device"] for job in matrix["e2e"]} == {"h20"}
    assert Counter(case["model"] for case in cases) == {"qwen3_6": 5, "qwen4": 5}
