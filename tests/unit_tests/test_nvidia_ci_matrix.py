# Copyright (c) 2026 BAAI. All rights reserved.
"""Check the NVIDIA task matrix against the original per-task inventory."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github/scripts/generate_matrix.py"


def _generate(tmp_path, stage):
    output = tmp_path / "matrix"
    args = [sys.executable, str(SCRIPT), "--platform", "nvidia", "--ci-stage", stage]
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
