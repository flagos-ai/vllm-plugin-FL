# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tests import run as test_runner
from tests.utils import device_utils


def test_musa_backend_uses_native_runtime(monkeypatch):
    monkeypatch.delenv("FL_TEST_PLATFORM", raising=False)
    monkeypatch.setattr(device_utils, "_BACKEND", "musa")
    monkeypatch.setitem(sys.modules, "torch_musa", ModuleType("torch_musa"))
    monkeypatch.setattr(
        device_utils,
        "torch",
        SimpleNamespace(
            musa=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 2,
            ),
            device=str,
        ),
    )

    assert device_utils.get_backend() == "musa"
    assert device_utils.get_device_count() == 2
    assert device_utils.get_device(1) == "musa:1"


@pytest.mark.parametrize("device_count", [0, 2])
def test_musa_functional_job_selects_native_backend(monkeypatch, device_count):
    monkeypatch.delenv("FL_BACKEND", raising=False)
    monkeypatch.setattr(device_utils, "get_device_count", lambda: device_count)
    runner = test_runner.TestRunner(platform="musa", device="s5000", scope="functional")

    (case,) = runner.discover_tests()

    assert case.extra_env == ({"FL_BACKEND": "musa"} if device_count else {})


def test_musa_replacement_worker_reuses_device_slot(tmp_path):
    pytest.importorskip("xdist")
    checkout = Path(__file__).resolve().parents[2]
    (tmp_path / "conftest.py").write_text(
        """import os
from pathlib import Path


def pytest_configure(config):
    worker_input = getattr(config, "workerinput", None)
    if worker_input is not None:
        # A replacement can start after the other worker has finished all tests.
        worker = worker_input["workerid"]
        assert os.environ["MTHREADS_VISIBLE_DEVICES"] == "4,5,6,7"
        Path(f"{worker}.device").write_text(os.environ["MUSA_VISIBLE_DEVICES"])
"""
    )
    (tmp_path / "test_workers.py").write_text(
        """import os

import pytest


@pytest.mark.parametrize("case", range(12))
def test_device(case):
    if os.environ["PYTEST_XDIST_WORKER"] == "gw0":
        os._exit(1)
"""
    )
    env = dict(
        os.environ,
        FL_TEST_PLATFORM="musa",
        FL_BACKEND="musa",
        MTHREADS_VISIBLE_DEVICES="4,5,6,7",
        MUSA_VISIBLE_DEVICES="2,3",
        PYTHONPATH=os.pathsep.join(
            filter(None, (str(checkout), os.environ.get("PYTHONPATH")))
        ),
        PYTEST_ADDOPTS="",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "xdist.plugin",
            "-p",
            "tests.functional_tests.conftest",
            "-n",
            "2",
            "--max-worker-restart=1",
            "test_workers.py",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert result.returncode == pytest.ExitCode.TESTS_FAILED, output
    assert "worker 'gw0' crashed" in output, output
    devices = {path.stem: path.read_text() for path in tmp_path.glob("*.device")}
    assert devices == {"gw0": "2", "gw1": "3", "gw2": "2"}, output
