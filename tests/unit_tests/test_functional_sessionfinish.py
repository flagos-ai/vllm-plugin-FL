# SPDX-License-Identifier: Apache-2.0
"""Exercise functional shutdown hooks in real serial and xdist subprocesses."""

import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

# These tests spawn their own xdist workers; avoid nested parallel fan-out.
pytestmark = pytest.mark.serial
if os.environ.get("PYTEST_XDIST_WORKER"):
    # The probes inspect the controller's session-finish bookkeeping, so a
    # nested xdist worker would report its own id instead of "master".
    pytest.skip(
        "session-finish probes must run in the pytest controller",
        allow_module_level=True,
    )
ROOT = Path(__file__).resolve().parents[2]


def _run_probe(
    tmp_path,
    *,
    workers,
    fails=False,
    late_failure=False,
    metax_mask=None,
    setup_error=None,
):
    project = tmp_path / "project"
    project.mkdir()
    shutil.copyfile(
        ROOT / "tests/functional_tests/conftest.py", project / "conftest.py"
    )
    (project / "test_probe.py").write_text(
        f"def test_first(): assert True\ndef test_second(): assert {not fails!r}\n",
        encoding="utf-8",
    )
    (project / "finish_probe.py").write_text(
        "import json, os, sys, types\n"
        "if os.environ.get('PROBE_STUB_TORCH') == '1':\n"
        "    # Device-env probes exercise startup/reporting, not a GPU runtime.\n"
        "    parent = None\n"
        "    for name in ('torch', 'torch._inductor',\n"
        "                 'torch._inductor.compile_worker',\n"
        "                 'torch._inductor.compile_worker.subproc_pool'):\n"
        "        module = types.ModuleType(name)\n"
        "        module.__path__ = []\n"
        "        sys.modules[name] = module\n"
        "        if parent is not None:\n"
        "            setattr(parent, name.rsplit('.', 1)[-1], module)\n"
        "        parent = module\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "VISIBLE_AT_IMPORT = os.environ.get('MACA_VISIBLE_DEVICES')\n"
        "@pytest.hookimpl(wrapper=True, trylast=True)\n"
        "def pytest_sessionfinish(session, exitstatus):\n"
        "    result = yield\n"
        "    if os.environ.get('PROBE_LATE_FAILURE') == '1':\n"
        "        session.exitstatus = pytest.ExitCode.TESTS_FAILED\n"
        "    worker = os.environ.get('PYTEST_XDIST_WORKER', 'master')\n"
        "    (Path(os.environ['PROBE_MARKERS']) / (worker + '.json')).write_text(\n"
        "        json.dumps({'status': int(session.exitstatus),\n"
        "                    'visible_at_import': VISIBLE_AT_IMPORT,\n"
        "                    'maca': os.environ.get('MACA_VISIBLE_DEVICES'),\n"
        "                    'cuda': os.environ.get('CUDA_VISIBLE_DEVICES')}))\n"
        "    return result\n",
        encoding="utf-8",
    )
    markers = project / "markers"
    markers.mkdir()
    report = project / "report.json"
    junit = project / "junit.xml"
    env = os.environ.copy()
    env.update(
        {
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PROBE_MARKERS": str(markers),
            "PROBE_LATE_FAILURE": "1" if late_failure else "0",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    # Shutdown-only probes are CPU processes, not a nested hardware run.
    env.pop("FL_TEST_PLATFORM", None)
    if metax_mask is not None:
        env["FL_TEST_PLATFORM"] = "metax"
        env["PROBE_STUB_TORCH"] = "1"
        env["MACA_VISIBLE_DEVICES"] = metax_mask
        env["CUDA_VISIBLE_DEVICES"] = "wrong-inherited-mask"
    env.pop("PYTEST_ADDOPTS", None)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-c",
        os.devnull,
        "--rootdir",
        str(project),
        "-p",
        "xdist.plugin",
        "-p",
        "pytest_jsonreport.plugin",
        "-p",
        "finish_probe",
        "-q",
        "--junitxml",
        str(junit),
        "--json-report",
        "--json-report-file",
        str(report),
    ]
    if workers:
        command.extend(["-n", str(workers)])
    result = subprocess.run(
        command,
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    output = result.stdout + result.stderr
    if setup_error is not None:
        assert result.returncode != 0, output
        assert setup_error in output, output
        return markers, output
    assert result.returncode == int(fails or late_failure), output
    assert "node down" not in output.lower(), output
    assert "crashed worker" not in output.lower(), output
    assert "Not properly terminated" not in output, output
    expected_workers = {"master"} | {f"gw{i}" for i in range(workers)}
    assert {p.stem for p in markers.glob("*.json")} == expected_workers, output
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["summary"]["total"] == 2, output
    assert data["summary"].get("failed", 0) == int(fails), output
    assert data["summary"]["passed"] == 2 - int(fails), output
    testcases = ET.parse(junit).getroot().findall(".//testcase")
    assert len(testcases) == 2, output
    assert sum(t.find("failure") is not None for t in testcases) == int(fails), output
    return markers, output


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("fails", [False, True])
def test_finish_preserves_reports_exit_status_and_worker_handshake(
    tmp_path, workers, fails
):
    _, output = _run_probe(tmp_path, workers=workers, fails=fails)
    assert "1 failed, 1 passed" in output if fails else "2 passed" in output


def test_finish_preserves_status_changed_by_an_inner_hook(tmp_path):
    markers, _ = _run_probe(tmp_path, workers=0, late_failure=True)
    assert json.loads((markers / "master.json").read_text())["status"] == 1


@pytest.mark.parametrize("mask", ["2,3", "3,2"])
def test_metax_workers_are_pinned_before_import_and_preserve_physical_ids(
    tmp_path, mask
):
    markers, _ = _run_probe(tmp_path, workers=2, metax_mask=mask)
    for index, device in enumerate(mask.split(",")):
        data = json.loads((markers / f"gw{index}.json").read_text())
        assert data["visible_at_import"] == device
        assert data["maca"] == data["cuda"] == device
    # The controller keeps its original allocation for the serial stage.
    data = json.loads((markers / "master.json").read_text())
    assert data["maca"] == mask


def test_metax_functional_plan_keeps_collectives_outside_single_device_workers(
    monkeypatch,
):
    from tests.run import TestRunner
    from tests.utils import device_utils

    monkeypatch.setattr(device_utils, "get_device_count", lambda: 2)
    parallel, serial = TestRunner("metax", "c550", scope="functional").discover_tests()
    assert parallel.extra_args[parallel.extra_args.index("-m") + 1] == (
        "not multi_gpu and not serial"
    )
    assert serial.extra_args[serial.extra_args.index("-m") + 1] == "multi_gpu or serial"
    assert "-n" not in serial.extra_args
    assert "--timeout=240" in parallel.extra_args
    assert "--timeout=240" in serial.extra_args


def test_metax_oversubscription_is_a_configuration_failure(tmp_path):
    _run_probe(
        tmp_path,
        workers=2,
        metax_mask="2",
        setup_error="exceed visible devices",
    )


@pytest.mark.parametrize("serial, expected", [(False, False), (True, True)])
def test_only_the_optional_serial_functional_stage_can_have_empty_selection(
    monkeypatch, serial, expected
):
    from types import SimpleNamespace

    from tests.run import TestCase, TestRunner

    monkeypatch.setattr(
        "tests.run.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=5),
    )
    runner = TestRunner("metax", "c550", scope="functional")
    case = TestCase(
        name="functional serial (metax)" if serial else "functional (metax)",
        pytest_path="tests/functional_tests/",
        task="functional",
    )
    assert runner._run_single(case).passed is expected


def test_metax_native_timeout_is_reported_as_failure(monkeypatch):
    import subprocess

    from tests.run import TestCase, TestRunner

    def timed_out(command, **kwargs):
        assert kwargs["timeout"] == 600
        raise subprocess.TimeoutExpired(command, 600)

    monkeypatch.setattr("tests.run.subprocess.run", timed_out)
    case = TestCase(
        name="unit-serial (metax)", pytest_path="tests/unit_tests/", task="unit"
    )
    result = TestRunner("metax", "c550", scope="unit")._run_single(case)
    assert not result.passed
    assert "600s" in result.message
