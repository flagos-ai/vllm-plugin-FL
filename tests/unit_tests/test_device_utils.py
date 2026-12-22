# SPDX-License-Identifier: Apache-2.0

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tests import run as test_runner
from tests.functional_tests import conftest as functional_tests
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


def test_musa_worker_pins_ordinal_within_visible_devices(monkeypatch):
    monkeypatch.setenv("FL_TEST_PLATFORM", "musa")
    monkeypatch.setenv("MTHREADS_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setenv("MUSA_VISIBLE_DEVICES", "2,3")

    functional_tests.pytest_configure(
        SimpleNamespace(workerinput={"workerid": "gw1", "fl_device_index": "1"})
    )

    assert os.environ["MUSA_VISIBLE_DEVICES"] == "3"
    assert os.environ["MTHREADS_VISIBLE_DEVICES"] == "4,5,6,7"
