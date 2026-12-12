# Copyright (c) 2026 BAAI.

import os
import re


def worker_device(worker_id, devices):
    match = re.fullmatch(r"gw(\d+)", worker_id or "")
    if match is None or len(devices) < 2:
        return None
    return devices[int(match.group(1)) % len(devices)]


def pytest_configure(config):
    if os.environ.get("FL_TEST_XDIST_DEVICE_PIN") != "1":
        return
    worker_id = os.environ.get("PYTEST_XDIST_WORKER", "")
    if not worker_id:
        return
    from tests.utils.device_utils import get_visible_device_env_var

    var = get_visible_device_env_var()
    devices = [d.strip() for d in os.environ.get(var, "").split(",") if d.strip()]
    device = worker_device(worker_id, devices)
    if device is not None:
        os.environ[var] = device
