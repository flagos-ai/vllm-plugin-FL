# Copyright (c) 2026 BAAI. All rights reserved.

"""Platform guard and registry isolation for the HY4 unit tests.

The HY4 tests (main #453, H100 FlagOS support) target the NVIDIA
platform and carry no platform guard of their own: on any other vendor
their platform mocks are incomplete and the tests raise instead of
skipping. Under this branch's CI every platform runs the full unit
tree, so keep them out of collection outside NVIDIA.

Guarding at collection time (collect_ignore_glob) rather than by
marking collected items: a file that fails during import produces
collection errors no marker can reach, and on older vendor triton
stacks the HY4 import chain does exactly that.

``FL_TEST_PLATFORM`` is always set by ``tests/run.py``; local runs
without it default to collecting the tests (NVIDIA developers).
"""

import os
from types import SimpleNamespace

import pytest

_PLATFORM = os.environ.get("FL_TEST_PLATFORM", "nvidia").lower()

if _PLATFORM != "nvidia":
    collect_ignore_glob = ["test_hy_v4*"]


def pytest_collection_modifyitems(config, items):
    # Kept for reporting: anything that still slips through collection
    # (e.g. a hy_v4 file imported by another module) is skipped with an
    # explicit reason instead of running.
    if _PLATFORM == "nvidia":
        return
    skip = pytest.mark.skip(
        reason=f"HY4 tests target the NVIDIA platform (FL_TEST_PLATFORM={_PLATFORM})"
    )
    for item in items:
        basename = os.path.basename(str(item.fspath))
        if basename.startswith("test_hy_v4"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def hy4_shared_registry_isolation(request, monkeypatch):
    if request.node.fspath.basename not in (
        "test_hy_v4_selected_paths.py",
        "test_hy_v4_review_contracts.py",
    ):
        yield
        return
    from vllm import platforms
    from vllm.platforms.interface import DeviceCapability

    from vllm_fl.dispatch import builtin_ops
    from vllm_fl.dispatch.backends.flaggems.impl import mla_ops
    from vllm_fl.dispatch.backends.vendor.cuda.impl import mla
    from vllm_fl.dispatch.config import utils as config_utils
    from vllm_fl.dispatch.manager import reset_default_manager
    from vllm_fl.models.hy4 import runtime

    # These host-side contracts select NVIDIA providers. Keep their platform
    # metadata and policy profile consistent with the CUDA registry below.
    # Public operator implementations still come from the installed libraries.
    monkeypatch.setitem(
        platforms.__dict__,
        "current_platform",
        SimpleNamespace(
            vendor_name="nvidia",
            is_cuda=lambda: True,
            get_device_capability=lambda: DeviceCapability(9, 0),
            has_device_capability=lambda capability: capability <= 90,
        ),
    )
    monkeypatch.setattr(config_utils, "get_platform_name", lambda: "nvidia")

    monkeypatch.setattr(
        builtin_ops, "_get_current_vendor_backend_dirs", lambda *_: "cuda"
    )
    monkeypatch.setattr(
        mla, "has_device_kernel", lambda *a: runtime.has_device_kernel(*a)
    )
    monkeypatch.setattr(
        mla_ops, "use_flaggems_op", lambda name: runtime.use_flaggems_op(name)
    )
    reset_default_manager()
    yield
    reset_default_manager()


@pytest.fixture
def prefer_native():
    from vllm_fl.dispatch.policy import SelectionPolicy, policy_context

    with policy_context(SelectionPolicy.from_dict(prefer="vendor")):
        yield
