# Copyright (c) 2026 BAAI. All rights reserved.

"""Shared fixtures for the coverage-focused unit tests.

Merges the isolation machinery the migrated tests rely on (previously
spread across worker/ops/quantization/patches conftests):

* ``fl_sys_modules`` — snapshot/restore of sys.modules entries under
  vllm/vllm_fl/flag_gems (+ torch_npu where relevant) so stub installs
  never leak across files. Autouse: some moved files install module-level
  stubs at collection time.
* ``clean_fl_env`` — clears every VLLM_FL_* env var per test.
* caplog attachment for the five dispatch loggers that set
  propagate=False.
"""

import contextlib
import logging
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

_COVERAGE_ROOT = str(Path(__file__).resolve().parent)
_STUB_ROOTS = ("vllm", "vllm_fl", "flag_gems", "torch_npu")

_MISSING = object()
_GCU_MODULE = "vllm_fl.dispatch.backends.vendor.gcu"
_FLAGGEMS_IMPL_MODULE = "vllm_fl.dispatch.backends.flaggems.impl"


def _is_module_link(name, root):
    return name == root or name.startswith(f"{root}.") or root.startswith(f"{name}.")


def _is_gcu_module_link(name):
    return _is_module_link(name, _GCU_MODULE)


def _is_flaggems_impl_link(name):
    return _is_module_link(name, _FLAGGEMS_IMPL_MODULE)


def _is_link_managed(name):
    return _is_gcu_module_link(name) or _is_flaggems_impl_link(name)


def _evict_module(name):
    module = sys.modules.pop(name, None)
    if not _is_link_managed(name):
        return
    parent_name, _, leaf = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if (
        module is not None
        and isinstance(parent, ModuleType)
        and vars(parent).get(leaf) is module
    ):
        del vars(parent)[leaf]


def _restore_module_links():
    # Dotted lookups and from-imports must see the same production module after
    # a test has replaced a package or restored its children independently.
    # Mirrored packages: gcu (tests swap the whole vendor tree) and the
    # flaggems impl family (supplementary tests evict a sibling, re-import it
    # under stubs, and restore only the sys.modules entry — leaving the parent
    # package attribute bound to the stub-loaded copy would make
    # ``import pkg.mod as m`` disagree with ``from pkg.mod import name``).
    for name, module in list(sys.modules.items()):
        if not _is_link_managed(name):
            continue
        if getattr(module, "__spec__", None) is None:
            continue
        parent_name, _, leaf = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if getattr(parent, "__spec__", None) is None:
            continue
        namespace = vars(parent)
        current = namespace.get(leaf, _MISSING)
        if current is _MISSING or getattr(current, "__name__", None) == name:
            namespace[leaf] = module


def _pin_real_parallel_state(saved: dict) -> None:
    """Re-inject the real vllm.distributed.parallel_state after any eviction.

    torch.library registers ops once per interpreter; re-importing the
    module re-runs ``direct_register_custom_op`` and raises. Import-system
    reachability of the original object prevents the re-run.
    """
    real = saved.get("vllm.distributed.parallel_state")
    if real is None or real is _MISSING:
        return
    if getattr(real, "__spec__", None) is None:
        return  # fabricated stub — leave it to the test's own restore
    saved["vllm.distributed.parallel_state"] = real


@pytest.fixture(autouse=True)
def fl_sys_modules():
    """Snapshot ``sys.modules`` and restore it exactly after the test.

    The torch dispatcher registers custom ops (e.g. vllm::all_reduce) once
    per interpreter; deleting vllm* modules and letting them re-import would
    re-run the registration and raise. Real vllm modules that were imported
    before the snapshot are therefore never evicted — only modules the test
    ADDED are removed, and a previously-absent entry stays restored-as-absent.
    On hosts where vllm was never imported the fixture behaves as before.
    """

    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS:
            saved[name] = sys.modules.get(name, _MISSING)
    # Entries whose saved module is a REAL (non-fabricated) vllm module and
    # which register dispatcher ops must survive the restore. A module is
    # treated as real when it carries a __spec__ from the site-packages path.
    real_vllm = {
        name
        for name, module in saved.items()
        if module is not _MISSING
        and getattr(module, "__spec__", None) is not None
        and getattr(module.__spec__, "origin", None)
        and "site-packages" in str(module.__spec__.origin)
        and name.split(".")[0] == "vllm"
    }
    # vllm.distributed.parallel_state registers torch dispatcher ops at import
    # (upstream direct_register_custom_op has no idempotence guard). Once its
    # real module object exists in this interpreter, a later re-import of the
    # package re-executes the registration and blows up. Pin it: keep the real
    # object reachable under its name even after a test replaced it, so the
    # import system never re-runs the body.
    _pin_real_parallel_state(saved)
    try:
        yield saved
    finally:
        # Real vllm modules register torch dispatcher ops at import time
        # (parallel_state: all_reduce, offloader/prefetch: wait_prefetch,
        # ...; upstream direct_register_custom_op has no idempotence guard).
        # Once a real module's body has executed in this interpreter, letting
        # the import system re-execute it raises "Tried to register an
        # operator ... multiple times". Modules may have been imported *during*
        # the test (absent from the setup snapshot), so pin every REAL
        # site-packages vllm module currently in sys.modules before the
        # eviction pass — the import system then never re-runs their bodies.
        for name, module in list(sys.modules.items()):
            if name.split(".")[0] != "vllm":
                continue
            spec = getattr(module, "__spec__", None)
            origin = getattr(spec, "origin", None) if spec is not None else None
            if origin and "site-packages" in str(origin) and name not in saved:
                saved[name] = module
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] in _STUB_ROOTS and name not in saved
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is not None:
                # A REAL site-packages module imported during the test (e.g.
                # through a loader chain) must stay registered: evicting it
                # would make a later re-import re-run torch.library op
                # registrations (CustomOp duplicate-name assert on CI).
                continue
            _evict_module(name)
        for name, module in saved.items():
            if module is _MISSING:
                if name in real_vllm:
                    # the real module may have been re-imported over the stub;
                    # keep whichever instance is loaded now rather than evicting
                    continue
                _evict_module(name)
            else:
                sys.modules[name] = module
        # vllm_fl modules FIRST-IMPORTED during this test (absent from the
        # setup snapshot) may have loaded while a fabricated vllm graph was
        # live — stub collaborators bound at import, cached with a real
        # __spec__ so the guards above keep them. Evicting the per-test delta
        # removes the corruption without touching pre-test identity (the
        # fused_moe_factory object-identity regression came from evicting
        # entries that existed BEFORE the file ran; this delta cannot).
        for name in [
            n
            for n in list(sys.modules)
            if n.split(".")[0] == "vllm_fl" and n not in saved
        ]:
            _evict_module(name)
        _restore_module_links()


@pytest.fixture
def clean_fl_env(monkeypatch):
    """Return a helper that clears every ``VLLM_FL_*`` env var for a test."""
    fl_vars = [k for k in os.environ if k.startswith("VLLM_FL_")]
    for key in fl_vars:
        monkeypatch.delenv(key, raising=False)

    def _set(key: str, value: str):
        monkeypatch.setenv(key, value)

    return _set


_LOGGER_NAMES = [
    "vllm_fl.dispatch",
    "vllm_fl.dispatch.io_common",
    "vllm_fl.dispatch.io_dump",
    "vllm_fl.dispatch.io_print",
    "vllm_fl.dispatch.logger_manager",
]


@pytest.fixture(autouse=True)
def _attach_caplog_to_dispatch_loggers(caplog):
    """Attach caplog directly to dispatch loggers with propagate=False."""
    attached = []
    for name in _LOGGER_NAMES:
        lgr = logging.getLogger(name)
        if caplog.handler not in lgr.handlers:
            lgr.addHandler(caplog.handler)
            attached.append(lgr)
    yield
    for lgr in attached:
        lgr.removeHandler(caplog.handler)


@pytest.fixture(autouse=True, scope="module")
def _defuse_stubs_after_file():
    """Keep this file's sys.modules side effects from reaching later files.

    Two eviction classes at each coverage file's teardown:

    * spec-less vllm/vllm_fl entries — fabricated ModuleType stubs (they
      never carry ``__spec__``; real site-packages modules always do) that
      per-test restores re-inserted after the last test;
    * vllm_fl.* entries first-imported DURING this file — production
      modules loaded while a fabricated vllm graph was live bind stub
      collaborators (broken triton kernels, stub bases) yet carry a real
      ``__spec__``, surviving every spec-based guard. Only the delta over
      the file-start snapshot is evicted, so modules imported before this
      file (identity-sensitive base tests rely on them) keep their object
      identity. Re-import is safe: the vllm_fl modules register through
      vllm's CustomOp.register_oot (an idempotent dict registry), never
      torch.library defs.
    """
    # vllm/vllm_fl plus triton: fabricated triton entries (spec-less) are
    # what poison later imports of vllm_fl kernel modules (a plain function
    # replaces the @triton.jit kernel). Other stub roots (flag_gems etc.)
    # are per-test fabricated with their own restore and must not be touched
    # here — evicting them mid-session breaks in-file consumers on Windows.
    _defusal_roots = ("vllm", "vllm_fl", "triton")
    before = frozenset(
        n for n in list(sys.modules) if n.split(".")[0] in _defusal_roots
    )
    yield
    for name in [n for n in list(sys.modules) if n.split(".")[0] in _defusal_roots]:
        mod = sys.modules.get(name)
        # Production-installed fallback: vllm_fl/__init__ replaces a failed
        # CUDA-extension import with a spec-less 'vllm.vllm_flash_attn' stub
        # on non-nvidia hosts. Evicting it makes the next file's
        # mm_encoder_attention import chain re-import the real
        # vllm.vllm_flash_attn, which raises ImportError on CPU-only hosts
        # (fa_utils has no guard for that path). Its signature (FA2_AVAILABLE
        # attribute) distinguishes it from test-fabricated leaves.
        if (
            name == "vllm.vllm_flash_attn"
            and mod is not None
            and hasattr(mod, "FA2_AVAILABLE")
        ):
            continue
        if (
            mod is None
            or getattr(mod, "__spec__", None) is None
            or name.split(".")[0] == "vllm_fl"
            and name not in before
        ):
            _evict_module(name)
    _restore_module_links()


def pytest_configure(config):
    """Register the coverage-suite markers on this session."""
    for line in (
        (
            "supplementary: coverage-suite test beyond the core suites "
            "(lives under tests/unit_tests/coverage/)"
        ),
        (
            "platforms(name): gate a test to the listed platforms "
            "(skip when the session platform is not among them; gate is the "
            "pytest_collection_modifyitems step in tests/unit_tests/"
            "coverage/conftest.py)"
        ),
        "area(name): area tag used by the per-area coverage report",
    ):
        config.addinivalue_line("markers", line)


def _active_platform(config) -> str:
    """Resolve the platform this pytest session was started for.

    Priority matches the runner: the CLI option first, then the
    ``FL_TEST_PLATFORM`` environment variable. An option that is not
    registered (bare pytest without the runner) resolves to "".
    """
    value = ""
    with contextlib.suppress(ValueError, KeyError):
        value = config.getoption("--platform") or ""
    return value or os.environ.get("FL_TEST_PLATFORM", "")


def _is_under_coverage_root(item_root: str) -> bool:
    """True when the item's directory lives under this conftest's tree.

    Both sides come from ``Path.resolve()``, so they already use the
    native separator; the comparison only needs a suffix check.
    """
    return item_root == _COVERAGE_ROOT or item_root.startswith(_COVERAGE_ROOT + os.sep)


def pytest_collection_modifyitems(config, items):
    """Skip coverage tests gated to another platform.

    A nested conftest's collection hook receives every session item, so
    filter by path containment first: only items whose file lives under
    ``tests/unit_tests/coverage`` are considered. Everything else is left
    exactly as the root conftest delivered it.
    """
    active = _active_platform(config)
    for item in items:
        try:
            item_root = str(Path(item.path).resolve().parent)
        except Exception:  # pragma: no cover - defensive path handling
            continue
        if not _is_under_coverage_root(item_root):
            continue
        marker = item.get_closest_marker("platforms")
        if marker is None:
            continue
        allowed = marker.args
        if active not in allowed:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"supplementary platform gate: requires one of "
                    f"{list(allowed)}, session platform is {active or 'unset'!r}"
                )
            )
