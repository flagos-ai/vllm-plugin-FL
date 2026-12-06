# Copyright 2025 BAAI. All rights reserved.

"""Pytest configuration for the multi-platform coverage suite.

This directory holds supplementary coverage tests that live inside the
standard ``tests/unit_tests`` discovery tree (collected automatically by
``tests/run.py --scope unit``).

The coverage suite owns two pieces of machinery that must stay inside
this tree (the PR is not allowed to touch any existing-pipeline file,
including the root ``tests/conftest.py``):

* registration of the ``supplementary`` / ``platforms(name)`` / ``area``
  markers, so bare pytest runs do not warn about unknown marks;
* the ``platforms`` collection gate: a test marked
  ``pytest.mark.platforms("kunlunxin")`` only runs when the session's
  active platform is among the listed names, and is skipped otherwise.
  The gate is scoped strictly to items collected from this directory —
  items from the rest of ``tests/unit_tests`` are never touched.

Active-platform resolution matches the runner's priority: the
``--platform`` CLI option first (injected by ``tests/run.py``), then the
``FL_TEST_PLATFORM`` environment variable.

The root ``tests/conftest.py`` fixtures (``device``, ``env_override``, ...)
and the ``tests/unit_tests/conftest.py`` mock factories stay available
because pytest loads every parent conftest as well.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

import pytest

_COVERAGE_ROOT = str(Path(__file__).resolve().parent)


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


@pytest.fixture
def clean_fl_env(monkeypatch):
    """Return a helper that clears every ``VLLM_FL_*`` env var for a test.

    Restores the previous values on teardown so coverage tests never
    leak environment state into each other.
    """
    fl_vars = [k for k in os.environ if k.startswith("VLLM_FL_")]
    for key in fl_vars:
        monkeypatch.delenv(key, raising=False)
