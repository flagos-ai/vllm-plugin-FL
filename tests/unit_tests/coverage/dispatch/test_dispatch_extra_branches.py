# Copyright (c) 2026 BAAI. All rights reserved.
"""Supplementary tests for uncovered vllm_fl.dispatch core branches.

Targets the arms the existing core + supplementary suites leave unexercised:

* ``vllm_fl/dispatch/discovery.py`` — the generic ``except Exception`` arm
  of ``discover_from_env_modules`` (a module load failing with something
  other than ImportError is recorded as a failed env plugin), and the
  ``getattr(ep, "name", str(ep))`` fallback for entry points without a
  ``name`` attribute;
* ``vllm_fl/dispatch/builtin_ops.py`` — ``register_builtins``'s
  reference-registration failure warning, its plugin-discovery failure
  swallow, and the both-backends-fail orchestration that still reaches the
  vendor stage;
* ``vllm_fl/dispatch/manager.py`` — ``ensure_initialized``'s PID-mismatch
  re-initialization (the Windows multi-process safety arm: a manager copied
  into another process without ``os.register_at_fork`` support must
  re-register its builtins instead of trusting the stale state);
* ``vllm_fl/dispatch/policy.py`` — ``_policy_from_env``'s handling of a
  ``VLLM_FL_CONFIG`` path that is set but points at a missing file: the
  complete override is skipped and the platform config still applies.
"""

from __future__ import annotations

import logging
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

import vllm_fl.dispatch.builtin_ops as builtin_ops
import vllm_fl.dispatch.discovery as discovery
from vllm_fl.dispatch.manager import OpManager
from vllm_fl.dispatch.policy import policy_from_env


@pytest.fixture(autouse=True)
def _reset_discovered_plugins():
    """Keep the module-level discovered-plugin list isolated per test."""
    discovery.clear_discovered_plugins()
    yield
    discovery.clear_discovered_plugins()


def _stub_register_module(monkeypatch, name, register_builtins):
    """Point a ``...register_ops`` module name at a stub in sys.modules."""
    monkeypatch.setitem(
        sys.modules, name, SimpleNamespace(register_builtins=register_builtins)
    )


class TestDiscoverFromEnvModules:
    """discover_from_env_modules error arms."""

    def test_non_import_error_during_load_is_recorded(self, monkeypatch, caplog):
        """A module load failing with a non-ImportError exception takes the
        generic except arm: zero loads, the failure is recorded, and the
        error is logged (the ImportError arm is covered elsewhere)."""
        monkeypatch.setenv(discovery.PLUGIN_MODULES_ENV, "fl_extra_broken_plugin")

        def boom(name):
            raise RuntimeError("plugin machinery exploded")

        monkeypatch.setattr(discovery.importlib, "import_module", boom)
        with caplog.at_level(logging.ERROR, logger="vllm_fl.dispatch"):
            assert discovery.discover_from_env_modules(object()) == 0
        assert discovery.get_discovered_plugins() == [
            ("fl_extra_broken_plugin", "env_module", False)
        ]
        assert any(
            "Error loading plugin module fl_extra_broken_plugin" in record.getMessage()
            for record in caplog.records
        )


class TestDiscoverFromEntryPoints:
    """discover_from_entry_points entry-point naming."""

    def test_entry_point_without_name_uses_str_fallback(self, monkeypatch):
        """An entry point lacking a ``name`` attribute is recorded under its
        str() representation and still registers through its loaded callable."""

        class _NamelessEP:
            def load(self):
                return lambda reg: reg.append("nameless-ok")

        ep = _NamelessEP()
        monkeypatch.setattr(discovery, "_get_entry_points", lambda: [ep])
        registered = []
        assert discovery.discover_from_entry_points(registered) == 1
        assert registered == ["nameless-ok"]
        assert discovery.get_discovered_plugins() == [(str(ep), "entry_point", True)]


class TestRegisterBuiltinsFailures:
    """register_builtins stage-failure arms."""

    def test_reference_failure_warns_and_vendor_still_runs(self, monkeypatch, caplog):
        """A raising Reference registration logs a warning but the vendor
        and plugin stages still execute."""

        def broken_reference(reg):
            raise RuntimeError("reference backend down")

        _stub_register_module(
            monkeypatch,
            "vllm_fl.dispatch.backends.flaggems.register_ops",
            lambda reg: None,
        )
        _stub_register_module(
            monkeypatch,
            "vllm_fl.dispatch.backends.reference.register_ops",
            broken_reference,
        )
        stages = []
        monkeypatch.setattr(
            builtin_ops,
            "_register_vendor_backends",
            lambda reg: stages.append("vendor"),
        )
        monkeypatch.setattr(discovery, "discover_plugins", lambda reg: 0)
        with caplog.at_level(logging.WARNING, logger="vllm_fl.dispatch"):
            builtin_ops.register_builtins(object())
        assert stages == ["vendor"]
        assert any(
            "Failed to register Reference operators: reference backend down"
            in record.getMessage()
            for record in caplog.records
        )

    def test_all_backend_stages_fail_but_vendor_runs(self, monkeypatch, caplog):
        """Both FlagGems and Reference failing still warns twice and reaches
        the vendor stage and plugin discovery."""

        def broken(reg):
            raise RuntimeError("backend down")

        _stub_register_module(
            monkeypatch,
            "vllm_fl.dispatch.backends.flaggems.register_ops",
            broken,
        )
        _stub_register_module(
            monkeypatch,
            "vllm_fl.dispatch.backends.reference.register_ops",
            broken,
        )
        stages = []
        monkeypatch.setattr(
            builtin_ops,
            "_register_vendor_backends",
            lambda reg: stages.append("vendor"),
        )
        monkeypatch.setattr(discovery, "discover_plugins", lambda reg: 0)
        with caplog.at_level(logging.WARNING, logger="vllm_fl.dispatch"):
            builtin_ops.register_builtins(object())  # must not raise
        assert stages == ["vendor"]
        messages = [record.getMessage() for record in caplog.records]
        assert any("Failed to register FlagGems operators" in m for m in messages)
        assert any("Failed to register Reference operators" in m for m in messages)

    def test_plugin_discovery_failure_is_swallowed(self, monkeypatch, caplog):
        """A raising discover_plugins is logged at debug and never breaks
        the builtin registration."""

        def exploding_plugins(reg):
            raise RuntimeError("discovery exploded")

        _stub_register_module(
            monkeypatch,
            "vllm_fl.dispatch.backends.flaggems.register_ops",
            lambda reg: None,
        )
        _stub_register_module(
            monkeypatch,
            "vllm_fl.dispatch.backends.reference.register_ops",
            lambda reg: None,
        )
        stages = []
        monkeypatch.setattr(
            builtin_ops,
            "_register_vendor_backends",
            lambda reg: stages.append("vendor"),
        )
        monkeypatch.setattr(discovery, "discover_plugins", exploding_plugins)
        with caplog.at_level(logging.DEBUG, logger="vllm_fl.dispatch"):
            builtin_ops.register_builtins(object())  # must not raise
        assert stages == ["vendor"]
        assert any(
            "Plugin discovery failed: discovery exploded" in record.getMessage()
            for record in caplog.records
        )


class TestEnsureInitializedPidMismatch:
    """ensure_initialized's stale-PID arm (Windows multi-process safety)."""

    def test_pid_mismatch_reinitializes(self, monkeypatch):
        """A manager whose state was copied into another process (no
        os.register_at_fork on Windows) re-runs builtin registration and
        invalidates its caches instead of trusting the stale state."""
        if sys.modules.get("vllm.platforms") is None:
            platforms = ModuleType("vllm.platforms")
            platforms.current_platform = SimpleNamespace(vendor_name="nvidia")
            monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)

        manager = OpManager()
        manager.ensure_initialized()
        assert manager._state.initialized is True
        ops_before = set(manager._registry.snapshot().impls_by_op)
        epoch_before = manager.policy_epoch

        # Simulate the copied state: initialized in a foreign process.
        manager._state.init_pid = -1
        manager._dispatch_cache[("stale",)] = object()
        manager.ensure_initialized()

        assert manager._state.initialized is True
        assert manager._state.init_pid == os.getpid()
        assert manager.policy_epoch == epoch_before + 1
        # Duplicate registrations are rejected, so the op set is unchanged
        # and the stale cache entry was invalidated by the epoch bump path.
        assert set(manager._registry.snapshot().impls_by_op) == ops_before
        assert ("stale",) not in manager._dispatch_cache


class TestPolicyFromEnvMissingConfig:
    """_policy_from_env's missing-config-file arm."""

    def test_missing_config_file_falls_back_to_platform(
        self, clean_fl_env, monkeypatch, tmp_path
    ):
        """A VLLM_FL_CONFIG path that does not exist is skipped (not an
        error) and the platform config still provides the defaults."""
        import vllm_fl.dispatch.config as dispatch_config
        import vllm_fl.dispatch.policy as policy_module
        from vllm_fl.dispatch.config.utils import _CONFIG_DIR

        monkeypatch.setenv("VLLM_FL_CONFIG", str(tmp_path / "definitely-missing.yaml"))
        monkeypatch.setattr(
            dispatch_config, "get_config_path", lambda: _CONFIG_DIR / "nvidia.yaml"
        )
        # Keep the op-config seam hermetic: other tests in the session may
        # have loaded a VLLM_FL_OP_CONFIG value into the module global.
        monkeypatch.setattr(policy_module, "get_op_config", lambda: None)

        policy = policy_from_env()
        assert policy.prefer == "flagos"
        assert policy.allow_vendors == frozenset({"cuda"})
        assert "rms_norm" in policy.per_op_order_dict
