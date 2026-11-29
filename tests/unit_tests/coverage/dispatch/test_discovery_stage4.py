# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: plugin discovery registration paths.

``vllm_fl/dispatch/discovery.py`` (85 missing) resolves plugins from
entry points and the ``VLLM_FL_PLUGIN_MODULES`` env var. The
``_call_register_function`` contract (direct callables, module
``register`` attributes, failure logging) and the env-module loader
arms run verbatim with stub plugin modules.
"""

from __future__ import annotations

import sys
import types

import pytest

pytestmark = [pytest.mark.supplementary]

disc_mod = pytest.importorskip("vllm_fl.dispatch.discovery")

import vllm_fl.dispatch.discovery as disc


class TestCallRegisterFunctionStage4:
    def test_direct_callable_registered(self):
        calls = []

        def plugin(registry):
            calls.append(registry)

        assert disc._call_register_function(plugin, "REG", "src") is True
        assert calls == ["REG"]

    def test_module_register_attribute(self):
        calls = []
        module = types.ModuleType("plug")

        def register(registry):
            calls.append(registry)

        module.register = register
        assert disc._call_register_function(module, "REG", "src") is True
        assert calls == ["REG"]

    def test_module_vllm_fl_register_preferred(self):
        calls = []
        module = types.ModuleType("plug")

        def preferred(registry):
            calls.append(("preferred", registry))

        def register(registry):
            calls.append(("plain", registry))

        module.vllm_fl_register = preferred
        module.register = register
        assert disc._call_register_function(module, "REG", "src") is True
        assert calls == [("preferred", "REG")]

    def test_failing_callable_returns_false(self):
        def bad(registry):
            raise RuntimeError("boom")

        assert disc._call_register_function(bad, "REG", "src") is False

    def test_failing_register_returns_false(self):
        module = types.ModuleType("plug")

        def bad(registry):
            raise RuntimeError("boom")

        module.register = bad
        assert disc._call_register_function(module, "REG", "src") is False

    def test_no_register_function_returns_false(self):
        module = types.ModuleType("plug")  # no register attr
        assert disc._call_register_function(module, "REG", "src") is False


class TestDiscoverFromEnvModulesStage4:
    def teardown_method(self):
        disc._discovered_plugins.clear()

    def test_empty_env_returns_zero(self, monkeypatch):
        monkeypatch.delenv("VLLM_FL_PLUGIN_MODULES", raising=False)
        assert disc.discover_from_env_modules("REG") == 0

    def test_module_without_register_fails_gracefully(self, monkeypatch):
        stub = types.ModuleType("no_register_mod")
        monkeypatch.setitem(sys.modules, "no_register_mod", stub)
        monkeypatch.setenv("VLLM_FL_PLUGIN_MODULES", "no_register_mod")
        result = disc.discover_from_env_modules("REG")
        assert result == 0
        assert disc._discovered_plugins[-1] == (
            "no_register_mod",
            "env_module",
            False,
        )

    def test_module_with_register_loads(self, monkeypatch):
        stub = types.ModuleType("good_mod")
        registered = []

        def register(registry):
            registered.append(registry)

        stub.register = register
        monkeypatch.setitem(sys.modules, "good_mod", stub)
        monkeypatch.setenv("VLLM_FL_PLUGIN_MODULES", "good_mod")
        assert disc.discover_from_env_modules("REG") == 1
        assert registered == ["REG"]
        assert disc._discovered_plugins[-1] == ("good_mod", "env_module", True)

    def test_missing_module_import_fails_gracefully(self, monkeypatch):
        monkeypatch.setenv("VLLM_FL_PLUGIN_MODULES", "definitely_missing_mod_xyz")
        assert disc.discover_from_env_modules("REG") == 0
        assert disc._discovered_plugins[-1][2] is False


class TestPluginGroupConstantStage4:
    def test_plugin_group_name(self):
        assert disc.PLUGIN_GROUP == "vllm_fl.plugin"

    def test_env_var_name(self):
        assert disc.PLUGIN_MODULES_ENV == "VLLM_FL_PLUGIN_MODULES"
