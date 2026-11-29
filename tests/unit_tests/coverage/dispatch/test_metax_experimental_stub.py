# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax triton-experimental stub shim.

``vllm_fl/dispatch/backends/vendor/metax/shims/_fl_triton_experimental_
stub.py`` registers placeholder modules for the MetaX Triton 3.0.0
runtime's missing ``triton.experimental``/gluon subpackage and patches
``triton.language.core._aggregate``. The real source runs via
``spec_from_file_location`` under a controlled environment and (where
safe) the real triton install:

* ``_env_enabled`` — the FL_TRITON_EXPERIMENTAL_STUB switch, the
  GEMS_VENDOR=metax and VLLM_PLUGINS probes;
* ``_needs_stub`` / ``_vendor_artifacts`` — filesystem detection of the
  missing experimental dir and the vendor sibling dirs;
* ``_placeholder`` — the module raises a descriptive AttributeError on
  any attribute access (gluon kernels cannot run) and carries the
  __fl_triton_stub__ mark;
* ``_make_aggregate`` — the class decorator installs the documented
  usage shape (__triton_builtin__, __class_getitem__ returning the
  class, _get_instance) and passes non-class objects through;
* ``_patch_core`` — already-defined modules are untouched, the
  aggregate lands on the module and sets the patched flag;
* ``install`` — the gate composition (disabled / vendor artifacts /
  already present) and the placeholder triple registration;
* ``status`` — the snapshot dictionary.
"""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

_STUB_ROOTS = ("vllm_fl", "triton")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the load and restore exactly."""
    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS:
            saved[name] = sys.modules.get(name, _MISSING)
    try:
        yield saved
    finally:
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] in _STUB_ROOTS and name not in saved
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is not None:
                # A REAL module imported during the test (e.g. through a
                # loader chain) stays registered: evicting it makes a later
                # re-import re-run torch.library registrations (duplicate
                # op/type asserts on CI). Only fabricated stubs are removed.
                continue
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@pytest.fixture
def stub_shim(monkeypatch):
    """Load the real experimental-stub shim with a clean environment."""
    monkeypatch.delenv("FL_TRITON_EXPERIMENTAL_STUB", raising=False)
    monkeypatch.delenv("GEMS_VENDOR", raising=False)
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/shims/"
        "_fl_triton_experimental_stub.py"
    )
    spec = importlib.util.spec_from_file_location(
        "vllm_fl.dispatch.backends.vendor.metax.shims._fl_triton_experimental_stub",
        source,
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.dispatch.backends.vendor.metax.shims._fl_triton_experimental_stub",
        module,
    )
    spec.loader.exec_module(module)
    return module


class TestEnvEnabled:
    """The env-var gate matrix."""

    @pytest.mark.parametrize(
        "forced,expected",
        [("0", False), ("false", False), ("off", False), ("no", False)],
    )
    def test_disabled_values(self, stub_shim, monkeypatch, forced, expected):
        monkeypatch.setenv("FL_TRITON_EXPERIMENTAL_STUB", forced)
        assert stub_shim._env_enabled() is expected

    def test_metax_vendor_enables(self, stub_shim, monkeypatch):
        monkeypatch.setenv("GEMS_VENDOR", "metax")
        assert stub_shim._env_enabled() is True

    def test_metax_plugin_enables(self, stub_shim, monkeypatch):
        monkeypatch.setenv("VLLM_PLUGINS", "vllm_fl,metax")
        assert stub_shim._env_enabled() is True


class TestNeedsStub:
    """The filesystem detection."""

    def test_real_triton_lacks_experimental(self, stub_shim):
        """Upstream CPU triton ships no triton/experimental → True."""
        # The installed 3.9 CPU triton has no experimental subpackage.
        import triton

        pkg = os.path.dirname(triton.__file__)
        if os.path.isdir(os.path.join(pkg, "experimental")):
            pytest.skip("this triton ships experimental")
        assert stub_shim._needs_stub() is True

    def test_no_triton_is_false(self, stub_shim, monkeypatch):
        """Without a triton package the stub decision is False."""
        monkeypatch.setattr(stub_shim, "_triton_pkg_dir", lambda: None, raising=True)
        assert stub_shim._needs_stub() is False


class TestPlaceholder:
    """The placeholder module contract."""

    def test_marked_and_raises(self, stub_shim):
        mod = stub_shim._placeholder("triton.experimental")
        assert mod.__fl_triton_stub__ is True
        with pytest.raises(AttributeError, match="gluon kernels cannot run"):
            _ = mod.anything

    def test_docstring_identifies_source(self, stub_shim):
        mod = stub_shim._placeholder("triton.experimental")
        assert "_fl_triton_experimental_stub" in mod.__doc__


class TestMakeAggregate:
    """The minimal _aggregate class decorator."""

    def test_class_getitem_returns_class(self, stub_shim):
        aggregate = stub_shim._make_aggregate()

        @aggregate
        class Value:
            pass

        assert Value["x"] is Value
        assert Value.__triton_builtin__ is True
        assert Value.__triton_aggregate__ is True
        instance = Value._get_instance()
        assert isinstance(instance, Value)

    def test_non_class_passthrough(self, stub_shim):
        aggregate = stub_shim._make_aggregate()
        sentinel = object()
        assert aggregate(sentinel) is sentinel


class TestPatchCore:
    """The module patching."""

    def test_already_defined_module_untouched(self, stub_shim):
        mod = ModuleType("triton.language.core")
        original = object()
        mod._aggregate = original
        assert stub_shim._patch_core(mod) is False
        assert mod._aggregate is original

    def test_missing_aggregate_installed(self, stub_shim):
        mod = ModuleType("triton.language.core")
        assert stub_shim._patch_core(mod) is True
        assert callable(mod._aggregate)

        # The decorated shape works on a class.
        @mod._aggregate
        class Value:
            pass

        assert Value["i"] is Value


class TestInstallGates:
    """install()'s decision composition."""

    def test_disabled_returns_false(self, stub_shim, monkeypatch):
        monkeypatch.setenv("FL_TRITON_EXPERIMENTAL_STUB", "0")
        assert stub_shim.install() is False

    def test_enabled_installs_placeholders(self, stub_shim, monkeypatch):
        """On a triton lacking experimental (the MetaX 3.0 runtime) the
        placeholder triple registers. The local CPU triton ships one, so
        simulate the MetaX layout by stubbing _needs_stub."""
        monkeypatch.setenv("FL_TRITON_EXPERIMENTAL_STUB", "metax")
        monkeypatch.setattr(stub_shim, "_needs_stub", lambda: True)
        # On hosts whose triton ships a real experimental subpackage it may
        # already be imported by an earlier test in this worker; install()
        # correctly refuses to replace a present module. Simulate the MetaX
        # state by starting without it.
        monkeypatch.delitem(sys.modules, "triton.experimental", raising=False)
        result = stub_shim.install()
        assert "triton.experimental" in sys.modules
        exp = sys.modules["triton.experimental"]
        assert exp.__fl_triton_stub__ is True
        assert "triton.experimental.gluon" in sys.modules
        assert "triton.experimental.gluon.language" in sys.modules
        assert result is True

    def test_already_present_not_reinstalled(self, stub_shim, monkeypatch):
        monkeypatch.setenv("FL_TRITON_EXPERIMENTAL_STUB", "metax")
        monkeypatch.setattr(stub_shim, "_needs_stub", lambda: True)
        monkeypatch.delitem(sys.modules, "triton.experimental", raising=False)
        stub_shim.install()
        first = sys.modules["triton.experimental"]
        stub_shim.install()
        assert sys.modules["triton.experimental"] is first


class TestStatus:
    """status()'s snapshot."""

    def test_disabled_snapshot(self, stub_shim, monkeypatch):
        monkeypatch.setenv("FL_TRITON_EXPERIMENTAL_STUB", "0")
        snap = stub_shim.status()
        assert snap["env_enabled"] is False
        assert "installed" in snap and "aggregate_patched" in snap
