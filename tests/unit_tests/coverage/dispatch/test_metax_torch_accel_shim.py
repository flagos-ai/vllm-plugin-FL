# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax torch.accelerator boot shim.

``vllm_fl/dispatch/backends/vendor/metax/shims/_fl_metax_torch_accel.py``
proxies ``torch.accelerator`` attributes missing on the MetaX torch 2.8
build to their ``torch.cuda`` equivalents, through a meta-path finder
that patches the module on first import (and detaches afterwards). The
module-level ``install()`` runs on real import, so the tests drive the
real source via ``spec_from_file_location`` with controllable
environment and a fabricated torch.accelerator module:

* the kill switch (FL_METAX_TORCH_ACCEL_PATCH=0/false/no/off/empty);
* ``_patch`` — missing aliases become cuda proxies named after their
  source, already-present attributes are untouched, the
  empty_host_cache noop, and the recorded status detail;
* ``_cuda_proxy`` — late binding through torch.cuda with the
  AttributeError for unknown names;
* ``install`` — direct patch when torch.accelerator is already
  imported, finder arming when it is not, the double-arm guard, and
  the metax-gate skip;
* ``_Finder.find_spec`` — passthrough for other module names, gate
  refusal, and the loader wrapping of a real spec;
* ``_Loader.exec_module`` — patches the freshly imported module and
  detaches the finder.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

_STUB_ROOTS = ("vllm_fl",)
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the fabricated modules and restore."""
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
def accel_shim(monkeypatch, tmp_path):
    """Load the real boot shim with controllable gate and target module.

    The metax gate (a sibling module) is stubbed via sys.modules so the
    shim's relative import resolves to a controllable flag.
    """
    gate_on = [True]

    class _Gate(ModuleType):
        def metax_active(self_inner):
            return gate_on[0]

    gate = _Gate("_fl_metax_gate_stub")
    gate.metax_active = lambda: gate_on[0]
    gate_name = "vllm_fl.dispatch.backends.vendor.metax.shims._fl_metax_gate"
    monkeypatch.setitem(sys.modules, gate_name, gate)

    # A fresh torch.accelerator stand-in per test.
    class _Accel(ModuleType):
        pass

    def fresh_accel():
        accel = _Accel("torch.accelerator")
        # One attribute pre-present to exercise the untouched branch.
        accel.empty_cache = lambda *a: "builtin"
        return accel

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/shims/"
        "_fl_metax_torch_accel.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.metax.shims._fl_metax_torch_accel"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    return SimpleNamespace(module=module, gate_on=gate_on, fresh_accel=fresh_accel)


class TestEnabledKillSwitch:
    """The FL_METAX_TORCH_ACCEL_PATCH switch."""

    @pytest.mark.parametrize("off", ["", "0", "false", "no", "off", "FALSE"])
    def test_disabled_values(self, accel_shim, monkeypatch, off):
        monkeypatch.setenv("FL_METAX_TORCH_ACCEL_PATCH", off)
        assert accel_shim.module._enabled() is False

    @pytest.mark.parametrize("on", ["1", "true", "YES", "random"])
    def test_enabled_values(self, accel_shim, monkeypatch, on):
        monkeypatch.setenv("FL_METAX_TORCH_ACCEL_PATCH", on)
        assert accel_shim.module._enabled() is True


class TestCudaProxy:
    """The late-binding torch.cuda proxy."""

    def test_proxy_binds_late(self, accel_shim):
        proxy = accel_shim.module._cuda_proxy("memory_allocated")
        assert proxy.__name__ == "memory_allocated"
        # torch.cuda.memory_allocated resolves without device init on CPU builds.
        assert proxy() == 0

    def test_proxy_unknown_name_raises(self, accel_shim):
        proxy = accel_shim.module._cuda_proxy("definitely_not_a_cuda_fn")
        with pytest.raises(AttributeError, match="torch.cuda"):
            proxy()


class TestPatch:
    """_patch's alias installation contract."""

    def test_missing_aliases_added(self, accel_shim):
        accel = accel_shim.fresh_accel()
        added = accel_shim.module._patch(accel)
        assert added is True
        assert "memory_stats" in accel_shim.module._STATE["patched"]
        # The proxy resolves through torch.cuda.
        assert callable(accel.memory_stats)
        assert accel.empty_host_cache() is None

    def test_present_attributes_untouched(self, accel_shim):
        accel = accel_shim.fresh_accel()
        accel_shim.module._patch(accel)
        # Pre-present empty_cache was NOT replaced.
        assert accel.empty_cache() == "builtin"

    def test_all_present_records_detail(self, accel_shim):
        # Pre-install every alias plus empty_host_cache.
        accel = accel_shim.fresh_accel()
        for dst, _src in accel_shim.module._ALIASES:
            setattr(accel, dst, lambda *a: None)
        accel.empty_host_cache = lambda *a: None
        added = accel_shim.module._patch(accel)
        assert added is False
        assert accel_shim.module._STATE["detail"] == "all attrs present"


class TestInstall:
    """install()'s direct-patch vs finder-arming decision."""

    def test_kill_switch_skips(self, accel_shim, monkeypatch):
        monkeypatch.setenv("FL_METAX_TORCH_ACCEL_PATCH", "0")
        assert accel_shim.module.install() is False
        assert accel_shim.module._STATE["detail"] == "skipped"

    def test_gate_off_skips(self, accel_shim):
        accel_shim.gate_on[0] = False
        assert accel_shim.module.install() is False
        assert accel_shim.module._STATE["detail"] == "skipped"

    def test_direct_patch_of_imported_module(self, accel_shim, monkeypatch):
        import torch

        accel = accel_shim.fresh_accel()
        # Point the real torch's accelerator attribute at the fresh stub
        # (no sys.modules['torch'] swap).
        monkeypatch.setattr(torch, "accelerator", accel, raising=False)
        monkeypatch.setitem(sys.modules, "torch.accelerator", accel)
        before = set(dir(accel))
        assert accel_shim.module.install() is True
        assert "memory_stats" in set(dir(accel)) - before

    def test_finder_armed_when_not_imported(self, accel_shim, monkeypatch):
        import torch

        # Hide torch.accelerator without replacing the sys.modules['torch']
        # entry: swapping that entry would poison any lazy `import torch`
        # inside vllm modules re-imported during the test (half-imported
        # submodules later evicted and re-imported → CustomOp duplicate
        # registration on the CI workers).
        monkeypatch.delattr(torch, "accelerator", raising=False)
        monkeypatch.setitem(sys.modules, "torch.accelerator", None)
        accel_shim.module._HOOK = None
        before = list(sys.meta_path)
        assert accel_shim.module.install() is True
        try:
            assert accel_shim.module._STATE["armed"] is True
            assert accel_shim.module._STATE["detail"] == "finder armed"
            assert sys.meta_path[0] is accel_shim.module._HOOK
        finally:
            accel_shim.module._detach()
            assert sys.meta_path == before

    def test_double_arm_guard(self, accel_shim, monkeypatch):
        import torch

        monkeypatch.delattr(torch, "accelerator", raising=False)
        monkeypatch.setitem(sys.modules, "torch.accelerator", None)
        accel_shim.module._HOOK = None
        assert accel_shim.module.install() is True
        try:
            # A second install with the hook live returns False (no dupes).
            assert accel_shim.module.install() is False
        finally:
            accel_shim.module._detach()


class TestFinderAndLoader:
    """The meta-path finder and its wrapping loader."""

    def test_finder_ignores_other_names(self, accel_shim):
        finder = accel_shim.module._Finder()
        assert finder.find_spec("some.other.module") is None

    def test_finder_refuses_when_disabled(self, accel_shim, monkeypatch):
        monkeypatch.setenv("FL_METAX_TORCH_ACCEL_PATCH", "0")
        finder = accel_shim.module._Finder()
        assert finder.find_spec("torch.accelerator") is None

    def test_finder_wraps_real_spec(self, accel_shim, tmp_path, monkeypatch):
        # A real module on disk to be found by PathFinder.
        target = tmp_path / "torch" / "accelerator.py"
        target.parent.mkdir()
        target.write_text("value = 42\n", encoding="utf-8")

        # Make the gate pass and ensure no imported target exists.
        accel_shim.gate_on[0] = True
        monkeypatch.setitem(sys.modules, "torch.accelerator", None)

        finder = accel_shim.module._Finder()
        spec = finder.find_spec("torch.accelerator", [str(tmp_path / "torch")])
        assert spec is not None
        assert isinstance(spec.loader, accel_shim.module._Loader)

    def test_loader_exec_patches_and_detaches(self, accel_shim, monkeypatch):
        """exec_module runs the inner loader then patches and detaches."""
        accel_shim.module._HOOK = None

        recorded = []

        class _InnerLoader:
            def create_module(self, spec):
                return ModuleType(spec.name)

            def exec_module(self, module):
                recorded.append(module)

        hook = mock.Mock()
        accel_shim.module._HOOK = hook
        monkeypatch.setitem(sys.modules, "accel_probe_mod", None)

        spec = SimpleNamespace(name="accel_probe_mod", loader=_InnerLoader())
        loader = accel_shim.module._Loader(_InnerLoader())
        module = loader.create_module(spec)
        loader.exec_module(module)
        # The inner loader ran.
        assert recorded == [module]
        # The patch ran: memory_stats exists as a proxy.
        assert hasattr(module, "memory_stats")
        # The finder was detached.
        assert accel_shim.module._HOOK is None
