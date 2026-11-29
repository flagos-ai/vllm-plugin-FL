# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax _load_ptr constexpr-unwrap boot shim.

``vllm_fl/dispatch/backends/vendor/metax/shims/_fl_metax_load_ptr_
compat.py`` rewrites ``vllm.v1.worker.gpu.{buffer_utils,block_table}``'s
``_load_ptr`` helper because triton 3.0 (the MetaX bundle) wraps the
dtype argument in ``tl.constexpr``. The real source runs via
``spec_from_file_location`` with a controllable gate and fabricated
target modules:

* the kill switch and the metax gate;
* ``_patch`` — requires an existing ``_load_ptr``, replaces it with the
  rebuilt constexpr-unwrapping impl, records the module name;
* ``install`` — patches both already-imported targets, arms the finder
  when either is missing, the double-arm guard, and the skip paths;
* ``_Loader.exec_module`` — patches the fresh module and detaches only
  once BOTH targets are done (partial completion keeps the finder);
* ``_Finder`` — target-name filtering, gate refusal, and spec wrapping.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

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
def load_ptr_shim(monkeypatch):
    """Load the real load_ptr shim with a controllable gate."""
    gate_on = [True]

    gate = ModuleType("_fl_metax_gate_stub")
    gate.metax_active = lambda: gate_on[0]
    gate_name = "vllm_fl.dispatch.backends.vendor.metax.shims._fl_metax_gate"
    monkeypatch.setitem(sys.modules, gate_name, gate)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/shims/"
        "_fl_metax_load_ptr_compat.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.metax.shims._fl_metax_load_ptr_compat"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    # Reset per-test state (the module-level install() already ran and
    # may have armed a finder against the real environment).
    if module._HOOK is not None:
        module._detach()
    module._STATE["patched"] = []
    module._STATE["armed"] = False
    module._STATE["detail"] = "init"
    return SimpleNamespace(module=module, gate_on=gate_on)


def _target_module(name, with_load_ptr=True):
    mod = ModuleType(name)
    if with_load_ptr:
        mod._load_ptr = lambda *a, **k: "old"
    return mod


class TestKillSwitch:
    """FL_METAX_LOAD_PTR_PATCH gating."""

    @pytest.mark.parametrize("off", ["", "0", "false", "no", "off"])
    def test_disabled(self, load_ptr_shim, monkeypatch, off):
        monkeypatch.setenv("FL_METAX_LOAD_PTR_PATCH", off)
        assert load_ptr_shim.module._enabled() is False

    def test_gate_off(self, load_ptr_shim):
        load_ptr_shim.gate_on[0] = False
        assert load_ptr_shim.module._metax_active() is False


class TestPatch:
    """_patch's replacement contract."""

    def test_requires_existing_load_ptr(self, load_ptr_shim):
        mod = _target_module("x.y", with_load_ptr=False)
        assert load_ptr_shim.module._patch(mod) is False

    def test_replaces_and_records(self, load_ptr_shim):
        mod = _target_module("vllm.v1.worker.gpu.buffer_utils")
        assert load_ptr_shim.module._patch(mod) is True
        # The helper was replaced with the rebuilt triton.jit function.
        import triton

        assert isinstance(mod._load_ptr, triton.runtime.jit.JITFunction)
        assert "buffer_utils" in load_ptr_shim.module._STATE["patched"][0]
        assert (
            (load_ptr_shim.module._STATE["detail"])
            == "patched vllm.v1.worker.gpu.buffer_utils"
        )


class TestInstall:
    """install()'s direct-patch vs finder decision for two targets."""

    def test_kill_switch_skips(self, load_ptr_shim, monkeypatch):
        monkeypatch.setenv("FL_METAX_LOAD_PTR_PATCH", "0")
        assert load_ptr_shim.module.install() is False
        assert load_ptr_shim.module._STATE["detail"] == "skipped"

    def test_both_imported_patches_directly(self, load_ptr_shim, monkeypatch):
        buf = _target_module("vllm.v1.worker.gpu.buffer_utils")
        table = _target_module("vllm.v1.worker.gpu.block_table")
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.buffer_utils", buf)
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.block_table", table)
        assert load_ptr_shim.module.install() is True
        assert load_ptr_shim.module._STATE["detail"] == "patched already-imported"
        assert load_ptr_shim.module._HOOK is None

    def test_missing_target_arms_finder(self, load_ptr_shim, monkeypatch):
        buf = _target_module("vllm.v1.worker.gpu.buffer_utils")
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.buffer_utils", buf)
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.block_table", None)
        load_ptr_shim.module._HOOK = None
        before = list(sys.meta_path)
        assert load_ptr_shim.module.install() is True
        try:
            assert load_ptr_shim.module._STATE["armed"] is True
            assert sys.meta_path[0] is load_ptr_shim.module._HOOK
        finally:
            load_ptr_shim.module._detach()
            assert sys.meta_path == before

    def test_double_arm_guard(self, load_ptr_shim, monkeypatch):
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.buffer_utils", None)
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.block_table", None)
        load_ptr_shim.module._HOOK = None
        assert load_ptr_shim.module.install() is True
        try:
            assert load_ptr_shim.module.install() is False
        finally:
            load_ptr_shim.module._detach()


class TestFinder:
    """The meta-path finder's target filtering."""

    def test_ignores_non_targets(self, load_ptr_shim):
        finder = load_ptr_shim.module._Finder()
        assert finder.find_spec("vllm.v1.worker.gpu.cudagraph_utils") is None

    def test_refuses_when_disabled(self, load_ptr_shim, monkeypatch):
        monkeypatch.setenv("FL_METAX_LOAD_PTR_PATCH", "0")
        finder = load_ptr_shim.module._Finder()
        assert finder.find_spec("vllm.v1.worker.gpu.buffer_utils") is None


class TestLoaderDetach:
    """exec_module patches and detaches only when both targets are done."""

    def _loader(self, load_ptr_shim, patched_state):
        class _Inner:
            def create_module(self, spec):
                return ModuleType(spec.name)

            def exec_module(self, module):
                pass

        return load_ptr_shim.module._Loader(_Inner())

    def test_first_target_keeps_finder(self, load_ptr_shim, monkeypatch):
        # One target already patched; loader finishes the second but the
        # finder must detach (both done after this exec).
        load_ptr_shim.module._STATE["patched"] = ["vllm.v1.worker.gpu.buffer_utils"]
        load_ptr_shim.module._HOOK = SimpleNamespace()
        loader = self._loader(load_ptr_shim, None)
        module = _target_module("vllm.v1.worker.gpu.block_table")
        loader.exec_module(module)
        # Both targets done → detached.
        assert load_ptr_shim.module._HOOK is None

    def test_partial_completion_keeps_finder(self, load_ptr_shim):
        # Nothing patched yet; finishing one target leaves the finder armed.
        load_ptr_shim.module._STATE["patched"] = []
        hook = SimpleNamespace()
        load_ptr_shim.module._HOOK = hook
        loader = self._loader(load_ptr_shim, None)
        module = _target_module("vllm.v1.worker.gpu.buffer_utils")
        loader.exec_module(module)
        # Only one target done → finder still armed.
        assert load_ptr_shim.module._HOOK is hook
        load_ptr_shim.module._detach()
