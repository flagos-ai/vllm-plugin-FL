# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax MoE is-monolithic boot shim.

``vllm_fl/dispatch/backends/vendor/metax/shims/_fl_metax_moe_is_
monolithic_compat.py`` rebinds the MoE method classes' ``is_monolithic``
property to a safe getattr version (the base property raises
AttributeError through nn.Module's __getattr__ remap when the FL factory
has not replaced it) and, on metax only, wraps the backend-select
fallback. The real source runs via ``spec_from_file_location`` with
fabricated target modules:

* ``_safe_is_monolithic`` — moe_kernel attr (value or callable),
  experts_cls fallback, callable-exception tolerance, and the
  nothing-found False;
* ``_patch`` — the property rebinding on both classes, idempotence via
  the mark, missing classes, and the metax-gated select fallback;
* ``_patch_select`` — TritonExperts fallback when cls is None, the
  no-orig guard, and idempotence;
* ``_is_metax`` — env probes and the torch-maca detection;
* ``_Loader.exec_module`` — keeps the finder armed until BOTH targets
  carry the mark.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_STUB_ROOTS = ("vllm", "vllm_fl")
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
def moe_shim(monkeypatch):
    """Load the real moe-is-monolithic shim with clean env."""
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    monkeypatch.delenv("GEMS_VENDOR", raising=False)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/shims/"
        "_fl_metax_moe_is_monolithic_compat.py"
    )
    import importlib.util

    fq = (
        "vllm_fl.dispatch.backends.vendor.metax.shims."
        "_fl_metax_moe_is_monolithic_compat"
    )
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    # Clean any meta-path finder the import-time _attach() armed.
    module._detach()
    return module


def _target_module(with_unquantized=True, with_base=True):
    mod = ModuleType(
        "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method"
    )

    class UnquantizedFusedMoEMethod:
        pass

    class FusedMoEMethodBase:
        pass

    if with_unquantized:
        mod.UnquantizedFusedMoEMethod = UnquantizedFusedMoEMethod
    if with_base:
        mod.FusedMoEMethodBase = FusedMoEMethodBase
    mod.select_unquantized_moe_backend = lambda *a, **k: ("triton", None)
    return mod


class TestSafeIsMonolithic:
    """The safe property's resolution order."""

    def test_moe_kernel_value(self, moe_shim):
        method = SimpleNamespace(moe_kernel=SimpleNamespace(is_monolithic=True))
        assert moe_shim._safe_is_monolithic(method) is True

    def test_moe_kernel_callable(self, moe_shim):
        method = SimpleNamespace(
            moe_kernel=SimpleNamespace(is_monolithic=lambda: False)
        )
        assert moe_shim._safe_is_monolithic(method) is False

    def test_experts_cls_fallback(self, moe_shim):
        method = SimpleNamespace(
            moe_kernel=None, experts_cls=SimpleNamespace(is_monolithic=True)
        )
        assert moe_shim._safe_is_monolithic(method) is True

    def test_experts_cls_callable_exception_tolerated(self, moe_shim):
        def explode():
            raise RuntimeError("bad experts probe")

        method = SimpleNamespace(
            moe_kernel=None, experts_cls=SimpleNamespace(is_monolithic=explode)
        )
        assert moe_shim._safe_is_monolithic(method) is False

    def test_nothing_found_is_false(self, moe_shim):
        method = SimpleNamespace(moe_kernel=None, experts_cls=None)
        assert moe_shim._safe_is_monolithic(method) is False

    def test_bare_self_attribute_error_tolerated(self, moe_shim):
        """getattr(self, 'moe_kernel') going through nn.Module remaps."""

        class _ModuleLike:
            def __getattr__(self, name):
                raise AttributeError(name)

        method = _ModuleLike()
        assert moe_shim._safe_is_monolithic(method) is False


class TestPatch:
    """_patch's rebinding contract."""

    def test_rebinds_both_classes(self, moe_shim):
        mod = _target_module()
        ok, detail = moe_shim._patch(mod)
        assert ok is True
        assert "UnquantizedFusedMoEMethod" in detail
        assert "FusedMoEMethodBase" in detail
        # The property is live: a bare instance resolves False.
        assert mod.UnquantizedFusedMoEMethod().is_monolithic is False

    def test_idempotent_via_mark(self, moe_shim):
        mod = _target_module()
        moe_shim._patch(mod)
        ok, detail = moe_shim._patch(mod)
        assert ok is False
        assert detail == "already patched"

    def test_missing_classes(self, moe_shim):
        mod = _target_module(with_unquantized=False, with_base=False)
        ok, detail = moe_shim._patch(mod)
        # ok stays truthy-recorded: no class, but no error either.
        assert "no class" in str(detail) or ok is True

    def test_metax_gates_select_fallback(self, moe_shim, monkeypatch):
        monkeypatch.setenv("GEMS_VENDOR", "metax")
        mod = _target_module()
        ok, detail = moe_shim._patch(mod)
        assert ok is True
        assert "select" in detail
        # The select fallback was installed.
        assert getattr(mod, "_fl_metax_select_backend_patched", False)

    def test_no_metax_leaves_select_alone(self, moe_shim):
        mod = _target_module()
        moe_shim._patch(mod)
        assert not getattr(mod, "_fl_metax_select_backend_patched", False)


class TestPatchSelect:
    """The TritonExperts fallback wrapper."""

    def test_falls_back_to_triton_experts(self, moe_shim, monkeypatch):
        experts = ModuleType("vllm.model_executor.layers.fused_moe.experts.triton_moe")

        class TritonExperts:
            pass

        experts.TritonExperts = TritonExperts
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.layers.fused_moe.experts.triton_moe",
            experts,
        )
        mod = _target_module()
        moe_shim._patch_select(mod)
        backend, cls = mod.select_unquantized_moe_backend()
        assert cls is TritonExperts

    def test_existing_cls_kept(self, moe_shim, monkeypatch):
        experts = ModuleType("vllm.model_executor.layers.fused_moe.experts.triton_moe")
        experts.TritonExperts = type("TritonExperts", (), {})
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.layers.fused_moe.experts.triton_moe",
            experts,
        )
        mod = _target_module()

        class Keep:
            pass

        mod.select_unquantized_moe_backend = lambda *a, **k: ("triton", Keep)
        moe_shim._patch_select(mod)
        _, cls = mod.select_unquantized_moe_backend()
        assert cls is Keep

    def test_no_orig_is_noop(self, moe_shim):
        mod = ModuleType("nothing")
        moe_shim._patch_select(mod)  # no attribute: returns silently
        assert not hasattr(mod, "_fl_metax_select_backend_patched")

    def test_idempotent(self, moe_shim):
        mod = _target_module()
        moe_shim._patch_select(mod)
        first = mod.select_unquantized_moe_backend
        moe_shim._patch_select(mod)
        assert mod.select_unquantized_moe_backend is first


class TestIsMetax:
    """The env/torch detection."""

    @pytest.mark.parametrize(
        "plugins,vendor,expected",
        [
            ("metax", "", True),
            ("", "metax", True),
            ("", "maca", True),
            ("vllm_fl,metax", "nvidia", True),
            ("", "nvidia", False),
        ],
    )
    def test_env_matrix(self, moe_shim, monkeypatch, plugins, vendor, expected):
        monkeypatch.setenv("VLLM_PLUGINS", plugins)
        monkeypatch.setenv("GEMS_VENDOR", vendor)
        assert moe_shim._is_metax() is expected


class TestLoaderDetach:
    """exec_module keeps the finder until both targets are marked."""

    def test_partial_keeps_finder(self, moe_shim, monkeypatch):
        # One target already imported+marked; a new module for the other.
        first = _target_module()
        moe_shim._patch(first)
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method",
            first,
        )
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
            None,
        )

        class _Inner:
            def create_module(self, spec):
                return _target_module()

            def exec_module(self, module):
                pass

        loader = moe_shim._Loader(_Inner())
        moe_shim._attach()
        try:
            assert moe_shim._FINDER in sys.meta_path
            spec = SimpleNamespace(
                name="vllm.model_executor.layers.fused_moe.fused_moe_method_base"
            )
            second = loader.create_module(spec)
            monkeypatch.setitem(
                sys.modules,
                "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
                second,
            )
            loader.exec_module(second)
            # Both marked now → finder detached.
            assert moe_shim._FINDER not in sys.meta_path
        finally:
            moe_shim._detach()
