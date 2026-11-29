# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax sampler boot shim.

``vllm_fl/dispatch/backends/vendor/metax/shims/_fl_metax_sampler_
compat.py`` routes ``apply_top_k_top_p`` to the PyTorch impl on MetaX
(the triton topk/topp kernel hits SSA-dominance failures in the MetaX
TTGIR). The real source runs via ``spec_from_file_location`` with a
controllable platform and fabricated sampler module:

* the kill switch (FL_METAX_SAMPLER_PATCH);
* ``_is_metax`` — the platform's is_metax callable (incl. exception
  tolerance) and the string-probe fallbacks over module/class/device
  name, GEMS_VENDOR and VLLM_PLUGINS;
* ``_patch`` — idempotence via the mark, the missing-name guard, the
  missing-platform guard, the routed function dispatching to the
  PyTorch path only on MetaX, and the triton-path replacement;
* ``install`` — direct patch of an imported target, arming the finder
  otherwise, the already-armed result, and the disabled result;
* ``_Finder`` — non-target names and disabled state pass through;
* ``status`` — the enabled/armed/patched snapshot.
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


def _sampler_module():
    mod = ModuleType("vllm.v1.sample.ops.topk_topp_sampler")

    def apply_top_k_top_p(logits, k, p):
        return ("cuda", logits, k, p)

    def apply_top_k_top_p_pytorch(logits, k, p):
        return ("pytorch", logits, k, p)

    mod.apply_top_k_top_p = apply_top_k_top_p
    mod.apply_top_k_top_p_pytorch = apply_top_k_top_p_pytorch
    mod.apply_top_k_top_p_triton = apply_top_k_top_p
    return mod


@pytest.fixture
def sampler_shim(monkeypatch):
    """Load the real sampler shim with a controllable platform."""
    is_metax = [False]
    raise_on_call = [False]

    class _Platform:
        # __module__/__name__ feed _is_metax's string probes: keep them
        # neutral so only the controlled probes decide the result.
        device_name = "some-device"

        def is_metax(self):
            if raise_on_call[0]:
                raise RuntimeError("platform probe exploded")
            return is_metax[0]

    _Platform.__module__ = "neutral_platform_module"

    vllm_parent = ModuleType("vllm")
    vllm_parent.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", vllm_parent)
    platforms = ModuleType("vllm.platforms")
    platforms.current_platform = _Platform()
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.delenv("GEMS_VENDOR", raising=False)
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/shims/"
        "_fl_metax_sampler_compat.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.metax.shims._fl_metax_sampler_compat"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    # Clean any meta-path finder the import-time install may have armed.
    module._detach()
    return SimpleNamespace(
        module=module, is_metax=is_metax, raise_on_call=raise_on_call
    )


class TestIsMetax:
    """The platform probe and its string fallbacks."""

    def test_platform_callable_true(self, sampler_shim):
        sampler_shim.is_metax[0] = True
        plat_mod = sys.modules["vllm.platforms"]
        plat = plat_mod

        assert sampler_shim.module._is_metax(plat.current_platform) is True

    def test_platform_callable_false(self, sampler_shim):
        plat_mod = sys.modules["vllm.platforms"]
        plat = plat_mod

        assert sampler_shim.module._is_metax(plat.current_platform) is False

    def test_platform_exception_falls_through(self, sampler_shim, monkeypatch):
        sampler_shim.raise_on_call[0] = True
        # The callable raised; the string probes then find metax via env.
        monkeypatch.setenv("GEMS_VENDOR", "metax")
        plat_mod = sys.modules["vllm.platforms"]
        plat = plat_mod

        assert sampler_shim.module._is_metax(plat.current_platform) is True

    @pytest.mark.parametrize(
        "vendor,plugins,expected",
        [
            ("metax", "", True),
            ("", "vllm_fl,metax", True),
            ("MACA", "", True),
            ("nvidia", "", False),
        ],
    )
    def test_env_probes(self, sampler_shim, monkeypatch, vendor, plugins, expected):
        sampler_shim.raise_on_call[0] = True
        monkeypatch.setenv("GEMS_VENDOR", vendor)
        monkeypatch.setenv("VLLM_PLUGINS", plugins)
        plat_mod = sys.modules["vllm.platforms"]
        plat = plat_mod

        assert sampler_shim.module._is_metax(plat.current_platform) is expected


class TestPatch:
    """_patch's routing installation."""

    def test_routes_to_pytorch_on_metax(self, sampler_shim):
        sampler_shim.is_metax[0] = True
        mod = _sampler_module()
        ok, detail = sampler_shim.module._patch(mod)
        assert ok is True
        assert detail == "metax -> apply_top_k_top_p_pytorch"
        # Routing picks the pytorch impl.
        assert mod.apply_top_k_top_p("L", 5, 0.9)[0] == "pytorch"
        # The triton path was replaced too.
        assert mod.apply_top_k_top_p_triton("L", 5, 0.9)[0] == "pytorch"

    def test_keeps_cuda_off_metax(self, sampler_shim):
        sampler_shim.is_metax[0] = False
        mod = _sampler_module()
        ok, _ = sampler_shim.module._patch(mod)
        assert ok is True
        assert mod.apply_top_k_top_p("L", 5, 0.9)[0] == "cuda"
        # The triton path was NOT replaced.
        assert mod.apply_top_k_top_p_triton("L", 5, 0.9)[0] == "cuda"

    def test_idempotent_via_mark(self, sampler_shim):
        mod = _sampler_module()
        sampler_shim.module._patch(mod)
        ok, detail = sampler_shim.module._patch(mod)
        assert ok is False
        assert detail == "already patched"

    def test_missing_names_guard(self, sampler_shim):
        mod = _sampler_module()
        del mod.apply_top_k_top_p_pytorch
        ok, detail = sampler_shim.module._patch(mod)
        assert ok is False
        assert detail == "missing apply_top_k_top_p"


class TestInstall:
    """install()'s three results."""

    def test_disabled(self, sampler_shim, monkeypatch):
        monkeypatch.setenv("FL_METAX_SAMPLER_PATCH", "0")
        assert sampler_shim.module.install() == "disabled"

    def test_direct_patch_of_imported(self, sampler_shim, monkeypatch):
        mod = _sampler_module()
        monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops.topk_topp_sampler", mod)
        assert (
            sampler_shim.module.install() == "metax -> apply_top_k_top_p_pytorch"
            if sampler_shim.is_metax[0]
            else "metax -> apply_top_k_top_p_pytorch"
        )

    def test_arms_finder_when_not_imported(self, sampler_shim, monkeypatch):
        monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops.topk_topp_sampler", None)
        before = list(sys.meta_path)
        assert sampler_shim.module.install() == "armed"
        try:
            assert any(
                isinstance(f, sampler_shim.module._Finder) for f in sys.meta_path
            )
            # Second install reports already armed.
            assert sampler_shim.module.install() == "armed (already)"
        finally:
            sampler_shim.module._detach()
            assert sys.meta_path == before


class TestFinder:
    """The meta-path finder's gating."""

    def test_ignores_other_names(self, sampler_shim):
        finder = sampler_shim.module._Finder()
        assert finder.find_spec("some.other.name") is None

    def test_disabled_refuses_target(self, sampler_shim, monkeypatch):
        monkeypatch.setenv("FL_METAX_SAMPLER_PATCH", "0")
        finder = sampler_shim.module._Finder()
        assert finder.find_spec("vllm.v1.sample.ops.topk_topp_sampler") is None


class TestStatus:
    """status()'s snapshot."""

    def test_status_reports_state(self, sampler_shim, monkeypatch):
        monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops.topk_topp_sampler", None)
        status = sampler_shim.module.status()
        assert status == {"enabled": True, "armed": False, "patched": False}

    def test_status_with_patched_module(self, sampler_shim, monkeypatch):
        mod = _sampler_module()
        sampler_shim.module._patch(mod)
        monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops.topk_topp_sampler", mod)
        status = sampler_shim.module.status()
        assert status["patched"] is True
