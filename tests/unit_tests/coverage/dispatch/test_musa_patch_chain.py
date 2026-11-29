# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the MUSA patch chain's composable apply protocol.

``vllm_fl/dispatch/backends/vendor/musa/patch.py`` adapts vLLM to the
MUSA torch build. Every patch function is guarded and idempotent, and
``apply_musa_patches`` composes them with a strict ordering contract:
the accelerator-attr patch must succeed (return True) before the later
patches install, and its failure leaves the applied flag False so a
retry can complete the chain. These tests drive the real patch source
(loaded via ``spec_from_file_location`` under a stubbed
vllm/torch_musa graph) through that protocol:

* ``apply_musa_patches`` — full chain installs when the accelerator
  patch succeeds; the topk-topp sampler swap fires first;
* failure of the accelerator patch short-circuits the chain (later
  patches never run) and clears the applied flag for a retry;
* a retry after a transient failure completes the remaining patches;
* double apply is a no-op once the flag is set;
* the capability patch pins (8, 0) and torch_musa device properties;
* the accelerator patch validates vendor API callability BEFORE
  installing any binding (a non-callable vendor API aborts with no
  partial state), preserves the device_index→device alias only when
  missing, and is idempotent via its own flag.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_STUB_ROOTS = ("vllm", "vllm_fl", "torch_musa")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the stub install and restore exactly."""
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


def _leaf(modules, name, **attrs):
    parts = name.split(".")
    for length in range(1, len(parts) + 1):
        partial = ".".join(parts[:length])
        if partial not in modules:
            module = ModuleType(partial)
            module.__path__ = []
            modules[partial] = module
    for length in range(1, len(parts)):
        setattr(
            modules[".".join(parts[:length])],
            parts[length],
            modules[".".join(parts[: length + 1])],
        )
    for key, value in attrs.items():
        setattr(modules[name], key, value)
    return modules[name]


class _TorchMusa(ModuleType):
    """Recording stand-in for the torch_musa vendor package."""

    def __init__(self):
        super().__init__("torch_musa")
        self.calls = []
        self.props = SimpleNamespace(name="MC5", total_memory=64 << 30)
        self.empty_cache = lambda *a: self.calls.append("empty_cache")
        self.max_memory_allocated = lambda *a: self.calls.append("max_mem")
        self.memory_stats = lambda *a: {}
        self.memory_reserved = lambda *a: 0
        self.reset_peak_memory_stats = lambda *a: None
        self.mem_get_info = lambda *a: (0, 0)
        self.synchronize = lambda *a: self.calls.append("synchronize")
        self.device = lambda idx: self.calls.append(("device", idx))
        self.get_device_properties = lambda d: self.props


class _Accelerator:
    """Stand-in for torch.accelerator with the production flag protocol."""

    def __init__(self):
        self._musa_attrs_patched = False
        self.device_index = lambda idx: idx  # present → no alias needed


@pytest.fixture
def musa_patch(monkeypatch):
    """Load the real musa patch module under a controlled torch/vllm graph."""
    import torch

    modules = {}
    musa = _TorchMusa()
    modules["torch_musa"] = musa
    sampler_mod = _leaf(modules, "vllm.v1.sample.ops.topk_topp_sampler")
    sampler_mod.apply_top_k_top_p_pytorch = lambda *a, **k: "pytorch-path"
    sampler_mod.apply_top_k_top_p = lambda *a, **k: "cuda-path"
    utils_mod = _leaf(modules, "vllm.utils")
    utils_mod.cuda_get_device_properties = lambda device, names, init_cuda=False: (
        "cuda-props"
    )
    torch_utils = _leaf(modules, "vllm.utils.torch_utils")
    torch_utils.is_tensor = lambda t: hasattr(t, "data")
    _leaf(
        modules,
        "vllm.model_executor.layers.rotary_embedding.common",
        ApplyRotaryEmb=type(
            "ApplyRotaryEmb",
            (),
            {
                "apply_rope_with_cos_sin_cache_inplace": staticmethod(
                    lambda *a, **k: None
                ),
                "forward_native": staticmethod(lambda *a, **k: None),
            },
        ),
    )
    _leaf(modules, "vllm.model_executor.layers.rotary_embedding")

    accelerator = _Accelerator()
    monkeypatch.setattr(torch, "accelerator", accelerator, raising=False)
    # apply_musa_patches rebinds REAL torch.cuda functions (stream,
    # set_stream, current_stream, capability, properties). The shim's
    # production code never restores them (it is a boot patch), so this
    # test must snapshot and restore every global it touches — later
    # tests on the same worker (thead's own attention tests) call
    # torch.cuda.stream and hit the musa isinstance against our stub.
    for fn_name in (
        "stream",
        "set_stream",
        "current_stream",
        "get_device_capability",
        "get_device_properties",
    ):
        if hasattr(torch.cuda, fn_name):
            monkeypatch.setattr(
                torch.cuda, fn_name, getattr(torch.cuda, fn_name), raising=False
            )
    real_get_capability = torch.cuda.get_device_capability
    real_get_props = torch.cuda.get_device_properties
    if hasattr(torch.cuda, "_musa_device_props_patched"):
        monkeypatch.delattr(torch.cuda, "_musa_device_props_patched")

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/musa/patch.py"
    )
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "vllm_fl.dispatch.backends.vendor.musa.patch", source
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(
        sys.modules, "vllm_fl.dispatch.backends.vendor.musa.patch", module
    )
    spec.loader.exec_module(module)
    module._patches_applied = False

    yield (
        module,
        SimpleNamespace(musa=musa, sampler=sampler_mod, accelerator=accelerator),
    )

    torch.cuda.get_device_capability = real_get_capability
    torch.cuda.get_device_properties = real_get_props
    if hasattr(torch.cuda, "_musa_device_props_patched"):
        del torch.cuda._musa_device_props_patched


class TestApplyMusaPatchesChain:
    """The composable apply protocol."""

    def test_full_chain_installs(self, musa_patch):
        module, ctx = musa_patch
        module.apply_musa_patches()
        assert module._patches_applied is True
        # The sampler swap fired.
        assert ctx.sampler.apply_top_k_top_p is ctx.sampler.apply_top_k_top_p_pytorch
        # The capability patch pinned (8, 0).
        import torch

        assert torch.cuda.get_device_capability() == (8, 0)
        assert torch.cuda._musa_device_props_patched is True
        # The accelerator attrs were installed from torch_musa.
        assert ctx.accelerator._musa_attrs_patched is True

    def test_accelerator_failure_short_circuits(self, musa_patch, monkeypatch):
        module, ctx = musa_patch
        # Make the accelerator validation fail: a non-callable vendor API.
        ctx.musa.memory_stats = "not-callable"
        monkeypatch.setattr(ctx.accelerator, "_musa_attrs_patched", False)
        module.apply_musa_patches()
        # The chain stopped: applied flag stays False for a retry.
        assert module._patches_applied is False
        # And no partial bindings were installed (validation is all-or-nothing).
        assert ctx.accelerator._musa_attrs_patched is False

    def test_retry_after_transient_failure(self, musa_patch, monkeypatch):
        module, ctx = musa_patch
        ctx.musa.memory_stats = "not-callable"
        module.apply_musa_patches()
        assert module._patches_applied is False
        # Repair the vendor API and retry: the chain completes.
        ctx.musa.memory_stats = lambda *a: {"allocated": 1}
        module.apply_musa_patches()
        assert module._patches_applied is True
        assert ctx.accelerator._musa_attrs_patched is True

    def test_double_apply_is_noop(self, musa_patch, monkeypatch):
        module, ctx = musa_patch
        module.apply_musa_patches()
        # Reset the sampler to detect a second run.
        ctx.sampler.apply_top_k_top_p = lambda *a, **k: "cuda-path"
        module.apply_musa_patches()
        # The early-return fired: the sampler was NOT swapped again.
        assert ctx.sampler.apply_top_k_top_p("x") == "cuda-path"


class TestAcceleratorAttrPatch:
    """patch_accelerator_missing_attrs' validation and aliasing."""

    def test_non_callable_vendor_api_aborts_cleanly(self, musa_patch, monkeypatch):
        module, ctx = musa_patch
        ctx.musa.empty_cache = 123
        monkeypatch.setattr(ctx.accelerator, "_musa_attrs_patched", False)
        assert module.patch_accelerator_missing_attrs() is False
        # Nothing was installed.
        assert ctx.accelerator._musa_attrs_patched is False

    def test_device_index_alias_only_when_missing(self, musa_patch, monkeypatch):
        module, ctx = musa_patch
        # torch.accelerator.device_index exists → no alias install attempted.
        monkeypatch.setattr(ctx.accelerator, "_musa_attrs_patched", False)
        assert module.patch_accelerator_missing_attrs() is True
        # device_index stays the original (not rebound to torch_musa.device).
        assert ctx.accelerator.device_index(3) == 3
        assert ("device", 3) not in ctx.musa.calls

        # With device_index absent, the alias binds the vendor device ctx.
        monkeypatch.delattr(ctx.accelerator, "device_index")
        monkeypatch.setattr(ctx.accelerator, "_musa_attrs_patched", False)
        assert module.patch_accelerator_missing_attrs() is True
        ctx.accelerator.device_index(5)
        assert ("device", 5) in ctx.musa.calls

    def test_idempotent_via_flag(self, musa_patch, monkeypatch):
        module, ctx = musa_patch
        monkeypatch.setattr(ctx.accelerator, "_musa_attrs_patched", False)
        assert module.patch_accelerator_missing_attrs() is True
        # Second call short-circuits on the flag without touching bindings.
        ctx.musa.empty_cache = "now-broken"
        assert module.patch_accelerator_missing_attrs() is True


class TestCapabilityPatch:
    """patch_cuda_get_device_properties' pins."""

    def test_capability_pinned_to_80(self, musa_patch):
        module, _ = musa_patch
        module.patch_cuda_get_device_properties()
        import torch

        assert torch.cuda.get_device_capability() == (8, 0)

    def test_vllm_utils_properties_delegated(self, musa_patch):
        module, ctx = musa_patch
        module.patch_cuda_get_device_properties()
        import sys as _sys

        utils = _sys.modules["vllm.utils"]
        props = utils.cuda_get_device_properties(0, ["name"])
        assert props.name == "MC5"

    def test_capability_patch_idempotent(self, musa_patch, monkeypatch):
        module, _ = musa_patch
        import torch

        module.patch_cuda_get_device_properties()
        sentinel = torch.cuda.get_device_capability
        module.patch_cuda_get_device_properties()
        assert torch.cuda.get_device_capability is sentinel


class TestTopkToppSamplerPatch:
    """The pure-PyTorch sampler swap."""

    def test_sampler_swapped_to_pytorch_path(self, musa_patch):
        module, ctx = musa_patch
        module.patch_topk_topp_sampler()
        assert ctx.sampler.apply_top_k_top_p is ctx.sampler.apply_top_k_top_p_pytorch

    def test_missing_pytorch_fallback_is_guarded(self, musa_patch, monkeypatch):
        module, ctx = musa_patch
        del ctx.sampler.apply_top_k_top_p_pytorch
        # A missing name must not raise (guarded patch).
        module.patch_topk_topp_sampler()
