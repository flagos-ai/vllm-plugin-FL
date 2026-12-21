# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU probes for the all-or-nothing LPU patch group installer.

A missing entry point aborts before any consumer is rebound, and a failure
inside the group restores the bindings installed so far while leaving
``_applied`` unset.
"""

import sys
import types

import pytest

from vllm_fl.dispatch.backends.vendor.evas import patches
from vllm_fl.dispatch.backends.vendor.evas.patches import _patch_utils, platform_compat


@pytest.fixture
def lpu_platform(monkeypatch):
    import vllm.platforms as vllm_platforms

    monkeypatch.setattr(
        vllm_platforms,
        "current_platform",
        types.SimpleNamespace(device_type="lpu"),
    )


@pytest.fixture
def reset_group(monkeypatch):
    monkeypatch.setattr(patches, "_applied", False)
    monkeypatch.setattr(patches, "PATCH_ERRORS", {})
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])
    from vllm_fl.dispatch.backends.vendor.evas.patches import uva_compat

    monkeypatch.setattr(uva_compat, "apply_uva_compat", lambda: None)


@pytest.fixture
def skip_platform_compat(monkeypatch):
    monkeypatch.setattr(platform_compat, "patch_platform_compat", lambda: None)


def _install_fake_patch_modules(monkeypatch):
    consumer = types.ModuleType("vllm._probe_consumer")
    old = lambda: "old"  # noqa: E731 - probe identity only
    new = lambda: "new"  # noqa: E731 - probe identity only
    consumer.probe_fn = old
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)

    ok = types.ModuleType(patches.__name__ + ".fakepatch_ok")

    def patch_ok():
        _patch_utils.rebind({"probe_fn": (old, new)})

    ok.patch_ok = patch_ok
    monkeypatch.setitem(sys.modules, ok.__name__, ok)

    fail = types.ModuleType(patches.__name__ + ".fakepatch_fail")

    def patch_fail():
        raise RuntimeError("boom")

    fail.patch_fail = patch_fail
    monkeypatch.setitem(sys.modules, fail.__name__, fail)
    return consumer, old, new


@pytest.mark.usefixtures("skip_platform_compat")
def test_group_rolls_back_when_a_patch_fails(monkeypatch, lpu_platform, reset_group):
    consumer, old, new = _install_fake_patch_modules(monkeypatch)
    monkeypatch.setattr(
        patches,
        "_PATCH_MODULES",
        (("fakepatch_ok", "patch_ok"), ("fakepatch_fail", "patch_fail")),
    )
    with pytest.raises(RuntimeError, match="aborted at fakepatch_fail"):
        patches.apply_evas_patches()
    # The binding installed by the first patch is restored and the group is
    # not marked applied, so a retry after the cause is fixed starts clean.
    assert consumer.probe_fn is old
    assert patches._applied is False
    assert "fakepatch_fail" in patches.PATCH_ERRORS


@pytest.mark.usefixtures("skip_platform_compat")
def test_preflight_aborts_before_any_binding(monkeypatch, lpu_platform, reset_group):
    consumer, old, _ = _install_fake_patch_modules(monkeypatch)
    monkeypatch.setattr(
        patches,
        "_PATCH_MODULES",
        (("fakepatch_ok", "patch_ok"), ("no_such_patch_module", "patch_x")),
    )
    with pytest.raises(RuntimeError, match="preflight failed"):
        patches.apply_evas_patches()
    assert consumer.probe_fn is old
    assert patches._applied is False
    assert "no_such_patch_module" in patches.PATCH_ERRORS


@pytest.mark.usefixtures("skip_platform_compat")
def test_retry_after_rollback_reapplies_latch_guarded_patches(
    monkeypatch, lpu_platform, reset_group
):
    # A patch module's entry latch (`_PATCHED`) must be rolled back with the
    # bindings; otherwise the retry the "starts clean" contract promises would
    # hit `if _PATCHED: return` and silently leave the patch unapplied.
    consumer = types.ModuleType("vllm._probe_guarded_consumer")
    old = lambda: "old"  # noqa: E731 - probe identity only
    new = lambda: "new"  # noqa: E731 - probe identity only
    consumer.probe_fn = old
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)

    ok = types.ModuleType(patches.__name__ + ".fakepatch_guarded")
    ok._PATCHED = False

    def patch_guarded():
        if ok._PATCHED:
            return
        _patch_utils.rebind({"probe_fn": (old, new)})
        ok._PATCHED = True

    ok.patch_guarded = patch_guarded
    monkeypatch.setitem(sys.modules, ok.__name__, ok)

    fail = types.ModuleType(patches.__name__ + ".fakepatch_boom")

    def patch_boom():
        raise RuntimeError("boom")

    fail.patch_boom = patch_boom
    monkeypatch.setitem(sys.modules, fail.__name__, fail)

    monkeypatch.setattr(
        patches,
        "_PATCH_MODULES",
        (("fakepatch_guarded", "patch_guarded"), ("fakepatch_boom", "patch_boom")),
    )
    with pytest.raises(RuntimeError, match="aborted at fakepatch_boom"):
        patches.apply_evas_patches()
    assert consumer.probe_fn is old
    assert ok._PATCHED is False

    monkeypatch.setattr(
        patches, "_PATCH_MODULES", (("fakepatch_guarded", "patch_guarded"),)
    )
    patches.apply_evas_patches()
    assert consumer.probe_fn is new
    assert ok._PATCHED is True
    assert patches._applied is True


def test_undo_removes_marker_attributes_that_did_not_exist():
    # Patch-installed markers on a source module must disappear on rollback;
    # restoring them to None would leave a stale attribute behind.
    module = types.SimpleNamespace()
    mark = _patch_utils.undo_mark()
    _patch_utils.record_binding(module, "_lpu_probe_patched")
    module._lpu_probe_patched = True
    _patch_utils.undo_to(mark)
    assert not hasattr(module, "_lpu_probe_patched")
    assert len(_patch_utils._UNDO_LOG) == mark


@pytest.mark.usefixtures("skip_platform_compat")
@pytest.mark.parametrize("has_oot", [False, True], ids=["missing", "existing"])
def test_group_restores_actual_fp8_oot_entry_and_retries(
    monkeypatch, reset_group, has_oot
):
    from vllm.model_executor.kernels import linear
    from vllm.platforms import PlatformEnum, current_platform

    monkeypatch.setattr(current_platform, "device_type", "lpu")

    from vllm_fl.dispatch.backends.vendor.evas.impl.fp8_block_linear import (
        EvasFp8BlockScaledMMLinearKernel,
    )
    from vllm_fl.dispatch.backends.vendor.evas.patches import fp8_block_kernel

    table = linear._POSSIBLE_FP8_BLOCK_KERNELS
    oot = PlatformEnum.OOT
    previous = list(table[PlatformEnum.CUDA])
    monkeypatch.setitem(table, oot, previous)
    if not has_oot:
        del table[oot]
    monkeypatch.setattr(fp8_block_kernel, "_PATCHED", False)

    fail = types.ModuleType(patches.__name__ + ".fakepatch_fail")

    def patch_fail():
        assert table[oot] == [EvasFp8BlockScaledMMLinearKernel]
        raise ValueError("injected late failure")

    fail.patch_fail = patch_fail
    monkeypatch.setitem(sys.modules, fail.__name__, fail)
    fp8_entry = ("fp8_block_kernel", "patch_fp8_block_kernel")
    monkeypatch.setattr(
        patches, "_PATCH_MODULES", (fp8_entry, ("fakepatch_fail", "patch_fail"))
    )
    with pytest.raises(RuntimeError, match="aborted at fakepatch_fail") as error:
        patches.apply_evas_patches()
    assert isinstance(error.value.__cause__, ValueError)
    if has_oot:
        assert table[oot] is previous
    else:
        assert oot not in table
    assert not fp8_block_kernel._PATCHED
    assert not patches._applied

    monkeypatch.setattr(patches, "_PATCH_MODULES", (fp8_entry,))
    patches.apply_evas_patches()
    assert table[oot] == [EvasFp8BlockScaledMMLinearKernel]
    assert fp8_block_kernel._PATCHED
    assert patches._applied


@pytest.mark.usefixtures("skip_platform_compat")
def test_group_restores_fp8_moe_bindings_and_retries(monkeypatch, reset_group):
    from vllm.platforms import current_platform

    from vllm_fl.dispatch.backends.vendor.evas.impl.moe import moe

    oracle = moe.import_module(moe._ORACLE_MODULE)
    scheme = moe.import_module(moe._SCHEME_MODULE)

    def _unpatched_selector(*args, **kwargs):
        raise AssertionError("upstream selector should not be called")

    def _unpatched_init(self, layer):
        raise AssertionError("upstream init should not be called")

    # Isolate from other modules that may have installed the selector already.
    original_oracle = _unpatched_selector
    original_scheme = _unpatched_selector
    original_init = _unpatched_init
    monkeypatch.setattr(oracle, "select_fp8_moe_backend", original_oracle)
    monkeypatch.setattr(scheme, "select_fp8_moe_backend", original_scheme)
    monkeypatch.setattr(scheme.Fp8MoEMethod, "_init_moe_kernel", original_init)
    monkeypatch.setattr(current_platform, "device_type", "lpu")

    fail = types.ModuleType(patches.__name__ + ".fakepatch_fail")
    injected = ValueError("injected late failure")

    def assert_installed():
        selector = oracle.select_fp8_moe_backend
        assert selector is not original_oracle
        assert getattr(selector, moe._ADAPTER_MARKER)
        assert scheme.select_fp8_moe_backend is selector
        assert scheme.Fp8MoEMethod._init_moe_kernel.__wrapped__ is original_init

    def patch_fail():
        assert_installed()
        raise injected

    fail.patch_fail = patch_fail
    monkeypatch.setitem(sys.modules, fail.__name__, fail)
    entry = ("fp8_block_moe", "patch_fp8_block_moe_selector")
    monkeypatch.setattr(
        patches, "_PATCH_MODULES", (entry, ("fakepatch_fail", "patch_fail"))
    )
    mark = _patch_utils.undo_mark()
    try:
        with pytest.raises(RuntimeError, match="aborted at fakepatch_fail") as error:
            patches.apply_evas_patches()
        assert error.value.__cause__ is injected
        assert oracle.select_fp8_moe_backend is original_oracle
        assert scheme.select_fp8_moe_backend is original_scheme
        assert scheme.Fp8MoEMethod._init_moe_kernel is original_init
        assert patches._applied is False
        assert patches.PATCH_ERRORS["fakepatch_fail"] is injected
        assert len(_patch_utils._UNDO_LOG) == mark

        monkeypatch.setattr(patches, "_PATCH_MODULES", (entry,))
        patches.apply_evas_patches()
        assert patches._applied is True
        assert_installed()

        selector = oracle.select_fp8_moe_backend
        init = scheme.Fp8MoEMethod._init_moe_kernel
        installed_mark = _patch_utils.undo_mark()
        assert moe.install_evas_fp8_block_moe_selector()
        assert (
            oracle.select_fp8_moe_backend is scheme.select_fp8_moe_backend is selector
        )
        assert scheme.Fp8MoEMethod._init_moe_kernel is init
        assert _patch_utils.undo_mark() == installed_mark

        with monkeypatch.context() as mp:
            mp.delattr(scheme, "select_fp8_moe_backend")
            assert moe.install_evas_fp8_block_moe_selector()
            assert scheme.select_fp8_moe_backend is selector
            _patch_utils.undo_to(installed_mark)
            assert not hasattr(scheme, "select_fp8_moe_backend")
    finally:
        _patch_utils.undo_to(mark)


@pytest.mark.parametrize("preflight", [False, True], ids=["late", "preflight"])
def test_register_model_restores_front_loaded_shim_and_retries(
    monkeypatch, lpu_platform, reset_group, preflight
):
    import vllm_fl
    import vllm_fl.utils
    from vllm_fl.dispatch.backends.vendor.evas.patches import uva_compat

    monkeypatch.setattr(platform_compat, "_STEP_ORDER", ("scatter", "torch_compile"))
    monkeypatch.setattr(platform_compat, "_PATCHED", False)
    steps = {"preexisting"}
    monkeypatch.setattr(platform_compat, "_STEP_DONE", steps)

    class BaseTensor:
        def scatter_(self, *args):
            pass

        index_fill_ = index_copy_ = scatter_

    class Tensor(BaseTensor):
        pass

    def original_compile(fn):
        return object()

    torch_stub = types.SimpleNamespace(Tensor=Tensor, compile=original_compile)
    monkeypatch.setattr(platform_compat, "torch", torch_stub)
    monkeypatch.setattr(
        vllm_fl.utils, "DeviceInfo", lambda: types.SimpleNamespace(vendor_name="evas")
    )
    for name in (
        "_register_flagcx_connector",
        "register_quant_linear",
        "register_router",
        "_register_gdn_packed_decode_patch",
    ):
        monkeypatch.setattr(vllm_fl, name, lambda: None)
    monkeypatch.setattr(uva_compat, "apply_uva_compat", lambda: None)

    fail = types.ModuleType(patches.__name__ + ".fakepatch_fail")

    def check_shim_is_live():
        assert torch_stub.compile is not original_compile
        assert Tensor.scatter_ is not BaseTensor.scatter_

    def resolve_missing(name):
        if name == "patch_fail":
            check_shim_is_live()
        raise AttributeError(name)

    def patch_fail():
        check_shim_is_live()
        raise ValueError("injected late failure")

    if preflight:
        fail.__getattr__ = resolve_missing
    else:
        fail.patch_fail = patch_fail
    monkeypatch.setitem(sys.modules, fail.__name__, fail)
    monkeypatch.setattr(patches, "_PATCH_MODULES", (("fakepatch_fail", "patch_fail"),))
    message = "preflight failed" if preflight else "aborted at fakepatch_fail"
    with pytest.raises(RuntimeError, match=message) as error:
        vllm_fl.register_model()
    assert isinstance(
        error.value.__cause__, AttributeError if preflight else ValueError
    )
    assert torch_stub.compile is original_compile
    assert not {"scatter_", "index_fill_", "index_copy_"}.intersection(vars(Tensor))
    assert platform_compat._STEP_DONE is steps
    assert steps == {"preexisting"}
    assert not platform_compat._PATCHED
    assert not patches._applied

    monkeypatch.setattr(patches, "_PATCH_MODULES", ())
    vllm_fl.register_model()
    assert torch_stub.compile is not original_compile
    assert Tensor.scatter_ is not BaseTensor.scatter_
    assert {"preexisting", "scatter", "torch_compile"} == platform_compat._STEP_DONE
    assert platform_compat._PATCHED
    assert patches._applied


def test_group_installs_uva_in_the_same_transaction(monkeypatch, lpu_platform):
    from vllm.utils import platform_utils

    from vllm_fl.dispatch.backends.vendor.evas.patches import uva_compat

    monkeypatch.setattr(patches, "_applied", False)
    monkeypatch.setattr(patches, "PATCH_ERRORS", {})
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])
    monkeypatch.setattr(platform_compat, "patch_platform_compat", lambda: None)
    monkeypatch.delattr(platform_utils, "_fl_lpu_uva_patched", raising=False)
    original_uva = platform_utils.is_uva_available
    monkeypatch.setattr(platform_utils, "is_uva_available", original_uva)
    monkeypatch.setattr(uva_compat, "sys", types.SimpleNamespace(modules={}))
    monkeypatch.setattr(patches, "_PATCH_MODULES", ())

    mark = _patch_utils.undo_mark()
    try:
        patches.apply_evas_patches()
        assert patches._applied is True
        assert platform_utils.is_uva_available is uva_compat._uva_unavailable
        assert getattr(platform_utils, "_fl_lpu_uva_patched", False) is True
        assert patches.PATCH_ERRORS == {}
    finally:
        _patch_utils.undo_to(mark)
    assert platform_utils.is_uva_available is original_uva
    assert not hasattr(platform_utils, "_fl_lpu_uva_patched")


def test_uva_compat_records_and_rolls_back_rebound_modules(monkeypatch):
    from vllm.utils import platform_utils

    from vllm_fl.dispatch.backends.vendor.evas.patches import uva_compat

    monkeypatch.delattr(platform_utils, "_fl_lpu_uva_patched", raising=False)
    original_uva = platform_utils.is_uva_available
    monkeypatch.setattr(platform_utils, "is_uva_available", original_uva)
    probe = types.ModuleType("vllm._fake_uva_importer")
    probe.is_uva_available = original_uva
    monkeypatch.setattr(
        uva_compat, "sys", types.SimpleNamespace(modules={probe.__name__: probe})
    )

    mark = _patch_utils.undo_mark()
    try:
        assert uva_compat.apply_uva_compat() is True
        assert platform_utils.is_uva_available is uva_compat._uva_unavailable
        assert probe.is_uva_available is uva_compat._uva_unavailable
        assert getattr(platform_utils, "_fl_lpu_uva_patched", False) is True
    finally:
        _patch_utils.undo_to(mark)
    assert platform_utils.is_uva_available is original_uva
    assert probe.is_uva_available is original_uva
    assert not hasattr(platform_utils, "_fl_lpu_uva_patched")


def test_evas_runtime_guard_group_rolls_back_flag_gems_writes(
    monkeypatch, lpu_platform
):
    from vllm_fl.dispatch.backends.vendor.evas.patches import (
        evas_triton_guard,
        sum_dtype_guard,
    )

    def cat_fn(tensors, dim=0):
        return None

    def sum_fn(inp, *, dtype=None):
        return None

    sum_fn.__name__ = "sum"
    fake = types.ModuleType("flag_gems")
    fake._FULL_CONFIG = (("cat", cat_fn, None), ("sum", sum_fn, None))
    fake.FULL_CONFIG_BY_FUNC = {
        "cat": [("cat", cat_fn, None)],
        "sum": [("sum", sum_fn, None)],
    }
    fake.cat = cat_fn
    fake.sum = sum_fn
    monkeypatch.setitem(sys.modules, "flag_gems", fake)
    monkeypatch.setattr(evas_triton_guard, "_APPLIED", False)
    monkeypatch.setattr(sum_dtype_guard, "_APPLIED", False)
    monkeypatch.setattr(patches, "_runtime_applied", False)
    monkeypatch.setattr(patches, "PATCH_ERRORS", {})
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])

    def boom():
        raise RuntimeError("sum guard boom")

    monkeypatch.setattr(sum_dtype_guard, "install_evas_sum_dtype_guard", boom)
    with pytest.raises(RuntimeError, match="aborted at sum_dtype_guard"):
        patches.apply_evas_runtime_patches()
    assert fake._FULL_CONFIG[0][1] is cat_fn
    assert fake._FULL_CONFIG[1][1] is sum_fn
    assert fake.FULL_CONFIG_BY_FUNC["cat"][0][1] is cat_fn
    assert fake.FULL_CONFIG_BY_FUNC["sum"][0][1] is sum_fn
    assert fake.cat is cat_fn and fake.sum is sum_fn
    assert evas_triton_guard._APPLIED is False
    assert patches._runtime_applied is False
    assert "sum_dtype_guard" in patches.PATCH_ERRORS


def test_evas_runtime_guard_group_rejects_uninstalled_guard(monkeypatch, lpu_platform):
    from vllm_fl.dispatch.backends.vendor.evas.patches import evas_triton_guard

    monkeypatch.setattr(patches, "_runtime_applied", False)
    monkeypatch.setattr(patches, "PATCH_ERRORS", {})
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])
    monkeypatch.setattr(
        evas_triton_guard, "install_evas_triton_dense_guard", lambda: False
    )
    with pytest.raises(RuntimeError, match="aborted at evas_triton_guard"):
        patches.apply_evas_runtime_patches()
    assert patches._runtime_applied is False
    assert "evas_triton_guard" in patches.PATCH_ERRORS


def test_undo_to_logs_rollback_failures(monkeypatch):
    calls = []
    logged = []

    def broken():
        raise RuntimeError("rollback boom")

    def healthy():
        calls.append("restored")

    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [broken, healthy])
    monkeypatch.setattr(
        _patch_utils, "logger", types.SimpleNamespace(exception=logged.append)
    )
    _patch_utils.undo_to(0)
    assert calls == ["restored"]
    assert logged == ["evas patch rollback step failed"]


def test_nonblocking_copy_markers_are_rolled_back(monkeypatch):
    import torch

    from vllm_fl.dispatch.backends.vendor.evas.patches import nonblocking_copy

    before = {
        name: (hasattr(torch, name), getattr(torch, name, None))
        for name in (
            "_lpu_nonblocking_copy_patched",
            "_lpu_verified_copy_to_gpu_patched",
        )
    }
    original_copy = torch.Tensor.copy_
    original_to = torch.Tensor.to
    mark = _patch_utils.undo_mark()
    try:
        nonblocking_copy.patch_nonblocking_copy()
        assert getattr(torch, "_lpu_nonblocking_copy_patched", False) is True
    finally:
        _patch_utils.undo_to(mark)
    assert torch.Tensor.copy_ is original_copy
    assert torch.Tensor.to is original_to
    for name, (had, value) in before.items():
        assert hasattr(torch, name) is had
        if had:
            assert getattr(torch, name) == value


def test_uva_compat_rolls_back_when_a_later_module_rejects_rebinding(monkeypatch):
    from vllm.utils import platform_utils

    from vllm_fl.dispatch.backends.vendor.evas.patches import uva_compat

    class RejectBinding(types.ModuleType):
        def __setattr__(self, name, value):
            if name == "is_uva_available":
                raise RuntimeError("read-only binding")
            super().__setattr__(name, value)

    monkeypatch.delattr(platform_utils, "_fl_lpu_uva_patched", raising=False)
    original_uva = platform_utils.is_uva_available
    monkeypatch.setattr(platform_utils, "is_uva_available", original_uva)
    probe = types.ModuleType("vllm._fake_uva_importer")
    probe.is_uva_available = original_uva
    hostile = RejectBinding("vllm._hostile_uva_importer")
    types.ModuleType.__setattr__(hostile, "is_uva_available", original_uva)
    monkeypatch.setattr(
        uva_compat,
        "sys",
        types.SimpleNamespace(
            modules={probe.__name__: probe, hostile.__name__: hostile}
        ),
    )

    with pytest.raises(RuntimeError, match="read-only binding"):
        uva_compat.apply_uva_compat()
    assert platform_utils.is_uva_available is original_uva
    assert probe.is_uva_available is original_uva
    assert not hasattr(platform_utils, "_fl_lpu_uva_patched")
