# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU probes for the all-or-nothing LPU patch group installer.

A missing entry point aborts before any consumer is rebound, and a failure
inside the group restores the bindings installed so far while leaving
``_applied`` unset.  The registry probes pin that ``_PATCH_MODULES`` matches
the shipped patch modules and functions.
"""

import ast
import sys
import types
from pathlib import Path

import pytest

from vllm_fl.dispatch.backends.vendor.evas import patches
from vllm_fl.dispatch.backends.vendor.evas.patches import _patch_utils, platform_compat


def _install_fake_module_tree(monkeypatch, name, **attrs):
    """Install a module and its parent packages in ``sys.modules``."""
    parts = name.split(".")
    parent = None
    for index, part in enumerate(parts, start=1):
        prefix = ".".join(parts[:index])
        is_leaf = index == len(parts)
        if is_leaf or prefix not in sys.modules:
            module = types.ModuleType(prefix)
            if not is_leaf:
                module.__path__ = []
            monkeypatch.setitem(sys.modules, prefix, module)
        else:
            module = sys.modules[prefix]
        if parent is not None:
            monkeypatch.setattr(parent, part, module, raising=False)
        parent = module
    for key, value in attrs.items():
        setattr(parent, key, value)
    return parent


@pytest.fixture
def install_fake(monkeypatch):
    """Return a helper that installs fake modules into ``sys.modules``."""

    def install(name, **attrs):
        return _install_fake_module_tree(monkeypatch, name, **attrs)

    return install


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


def test_patch_transaction_rolls_back_all_binding_classes(monkeypatch):
    module = types.ModuleType("vllm._txn_probe")
    module.existing = "old"
    consumer = types.ModuleType("vllm._txn_consumer")
    old = lambda: "old"  # noqa: E731 - probe identity only
    new = lambda: "new"  # noqa: E731 - probe identity only
    consumer.probe_fn = old
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])

    mapping = {"keep": "old"}
    marker_owner = types.SimpleNamespace()
    mark = _patch_utils.undo_mark()

    def apply(transaction):
        transaction.bind(module, "existing", "new")
        transaction.bind(module, "added", 1)
        transaction.bind_mapping(mapping, "keep", "new")
        transaction.bind_mapping(mapping, "added", [1])
        transaction.mark_patched(marker_owner, "_patched")
        transaction.rebind({"probe_fn": (old, new)})

    def apply_and_fail(transaction):
        apply(transaction)
        raise RuntimeError("injected failure")

    with (
        pytest.raises(RuntimeError, match="injected failure"),
        _patch_utils.PatchTransaction() as transaction,
    ):
        apply_and_fail(transaction)

    assert module.existing == "old"
    assert not hasattr(module, "added")
    assert mapping == {"keep": "old"}
    assert not hasattr(marker_owner, "_patched")
    assert consumer.probe_fn is old
    assert _patch_utils.undo_mark() == mark

    with _patch_utils.PatchTransaction() as transaction:
        apply(transaction)
    assert module.existing == "new"
    assert module.added == 1
    assert mapping == {"keep": "new", "added": [1]}
    assert marker_owner._patched is True
    assert consumer.probe_fn is new


def test_patch_transaction_rolls_back_when_binding_is_rejected(monkeypatch):
    class RejectingTarget:
        def __init__(self):
            object.__setattr__(self, "ok", "old")

        def __setattr__(self, name, value):
            if name == "bad":
                raise RuntimeError("read-only binding")
            object.__setattr__(self, name, value)

    target = RejectingTarget()
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])
    with (
        pytest.raises(RuntimeError, match="read-only binding"),
        _patch_utils.PatchTransaction() as transaction,
    ):
        transaction.bind(target, "ok", "new")
        transaction.bind(target, "bad", 1)

    assert target.ok == "old"
    assert not hasattr(target, "bad")
    assert _patch_utils.undo_mark() == 0


@pytest.mark.usefixtures("skip_platform_compat")
def test_group_preflight_hook_aborts_before_patch_bindings(
    monkeypatch, lpu_platform, reset_group
):
    consumer = types.ModuleType("vllm._preflight_consumer")
    old = lambda: "old"  # noqa: E731 - probe identity only
    consumer.probe_fn = old
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)

    ran = []
    ok = types.ModuleType(patches.__name__ + ".fakepatch_ok")

    def patch_ok():
        ran.append("ok")
        _patch_utils.rebind({"probe_fn": (old, lambda: "new")})

    ok.patch_ok = patch_ok
    monkeypatch.setitem(sys.modules, ok.__name__, ok)

    bad = types.ModuleType(patches.__name__ + ".fakepatch_preflight")

    def preflight():
        if not hasattr(consumer, "missing_api"):
            raise AttributeError("missing_api")

    bad._preflight = preflight
    bad.patch_preflight = lambda: ran.append("bad")
    monkeypatch.setitem(sys.modules, bad.__name__, bad)
    monkeypatch.setattr(
        patches,
        "_PATCH_MODULES",
        (("fakepatch_ok", "patch_ok"), ("fakepatch_preflight", "patch_preflight")),
    )

    with pytest.raises(RuntimeError, match="preflight failed") as error:
        patches.apply_evas_patches()
    assert isinstance(error.value.__cause__, AttributeError)
    assert ran == []
    assert consumer.probe_fn is old
    assert "fakepatch_preflight" in patches.PATCH_ERRORS
    assert patches._applied is False


def test_platform_compat_step_failure_rolls_back_atomically(monkeypatch):
    owner = types.SimpleNamespace(first="old")

    def first_step():
        _patch_utils.bind_attribute(owner, "first", "new")
        _patch_utils.bind_attribute(owner, "added", 1)

    def second_step():
        raise RuntimeError("step boom")

    original_steps = set()
    monkeypatch.setattr(platform_compat, "_STEP_ORDER", ("first", "second"))
    monkeypatch.setattr(
        platform_compat,
        "_STEP_FUNCS",
        {"first": first_step, "second": second_step},
    )
    monkeypatch.setattr(platform_compat, "_STEP_DONE", original_steps)
    monkeypatch.setattr(platform_compat, "_PATCHED", False)
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])

    with pytest.raises(RuntimeError, match="step boom"):
        platform_compat.patch_platform_compat(steps=("first", "second"))

    assert owner.first == "old"
    assert not hasattr(owner, "added")
    assert platform_compat._STEP_DONE is original_steps
    assert platform_compat._PATCHED is False
    assert _patch_utils.undo_mark() == 0


@pytest.mark.usefixtures("skip_platform_compat")
def test_group_restores_structured_output_class_binding_and_retries(
    monkeypatch, lpu_platform, reset_group, install_fake
):
    from vllm_fl.dispatch.backends.vendor.evas.patches import structured_output

    fake_name = "vllm.v1.worker.gpu.structured_outputs"
    fake = install_fake(fake_name)

    class Worker:
        def apply_grammar_bitmask(self):
            pass

    original = Worker.apply_grammar_bitmask
    fake.StructuredOutputsWorker = Worker
    monkeypatch.setitem(sys.modules, fake_name, fake)
    consumer = types.ModuleType("vllm._structured_probe")
    consumer.apply_grammar_bitmask = original
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)
    monkeypatch.setattr(structured_output, "_PATCHED", False)

    fail = types.ModuleType(patches.__name__ + ".fakepatch_fail")

    def patch_fail():
        assert (
            Worker.apply_grammar_bitmask is structured_output._apply_grammar_bitmask_lpu
        )
        raise ValueError("injected late failure")

    fail.patch_fail = patch_fail
    monkeypatch.setitem(sys.modules, fail.__name__, fail)
    entry = ("structured_output", "patch_structured_output")
    monkeypatch.setattr(
        patches, "_PATCH_MODULES", (entry, ("fakepatch_fail", "patch_fail"))
    )

    with pytest.raises(RuntimeError, match="aborted at fakepatch_fail") as error:
        patches.apply_evas_patches()
    assert isinstance(error.value.__cause__, ValueError)
    assert Worker.apply_grammar_bitmask is original
    assert consumer.apply_grammar_bitmask is original
    assert not structured_output._PATCHED
    assert not patches._applied

    monkeypatch.setattr(patches, "_PATCH_MODULES", (entry,))
    patches.apply_evas_patches()
    assert Worker.apply_grammar_bitmask is structured_output._apply_grammar_bitmask_lpu
    assert consumer.apply_grammar_bitmask is Worker.apply_grammar_bitmask
    assert structured_output._PATCHED
    assert patches._applied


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


def test_patch_registry_matches_patch_functions():
    excluded = {
        "__init__",
        "_patch_utils",
        "platform_compat",
        "uva_compat",
    }
    patch_dir = Path(patches.__file__).parent
    entries = list(patches._PATCH_MODULES)
    assert len(entries) == len(set(entries))
    assert not ({name for name, _ in entries} & excluded)
    for module_name, function_name in entries:
        path = patch_dir / f"{module_name}.py"
        assert path.is_file()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert function_name in functions
    discovered = set()
    for path in patch_dir.glob("*.py"):
        if path.stem in excluded:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and node.name.startswith("patch_"):
                discovered.add((path.stem, node.name))
    assert set(entries) == discovered
