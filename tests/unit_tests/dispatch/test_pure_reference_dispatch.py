# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU-only unit tests for the pure reference op dispatch path (RFC #262)."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_dispatch_modules():
    """Load real dispatch types, registry, policy, and manager without GPU/torch."""
    saved_modules = dict(sys.modules)

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []
        sys.modules[name] = mod
        return mod

    _pkg("vllm_fl")
    utils_mod = types.ModuleType("vllm_fl.utils")
    utils_mod.get_op_config = lambda: None
    sys.modules["vllm_fl.utils"] = utils_mod

    act_mod = types.ModuleType("vllm_fl.activation")
    act_mod.get_active_moe_defaults = lambda: None
    act_mod.merge_per_op_defaults = lambda defaults, explicit, fallback: explicit or fallback
    sys.modules["vllm_fl.activation"] = act_mod

    dispatch_pkg = _pkg("vllm_fl.dispatch")
    dispatch_pkg.__path__ = [str(REPO_ROOT / "vllm_fl" / "dispatch")]

    cfg_pkg = _pkg("vllm_fl.dispatch.config")
    cfg_pkg.get_config_path = lambda: None
    cfg_pkg.get_vendor_device_map = lambda: {}
    sys.modules["vllm_fl.dispatch.builtin_ops"] = types.ModuleType(
        "vllm_fl.dispatch.builtin_ops"
    )

    # Minimal io_common / io_dumper stubs so manager.py loads cleanly
    io_common = types.ModuleType("vllm_fl.dispatch.io_common")
    io_common.make_module_tag = lambda: "m"
    io_common.make_op_tag = lambda name: name
    io_common.next_exec_order = lambda: 0
    sys.modules["vllm_fl.dispatch.io_common"] = io_common

    io_dumper = types.ModuleType("vllm_fl.dispatch.io_dumper")
    io_dumper.dump_before = lambda *a, **kw: None
    io_dumper.dump_after = lambda *a, **kw: None
    io_dumper.dump_cleanup = lambda *a, **kw: None
    io_dumper.is_dump_enabled = lambda: False
    sys.modules["vllm_fl.dispatch.io_dumper"] = io_dumper

    loaded = {}
    for mod_name, rel_path in [
        ("vllm_fl.dispatch.types", "vllm_fl/dispatch/types.py"),
        ("vllm_fl.dispatch.registry", "vllm_fl/dispatch/registry.py"),
        ("vllm_fl.dispatch.policy", "vllm_fl/dispatch/policy.py"),
        ("vllm_fl.dispatch.manager", "vllm_fl/dispatch/manager.py"),
    ]:
        spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        loaded[mod_name.rsplit(".", 1)[-1]] = mod

    loaded["saved_modules"] = saved_modules
    return loaded


def _restore(env):
    sys.modules.clear()
    sys.modules.update(env["saved_modules"])


def _build_manager(env):
    types_mod = env["types"]
    registry = env["registry"].OpRegistry()
    registry.register_many(
        [
            types_mod.OpImpl(
                op_name="rms_norm",
                impl_id="vendor.cuda",
                kind=types_mod.BackendImplKind.VENDOR,
                fn=lambda x: ("vendor", x),
                vendor="cuda",
                priority=types_mod.BackendPriority.VENDOR,
            ),
            types_mod.OpImpl(
                op_name="rms_norm",
                impl_id="flaggems.default",
                kind=types_mod.BackendImplKind.DEFAULT,
                fn=lambda x: ("flagos", x),
                vendor=None,
                priority=types_mod.BackendPriority.DEFAULT,
            ),
            types_mod.OpImpl(
                op_name="rms_norm",
                impl_id="reference.torch",
                kind=types_mod.BackendImplKind.REFERENCE,
                fn=lambda x: ("reference", x),
                vendor=None,
                priority=types_mod.BackendPriority.REFERENCE,
            ),
            # An op that has flagos + vendor but NO reference implementation
            types_mod.OpImpl(
                op_name="custom_fused_op",
                impl_id="flaggems.default",
                kind=types_mod.BackendImplKind.DEFAULT,
                fn=lambda x: ("flagos", x),
                vendor=None,
                priority=types_mod.BackendPriority.DEFAULT,
            ),
            types_mod.OpImpl(
                op_name="custom_fused_op",
                impl_id="vendor.cuda",
                kind=types_mod.BackendImplKind.VENDOR,
                fn=lambda x: ("vendor", x),
                vendor="cuda",
                priority=types_mod.BackendPriority.VENDOR,
            ),
        ]
    )
    return env["manager"].OpManager(registry=registry, register_builtins=False)


def test_pure_reference_selects_only_reference_and_blocks_non_reference_fallback():
    env = _load_dispatch_modules()
    try:
        policy_mod = env["policy"]
        mgr = _build_manager(env)

        # Default policy picks flagos
        assert mgr.call("rms_norm", 1) == ("flagos", 1)

        # Under pure reference mode, rms_norm routes strictly to reference.torch
        with policy_mod.with_pure_reference():
            assert policy_mod.get_policy().get_default_order() == ["reference"]
            assert mgr.call("rms_norm", 42) == ("reference", 42)
            assert mgr.get_selected_impl_id("rms_norm") == "reference.torch"

            # Op without a REFERENCE impl must raise rather than leaking to flagos/vendor
            raised = False
            try:
                mgr.call("custom_fused_op", 42)
            except RuntimeError as exc:
                raised = "No REFERENCE (PyTorch) implementation available" in str(exc)
            assert raised, "Expected RuntimeError for missing reference op"

        # Exiting context restores default flagos dispatch cleanly
        assert mgr.call("rms_norm", 2) == ("flagos", 2)
    finally:
        _restore(env)


def test_pure_reference_overrides_explicit_per_op_order():
    env = _load_dispatch_modules()
    try:
        policy_mod = env["policy"]
        mgr = _build_manager(env)

        # Even if per_op_order tries to force vendor/flagos, reference_only blocks them
        forced = policy_mod.SelectionPolicy.from_dict(
            prefer=policy_mod.PREFER_REFERENCE_ONLY,
            strict=False,
            per_op_order={"rms_norm": ["vendor", "flagos", "reference"]},
        )
        with policy_mod.policy_context(forced):
            assert mgr.get_selected_impl_id("rms_norm") == "reference.torch"
            candidates = mgr.resolve_candidates("rms_norm")
            assert [c.impl_id for c in candidates] == ["reference.torch"]
    finally:
        _restore(env)


def test_reference_vs_reference_only_contrast():
    env = _load_dispatch_modules()
    try:
        policy_mod = env["policy"]
        mgr = _build_manager(env)

        # prefer="reference" still falls back to flagos for ops without a reference impl
        with policy_mod.with_preference("reference"):
            assert mgr.call("rms_norm", 7) == ("reference", 7)
            assert mgr.call("custom_fused_op", 7) == ("flagos", 7)

        # prefer="reference_only" strictly forbids non-reference fallback
        with policy_mod.with_preference("reference_only"):
            assert mgr.call("rms_norm", 7) == ("reference", 7)
            try:
                mgr.resolve_candidates("custom_fused_op")
                raise AssertionError("Expected RuntimeError under reference_only")
            except RuntimeError as exc:
                assert "custom_fused_op" in str(exc)
    finally:
        _restore(env)


def test_env_var_reference_only_ignores_platform_per_op_fallback():
    env = _load_dispatch_modules()
    old_prefer = os.environ.get("VLLM_FL_PREFER")
    try:
        os.environ["VLLM_FL_PREFER"] = "reference_only"
        policy_mod = env["policy"]
        pm = policy_mod.PolicyManager.get_instance()
        pm.reset_global_policy()
        p = pm.get_policy()
        assert p.prefer == policy_mod.PREFER_REFERENCE_ONLY
        assert p.get_default_order() == ["reference"]
        assert "prefer=reference_only" in p.fingerprint()
    finally:
        if old_prefer is None:
            os.environ.pop("VLLM_FL_PREFER", None)
        else:
            os.environ["VLLM_FL_PREFER"] = old_prefer
        _restore(env)
