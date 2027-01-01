# Copyright (c) 2026 BAAI. All rights reserved.

"""W8A8 execution errors must propagate through both dispatch call paths."""

import os

import pytest

import vllm_fl.dispatch as dispatch
from vllm_fl.dispatch import BackendImplKind, CachedOp, OpImpl


@pytest.mark.parametrize("fast_path", [True, False])
def test_w8a8_failure_does_not_retry_another_backend(monkeypatch, fast_path):
    op_name = "w8a8_dynamic_per_token_linear"
    dispatch.reset_default_manager()
    dispatch.reset_global_policy()
    monkeypatch.setattr(dispatch, "_OP_FAST_PATH_ENABLED", fast_path)
    manager = dispatch.get_default_manager()
    manager._state.initialized = True
    manager._state.init_pid = os.getpid()
    calls = []

    def fail(value):
        calls.append("primary")
        raise RuntimeError("kernel launch failed")

    def fallback(value):
        calls.append("fallback")
        return value

    manager.registry.register_impl(
        OpImpl(
            op_name=op_name,
            impl_id="default.primary",
            kind=BackendImplKind.DEFAULT,
            fn=fail,
            priority=100,
        )
    )
    manager.registry.register_impl(
        OpImpl(
            op_name=op_name,
            impl_id="default.fallback",
            kind=BackendImplKind.DEFAULT,
            fn=fallback,
            priority=0,
        )
    )
    try:
        with pytest.raises(RuntimeError, match="kernel launch failed"):
            CachedOp(op_name)(1)
        assert calls == ["primary"]
        assert manager.get_failed_impls(op_name) == {}
    finally:
        dispatch.reset_default_manager()
        dispatch.reset_global_policy()
