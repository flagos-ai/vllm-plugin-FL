# Copyright (c) 2026 BAAI. All rights reserved.
"""_call_with_hooks keeps the operator call alive when dump hooks fail."""

import pytest

import vllm_fl.dispatch.manager as manager_mod

pytest.importorskip("vllm", reason="requires real vllm")


def _manager_with_dump(tmp_path, monkeypatch):
    from vllm_fl.dispatch import io_dumper

    io_dumper.enable_io_dump(dump_dir=str(tmp_path), with_metas=True)
    manager = manager_mod.OpManager()
    manager._state.initialized = True
    manager._state.init_pid = __import__("os").getpid()
    # A swallowed dump_after failure leaves the pairing entry behind; clear
    # the thread-local stacks so later files see a pristine dumper.
    monkeypatch.setattr(io_dumper._dump_pairing, "stack", {}, raising=False)
    monkeypatch.setattr(io_dumper._print_pairing, "stack", {}, raising=False)
    return manager, io_dumper


class TestHookFailureIsolation:
    def test_dump_before_failure_is_swallowed(self, tmp_path, monkeypatch):
        manager, io_dumper = _manager_with_dump(tmp_path, monkeypatch)

        def broken_before(*args, **kwargs):
            raise RuntimeError("dump_before exploded")

        monkeypatch.setattr(manager_mod, "dump_before", broken_before)
        try:
            out = manager._call_with_hooks("op", lambda a, b: a + b, (1, 2), {})
            assert out == 3  # the operator result survives the hook failure
        finally:
            io_dumper.disable_io_dump()

    def test_dump_after_failure_is_swallowed(self, tmp_path, monkeypatch):
        manager, io_dumper = _manager_with_dump(tmp_path, monkeypatch)

        def broken_after(*args, **kwargs):
            raise RuntimeError("dump_after exploded")

        def constant_fn(*args, **kwargs):
            return 7

        monkeypatch.setattr(manager_mod, "dump_after", broken_after)
        try:
            assert manager._call_with_hooks("op", constant_fn, (), {}) == 7
        finally:
            io_dumper.disable_io_dump()

    def test_dump_cleanup_failure_is_swallowed_on_fn_raise(self, tmp_path, monkeypatch):
        manager, io_dumper = _manager_with_dump(tmp_path, monkeypatch)

        def boom(*args, **kwargs):
            raise ValueError("fn failed")

        def broken_cleanup(op_name):
            raise RuntimeError("cleanup exploded too")

        monkeypatch.setattr(manager_mod, "dump_cleanup", broken_cleanup)
        try:
            with pytest.raises(ValueError, match="fn failed"):
                manager._call_with_hooks("opraise", boom, (1,), {})
        finally:
            io_dumper.disable_io_dump()

    def test_successful_cleanup_runs_on_fn_raise(self, tmp_path, monkeypatch):
        manager, io_dumper = _manager_with_dump(tmp_path, monkeypatch)
        cleaned = []
        monkeypatch.setattr(manager_mod, "dump_cleanup", lambda op: cleaned.append(op))

        def boom(*args, **kwargs):
            raise ValueError("fn failed 2")

        try:
            with pytest.raises(ValueError, match="fn failed 2"):
                manager._call_with_hooks("opraise2", boom, (1,), {})
            assert cleaned == ["opraise2"]
        finally:
            io_dumper.disable_io_dump()
