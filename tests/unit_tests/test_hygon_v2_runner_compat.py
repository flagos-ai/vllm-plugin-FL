# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon V2 runner compatibility: borrowed-storage ``weak_ref_tensor``."""

import importlib.util
import logging
import sys
import weakref
from pathlib import Path
from types import ModuleType

import pytest

torch = pytest.importorskip("torch")


def _load_compat(monkeypatch):
    vllm_logger = ModuleType("vllm.logger")
    vllm_logger.init_logger = logging.getLogger
    monkeypatch.setitem(sys.modules, vllm_logger.__name__, vllm_logger)
    source = (
        Path(__file__).resolve().parents[2]
        / "vllm_fl/dispatch/backends/vendor/hygon/v2_runner_compat.py"
    )
    spec = importlib.util.spec_from_file_location("_hygon_v2_runner_compat", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("has_native_kernel", [False, True])
def test_weak_ref_registration_keeps_one_library(monkeypatch, has_native_kernel):
    compat = _load_compat(monkeypatch)
    registrations = []

    class Library:
        def __init__(self, namespace, kind, key):
            assert (namespace, kind, key) == ("_C", "IMPL", "CUDA")
            registrations.append(weakref.ref(self))

        def impl(self, op_name, kernel):
            assert op_name == "weak_ref_tensor"
            assert kernel is compat._weak_ref_tensor

    def has_kernel(op_name, key):
        assert (op_name, key) == ("_C::weak_ref_tensor", "CUDA")
        return has_native_kernel

    monkeypatch.setattr(torch.library, "Library", Library)
    monkeypatch.setattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", has_kernel)

    compat.install_v2_runner_compat()
    compat.install_v2_runner_compat()

    if has_native_kernel:
        assert not registrations
    else:
        (library,) = registrations
        assert library() is not None


def test_weak_ref_tensor_borrows_storage_without_owning_it(monkeypatch):
    compat = _load_compat(monkeypatch)
    if not hasattr(torch._C, "_construct_storage_from_data_pointer"):
        pytest.skip("torch build lacks _construct_storage_from_data_pointer")
    source = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    borrowed = compat._weak_ref_tensor(source)
    assert borrowed.data_ptr() == source.data_ptr()
    assert borrowed.shape == source.shape
    assert borrowed.stride() == source.stride()
    assert torch.equal(borrowed, source)
    empty = source[:0]
    assert compat._weak_ref_tensor(empty) is empty
