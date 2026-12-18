# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon MLA cache-op registration contract.

``_C_cache_ops`` MLA kernels have no CUDA implementation in the empty vLLM
build, so the MLA layer aborts on its first cache update. The Hygon patch
registers FlagGems' Triton kernels for that dispatch key; these tests pin the
registration and the degradation when FlagGems is missing.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def mla_patch(monkeypatch):
    for name in [
        n for n in list(sys.modules) if n.startswith(("torch", "flaggems_vllm"))
    ]:
        monkeypatch.delitem(sys.modules, name)

    registered = []

    class Library:
        def __init__(self, namespace, kind):
            registered.append(("open", namespace, kind))

        def impl(self, name, fn, dispatch_key):
            registered.append(("impl", name, fn, dispatch_key))

    torch = ModuleType("torch")
    torch.library = SimpleNamespace(Library=Library)
    # A build without native CUDA kernels for these operators.
    torch._C = SimpleNamespace(
        _dispatch_has_kernel_for_dispatch_key=lambda qualified, key: False
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    flaggems = ModuleType("flaggems_vllm")
    flaggems.__path__ = []
    flaggems_ops = ModuleType("flaggems_vllm.ops")
    flaggems_ops.__path__ = []
    kernels = {}
    for name in ("concat_and_cache_mla", "concat_mla_q"):
        kernels[name] = lambda *args, _name=name: _name
        setattr(flaggems_ops, name, kernels[name])
    flaggems.ops = flaggems_ops
    monkeypatch.setitem(sys.modules, "flaggems_vllm", flaggems)
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops", flaggems_ops)

    source = (
        Path(__file__).resolve().parents[2]
        / "vllm_fl/dispatch/backends/vendor/hygon/patches/mla_cache_ops.py"
    )
    spec = importlib.util.spec_from_file_location("hygon_mla_cache_ops", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return SimpleNamespace(
        module=module,
        registered=registered,
        kernels=kernels,
        ops=flaggems_ops,
        torch=torch,
    )


def test_registers_flaggems_kernels_for_cuda(mla_patch):
    assert mla_patch.module.register_mla_cache_ops() is True

    assert mla_patch.registered == [
        ("open", "_C_cache_ops", "FRAGMENT"),
        (
            "impl",
            "concat_and_cache_mla",
            mla_patch.kernels["concat_and_cache_mla"],
            "CUDA",
        ),
        ("impl", "concat_mla_q", mla_patch.kernels["concat_mla_q"], "CUDA"),
    ]


def test_native_kernels_are_never_shadowed(mla_patch):
    mla_patch.torch._C._dispatch_has_kernel_for_dispatch_key = lambda qualified, key: (
        True
    )

    assert mla_patch.module.register_mla_cache_ops() is True
    assert mla_patch.registered == [("open", "_C_cache_ops", "FRAGMENT")]


def test_registration_is_idempotent(mla_patch):
    assert mla_patch.module.register_mla_cache_ops() is True
    assert mla_patch.module.register_mla_cache_ops() is True

    assert len(mla_patch.registered) == 3


def test_missing_flaggems_kernel_reports_failure(mla_patch, monkeypatch):
    monkeypatch.delattr(mla_patch.ops, "concat_mla_q")

    assert mla_patch.module.register_mla_cache_ops() is False
    assert mla_patch.registered == []
