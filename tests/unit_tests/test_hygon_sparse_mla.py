# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon sparse MLA patch: kernel rebinding, argument adaptation and fallback.

vLLM 0.32's ``FlashMLASparseBackend`` takes its kernels from the native
``vllm._flashmla_C`` extension, which the HCU empty build does not compile.
The Hygon patch rebinds the prefill kernel to FlagGems' Triton implementation
and pins a shared-memory-safe tile for the HCU Triton backend. These tests use
fake modules, so they run on any host.
"""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def sparse_patch(monkeypatch):
    old_tle = os.environ.pop("FLAGGEMS_FLASHMLA_SPARSE_TLE", None)
    for name in [
        n for n in list(sys.modules) if n.startswith(("vllm", "flaggems_vllm"))
    ]:
        monkeypatch.delitem(sys.modules, name)

    calls = {}

    def fake_kernel(*args, **kwargs):
        calls["args"] = args
        calls["kwargs"] = kwargs
        return "fg-output", "fg-max-logits", "fg-lse"

    flaggems = ModuleType("flaggems_vllm")
    flaggems.__path__ = []
    flaggems_ops = ModuleType("flaggems_vllm.ops")
    flaggems_ops.__path__ = []
    flaggems_ops.flash_mla_sparse_fwd = fake_kernel
    flaggems.ops = flaggems_ops

    tuner = SimpleNamespace(configs=["old-config"], cache={"stale": 1})
    fg_sparse = ModuleType("flaggems_vllm.ops.flashmla_sparse")
    fg_sparse.triton_flash_mla_sparse_fwd = SimpleNamespace(fn=tuner)
    flaggems_ops.flashmla_sparse = fg_sparse

    monkeypatch.setitem(sys.modules, "flaggems_vllm", flaggems)
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops", flaggems_ops)
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops.flashmla_sparse", fg_sparse)

    class FakeConfig:
        def __init__(self, kwargs, num_warps=4, num_stages=3):
            self.kwargs = kwargs
            self.num_warps = num_warps
            self.num_stages = num_stages

    triton = ModuleType("triton")
    triton.Config = FakeConfig
    monkeypatch.setitem(sys.modules, "triton", triton)

    mla = ModuleType("vllm.v1.attention.backends.mla")
    mla.__path__ = []
    fm_sparse = ModuleType("vllm.v1.attention.backends.mla.flashmla_sparse")
    fm_sparse.flash_mla_sparse_fwd = "upstream-flashmla"
    mla.flashmla_sparse = fm_sparse
    backends = ModuleType("vllm.v1.attention.backends")
    backends.__path__ = []
    backends.mla = mla
    attention = ModuleType("vllm.v1.attention")
    attention.__path__ = []
    attention.backends = backends
    v1 = ModuleType("vllm.v1")
    v1.__path__ = []
    v1.attention = attention
    vllm = ModuleType("vllm")
    vllm.__path__ = []
    vllm.v1 = v1

    for name, mod in {
        "vllm": vllm,
        "vllm.v1": v1,
        "vllm.v1.attention": attention,
        "vllm.v1.attention.backends": backends,
        "vllm.v1.attention.backends.mla": mla,
        "vllm.v1.attention.backends.mla.flashmla_sparse": fm_sparse,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    source = (
        Path(__file__).resolve().parents[2]
        / "vllm_fl/dispatch/backends/vendor/hygon/patches/sparse_mla.py"
    )
    spec = importlib.util.spec_from_file_location("hygon_sparse_mla", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    yield {
        "module": module,
        "calls": calls,
        "ops": flaggems_ops,
        "tuner": tuner,
        "fm_sparse": fm_sparse,
    }
    if old_tle is None:
        os.environ.pop("FLAGGEMS_FLASHMLA_SPARSE_TLE", None)
    else:
        os.environ["FLAGGEMS_FLASHMLA_SPARSE_TLE"] = old_tle


def test_install_rebinds_prefill_kernel_and_is_idempotent(sparse_patch):
    module = sparse_patch["module"]

    assert module.install_sparse_mla_patches() is True
    rebound = sparse_patch["fm_sparse"].flash_mla_sparse_fwd
    assert rebound is not sparse_patch["ops"].flash_mla_sparse_fwd
    assert module.install_sparse_mla_patches() is True
    assert sparse_patch["fm_sparse"].flash_mla_sparse_fwd is rebound


def test_hcu_tile_is_pinned_and_tle_disabled(sparse_patch):
    module = sparse_patch["module"]

    assert module.install_sparse_mla_patches() is True

    assert os.environ["FLAGGEMS_FLASHMLA_SPARSE_TLE"] == "0"
    configs = sparse_patch["tuner"].configs
    assert len(configs) == 1
    assert configs[0].kwargs == {"BK": 32, "BH": 64}
    assert configs[0].num_warps == 8
    assert configs[0].num_stages == 1
    assert sparse_patch["tuner"].cache == {}


def test_wrapper_forwards_arguments_and_copies_into_out_buffer(sparse_patch):
    module = sparse_patch["module"]
    assert module.install_sparse_mla_patches() is True
    wrapper = sparse_patch["fm_sparse"].flash_mla_sparse_fwd

    class Buffer:
        def __init__(self):
            self.copied = None

        def copy_(self, src):
            self.copied = src

    out = Buffer()
    result = wrapper(
        "q",
        "kv",
        "idx",
        0.125,
        topk_length="lengths",
        out=out,
    )

    args, kwargs = sparse_patch["calls"]["args"], sparse_patch["calls"]["kwargs"]
    assert args == ("q", "kv", "idx", 0.125)
    assert kwargs == {
        "d_v": 512,
        "attn_sink": None,
        "topk_length": "lengths",
    }
    assert out.copied == "fg-output"
    assert result == (out, "fg-max-logits", "fg-lse")


def test_wrapper_returns_kernel_output_without_out_buffer(sparse_patch):
    module = sparse_patch["module"]
    assert module.install_sparse_mla_patches() is True
    wrapper = sparse_patch["fm_sparse"].flash_mla_sparse_fwd

    assert wrapper("q", "kv", "idx", 0.5) == (
        "fg-output",
        "fg-max-logits",
        "fg-lse",
    )


def test_missing_flaggems_leaves_upstream_untouched(sparse_patch, monkeypatch):
    module = sparse_patch["module"]
    monkeypatch.delattr(sparse_patch["ops"], "flash_mla_sparse_fwd")

    assert module.install_sparse_mla_patches() is False
    assert sparse_patch["fm_sparse"].flash_mla_sparse_fwd == "upstream-flashmla"
