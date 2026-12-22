# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon sparse MLA patch: kernel rebinding, argument adaptation and fallback.

vLLM 0.32's ``FlashMLASparseBackend`` takes its kernels from the native
``vllm._flashmla_C`` extension, which the HCU empty build does not compile.
The Hygon patch rebinds the prefill kernel to FlagGems' Triton implementation
and pins a shared-memory-safe tile for the HCU Triton backend. These tests use
fake modules, so they run on any host; the ``out=`` contract is additionally
exercised with real torch tensors.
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

    tuner = SimpleNamespace(
        configs=["old-config"], cache={"stale": 1}, configs_hash="stale-hash"
    )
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
        "fg_sparse": fg_sparse,
        "mla": mla,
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
    assert not hasattr(sparse_patch["tuner"], "configs_hash")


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


def test_wrapper_copies_into_real_tensor_out_and_aliases_return(sparse_patch):
    torch = pytest.importorskip("torch")
    module = sparse_patch["module"]
    expected_output = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    expected_max = torch.randn(2, 3, dtype=torch.float32)
    expected_lse = torch.randn(2, 3, dtype=torch.float32)

    def tensor_kernel(*args, **kwargs):
        return expected_output.clone(), expected_max, expected_lse

    sparse_patch["ops"].flash_mla_sparse_fwd = tensor_kernel
    assert module.install_sparse_mla_patches() is True
    wrapper = sparse_patch["fm_sparse"].flash_mla_sparse_fwd

    out = torch.zeros_like(expected_output)
    output, max_logits, lse = wrapper(
        torch.zeros(1), torch.zeros(1), torch.zeros(1), 0.5, out=out
    )

    assert output is out
    assert torch.equal(out, expected_output)
    assert max_logits is expected_max
    assert lse is expected_lse


def test_wrapper_returns_real_tensor_without_out(sparse_patch):
    torch = pytest.importorskip("torch")
    module = sparse_patch["module"]
    expected_output = torch.randn(2, 3, 4, dtype=torch.bfloat16)

    def tensor_kernel(*args, **kwargs):
        return expected_output, None, None

    sparse_patch["ops"].flash_mla_sparse_fwd = tensor_kernel
    assert module.install_sparse_mla_patches() is True
    wrapper = sparse_patch["fm_sparse"].flash_mla_sparse_fwd

    result = wrapper(torch.zeros(1), torch.zeros(1), torch.zeros(1), 0.5)

    assert result[0] is expected_output


@pytest.mark.parametrize("initial_tle", [None, "1"])
def test_missing_flaggems_leaves_process_state_untouched(
    sparse_patch, monkeypatch, initial_tle
):
    module = sparse_patch["module"]
    if initial_tle is None:
        monkeypatch.delenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", raising=False)
    else:
        monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", initial_tle)
    monkeypatch.delattr(sparse_patch["ops"], "flash_mla_sparse_fwd")

    assert module.install_sparse_mla_patches() is False
    assert sparse_patch["fm_sparse"].flash_mla_sparse_fwd == "upstream-flashmla"
    assert sparse_patch["tuner"].configs == ["old-config"]
    assert sparse_patch["tuner"].cache == {"stale": 1}
    assert sparse_patch["tuner"].configs_hash == "stale-hash"
    if initial_tle is None:
        assert "FLAGGEMS_FLASHMLA_SPARSE_TLE" not in os.environ
    else:
        assert os.environ["FLAGGEMS_FLASHMLA_SPARSE_TLE"] == initial_tle


@pytest.mark.parametrize(
    "layout", ["missing_tuner", "missing_configs", "empty_configs"]
)
def test_tuner_layout_mismatch_leaves_process_state_untouched(
    sparse_patch, monkeypatch, layout
):
    module = sparse_patch["module"]
    tuner = sparse_patch["tuner"]
    monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", "1")
    if layout == "missing_tuner":
        sparse_patch["fg_sparse"].triton_flash_mla_sparse_fwd = SimpleNamespace(fn=None)
    elif layout == "missing_configs":
        del tuner.configs
    else:
        tuner.configs = []

    assert module.install_sparse_mla_patches() is False
    assert sparse_patch["fm_sparse"].flash_mla_sparse_fwd == "upstream-flashmla"
    assert os.environ["FLAGGEMS_FLASHMLA_SPARSE_TLE"] == "1"
    assert tuner.cache == {"stale": 1}
    assert tuner.configs_hash == "stale-hash"
    if layout == "missing_configs":
        assert not hasattr(tuner, "configs")
    elif layout == "empty_configs":
        assert tuner.configs == []


@pytest.mark.parametrize("initial_tle", [None, "1"])
def test_failed_rebinding_restores_env_and_tuner(
    sparse_patch, monkeypatch, initial_tle
):
    module = sparse_patch["module"]
    tuner = sparse_patch["tuner"]
    if initial_tle is None:
        monkeypatch.delenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", raising=False)
    else:
        monkeypatch.setenv("FLAGGEMS_FLASHMLA_SPARSE_TLE", initial_tle)

    class RejectFlashMlaBinding(ModuleType):
        def __setattr__(self, name, value):
            if name == "flash_mla_sparse_fwd":
                raise RuntimeError("read-only binding")
            super().__setattr__(name, value)

    hostile = RejectFlashMlaBinding("vllm.v1.attention.backends.mla.flashmla_sparse")
    ModuleType.__setattr__(hostile, "flash_mla_sparse_fwd", "upstream-flashmla")
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.attention.backends.mla.flashmla_sparse",
        hostile,
    )
    monkeypatch.setattr(sparse_patch["mla"], "flashmla_sparse", hostile)

    assert module.install_sparse_mla_patches() is False
    assert tuner.configs == ["old-config"]
    assert tuner.cache == {"stale": 1}
    assert tuner.configs_hash == "stale-hash"
    if initial_tle is None:
        assert "FLAGGEMS_FLASHMLA_SPARSE_TLE" not in os.environ
    else:
        assert os.environ["FLAGGEMS_FLASHMLA_SPARSE_TLE"] == initial_tle

    monkeypatch.delitem(sys.modules, "vllm.v1.attention.backends.mla.flashmla_sparse")
    monkeypatch.setattr(
        sparse_patch["mla"], "flashmla_sparse", sparse_patch["fm_sparse"]
    )
    assert module.install_sparse_mla_patches() is True
    assert sparse_patch["fm_sparse"].flash_mla_sparse_fwd != "upstream-flashmla"
    assert os.environ["FLAGGEMS_FLASHMLA_SPARSE_TLE"] == "0"


@pytest.mark.parametrize(
    ("kv_cache_dtype", "model_dtype", "expected"),
    [
        ("auto", "bfloat16", "bfloat16"),
        ("auto", "bf16", "bfloat16"),
        ("auto", "torch.bfloat16", "bfloat16"),
        (None, "bfloat16", "bfloat16"),
        ("bfloat16", None, "bfloat16"),
        ("bf16", None, "bfloat16"),
    ],
)
def test_validate_kv_cache_dtype_accepts_bf16(
    sparse_patch, kv_cache_dtype, model_dtype, expected
):
    assert expected == "bfloat16"
    sparse_patch["module"].validate_sparse_mla_kv_cache_dtype(
        kv_cache_dtype, model_dtype
    )


@pytest.mark.parametrize(
    ("kv_cache_dtype", "model_dtype"),
    [
        ("auto", None),
        ("auto", "float16"),
        ("auto", "torch.float16"),
        ("float16", "bfloat16"),
        ("fp8", "bfloat16"),
        ("fp8_e4m3", "bfloat16"),
        ("fp8_ds_mla", "bfloat16"),
        ("nvfp4_ds_mla", "bfloat16"),
    ],
)
def test_validate_kv_cache_dtype_rejects_non_bf16(
    sparse_patch, kv_cache_dtype, model_dtype
):
    with pytest.raises(NotImplementedError, match="BF16 KV cache"):
        sparse_patch["module"].validate_sparse_mla_kv_cache_dtype(
            kv_cache_dtype, model_dtype
        )
