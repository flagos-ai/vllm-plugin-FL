# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon DSA indexer patch: which call sites it rebinds and how it degrades.

vLLM 0.32 only runs ``SparseAttnIndexer`` on CUDA/ROCm/XPU/CPU. The Hygon
patch routes ``forward_native`` to the CUDA body and swaps the six kernels it
calls for FlagGems' Triton implementations. These tests pin the rebinding
contract with fake modules, so they run on any host.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def dsa_patch(monkeypatch):
    """Load only the patch source, isolated from the real vLLM and FlagGems."""
    for name in [
        n for n in list(sys.modules) if n.startswith(("vllm", "flaggems_vllm"))
    ]:
        monkeypatch.delitem(sys.modules, name)

    kwargs = {}

    def fake_kernel(name):
        def kernel(*args, **kw):
            kwargs[name] = (args, kw)
            return name

        return kernel

    kernels = {
        name: fake_kernel(name)
        for name in (
            "cp_gather_indexer_k_quant_cache",
            "fp8_fp4_mqa_logits",
            "fp8_fp4_paged_mqa_logits",
            "indexer_k_quant_and_cache",
            "paged_mqa_logits",
            "top_k_per_row_decode",
            "top_k_per_row_prefill",
        )
    }

    flaggems = ModuleType("flaggems_vllm")
    flaggems.__path__ = []
    flaggems_ops = ModuleType("flaggems_vllm.ops")
    flaggems_ops.__path__ = []
    for name, fn in kernels.items():
        setattr(flaggems_ops, name, fn)
    flaggems.ops = flaggems_ops
    monkeypatch.setitem(sys.modules, "flaggems_vllm", flaggems)
    monkeypatch.setitem(sys.modules, "flaggems_vllm.ops", flaggems_ops)

    class SparseAttnIndexer:
        def forward_native(self, *args):
            raise NotImplementedError("only CUDA, ROCm, XPU and CPU")

        def forward_cuda(self, *args):
            return "cuda-body"

    sai = ModuleType("vllm.model_executor.layers.sparse_attn_indexer")
    sai.SparseAttnIndexer = SparseAttnIndexer
    sai.fp8_fp4_mqa_logits = "upstream-mqa"
    sai.fp8_fp4_paged_mqa_logits = "upstream-paged"
    layers = ModuleType("vllm.model_executor.layers")
    layers.__path__ = []
    layers.sparse_attn_indexer = sai
    model_executor = ModuleType("vllm.model_executor")
    model_executor.__path__ = []
    model_executor.layers = layers
    custom_ops = ModuleType("vllm._custom_ops")
    for name in (
        "cp_gather_indexer_k_quant_cache",
        "indexer_k_quant_and_cache",
        "top_k_per_row_decode",
        "top_k_per_row_prefill",
    ):
        setattr(custom_ops, name, "upstream-" + name)
    vllm = ModuleType("vllm")
    vllm.__path__ = []
    vllm._custom_ops = custom_ops
    vllm.model_executor = model_executor
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", custom_ops)
    monkeypatch.setitem(sys.modules, "vllm.model_executor", model_executor)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers", layers)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.sparse_attn_indexer", sai
    )

    source = (
        Path(__file__).resolve().parents[2]
        / "vllm_fl/dispatch/backends/vendor/hygon/patches/dsa_indexer.py"
    )
    spec = importlib.util.spec_from_file_location("hygon_dsa_indexer", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return dict(
        module=module,
        kernels=kernels,
        calls=kwargs,
        ops=flaggems_ops,
        sai=sai,
        custom_ops=custom_ops,
        indexer=SparseAttnIndexer,
    )


def test_forward_native_runs_the_cuda_body(dsa_patch):
    assert dsa_patch["module"].install_dsa_indexer_patches() is True

    assert dsa_patch["indexer"].forward_native(None) == "cuda-body"


def test_every_indexer_kernel_is_rebound(dsa_patch):
    assert dsa_patch["module"].install_dsa_indexer_patches() is True

    kernels = dsa_patch["kernels"]
    for name in (
        "cp_gather_indexer_k_quant_cache",
        "indexer_k_quant_and_cache",
        "top_k_per_row_decode",
        "top_k_per_row_prefill",
    ):
        assert getattr(dsa_patch["custom_ops"], name) is kernels[name]
    assert dsa_patch["sai"].fp8_fp4_mqa_logits is kernels["fp8_fp4_mqa_logits"]
    assert (
        dsa_patch["sai"].fp8_fp4_paged_mqa_logits
        is not kernels["fp8_fp4_paged_mqa_logits"]
    )


def test_paged_adapter_uses_the_hcu_paged_kernel(dsa_patch):
    assert dsa_patch["module"].install_dsa_indexer_patches() is True
    paged = dsa_patch["sai"].fp8_fp4_paged_mqa_logits

    assert (
        paged(
            ("q_values", None),
            "kv_cache",
            "weights",
            "context_lens",
            "block_tables",
            "schedule_metadata",
            4096,
            clean_logits=False,
            indices="request-indices",
        )
        == "paged_mqa_logits"
    )

    args, kwargs = dsa_patch["calls"]["paged_mqa_logits"]
    assert args[0] == ("q_values", None)
    assert args[1] == "kv_cache"
    assert args[5] is None  # DeepGEMM schedule metadata is Triton-unused
    assert args[6] == 4096
    assert kwargs == {"clean_logits": False}
    assert "fp8_fp4_paged_mqa_logits" not in dsa_patch["calls"]


def test_paged_adapter_falls_back_for_unsupported_layouts(dsa_patch, monkeypatch):
    assert dsa_patch["module"].install_dsa_indexer_patches() is True

    def reject(*args, **kwargs):
        raise ValueError("Unsupported paged MQA FP8 page/query layout")

    monkeypatch.setattr(dsa_patch["ops"], "paged_mqa_logits", reject)
    paged = dsa_patch["sai"].fp8_fp4_paged_mqa_logits

    assert (
        paged(
            ("q_values", None),
            "kv_cache",
            "weights",
            "context_lens",
            "block_tables",
            "schedule_metadata",
            4096,
        )
        == "fp8_fp4_paged_mqa_logits"
    )
    args, _ = dsa_patch["calls"]["fp8_fp4_paged_mqa_logits"]
    assert args[3] == "context_lens"


def test_paged_adapter_keeps_fp4_queries_on_the_generic_kernel(dsa_patch):
    assert dsa_patch["module"].install_dsa_indexer_patches() is True
    paged = dsa_patch["sai"].fp8_fp4_paged_mqa_logits

    assert (
        paged(
            ("q_values", None),
            "kv_cache",
            "weights",
            "context_lens",
            "block_tables",
            "schedule_metadata",
            4096,
        )
        == "paged_mqa_logits"
    )
    dsa_patch["calls"].clear()

    # MXFP4 queries carry a companion scale, which the static-grid FP8 kernel
    # rejects; the generic fp8/fp4 kernel must handle them.
    assert (
        paged(
            ("q_values", "q_scale"),
            "kv_cache",
            "weights",
            "context_lens",
            "block_tables",
            "schedule_metadata",
            4096,
        )
        == "fp8_fp4_paged_mqa_logits"
    )
    assert "paged_mqa_logits" not in dsa_patch["calls"]


def test_install_is_idempotent(dsa_patch):
    module = dsa_patch["module"]
    assert module.install_dsa_indexer_patches() is True
    rebound = dsa_patch["sai"].fp8_fp4_mqa_logits

    assert module.install_dsa_indexer_patches() is True

    assert dsa_patch["sai"].fp8_fp4_mqa_logits is rebound


def test_missing_flaggems_leaves_upstream_untouched(dsa_patch, monkeypatch):
    # Dropping one kernel makes the probe's from-import fail regardless of what
    # the host has installed.
    monkeypatch.delattr(dsa_patch["ops"], "top_k_per_row_prefill")

    assert dsa_patch["module"].install_dsa_indexer_patches() is False
    assert dsa_patch["sai"].fp8_fp4_mqa_logits == "upstream-mqa"
    assert dsa_patch["custom_ops"].top_k_per_row_prefill == (
        "upstream-top_k_per_row_prefill"
    )
