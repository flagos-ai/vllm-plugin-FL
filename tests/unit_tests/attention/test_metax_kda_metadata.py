# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
import importlib
import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA"
)


def test_current_context_is_used_without_address_cache(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax.patches import kda_metadata as m

    cu = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    indices1 = torch.tensor([[0, 0], [1, 0]], device="cuda")
    indices2 = torch.tensor([[0, 0], [1, 0], [1, 1]], device="cuda")
    ctx = SimpleNamespace(
        attn_metadata={
            "layer": SimpleNamespace(
                prefill_query_start_loc=cu,
                num_prefills=2,
                chunk_indices=indices1,
            )
        }
    )
    monkeypatch.setattr(m, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(m, "get_forward_context", lambda: ctx)

    def forbidden(*args):
        raise AssertionError("Prepared metadata must be consumed")

    wrapped = m._reuse_or_build(forbidden, "chunk_indices")
    assert wrapped(cu, 64) is indices1
    # Reuse the cu buffer address with different boundaries and a new context.
    cu.copy_(torch.tensor([0, 32, 128], device="cuda", dtype=torch.int32))
    ctx.attn_metadata = {
        "layer": SimpleNamespace(
            prefill_query_start_loc=cu,
            num_prefills=2,
            chunk_indices=indices2,
        )
    }
    assert wrapped(cu, 64) is indices2


def test_missing_or_different_metadata_uses_original(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax.patches import kda_metadata as m

    cu = torch.tensor([0, 64], device="cuda", dtype=torch.int32)
    monkeypatch.setattr(m, "is_forward_context_available", lambda: False)
    sentinel = object()
    calls = []

    def original(*args):
        calls.append(args)
        return sentinel

    assert m._reuse_or_build(original, "chunk_offsets")(cu, 64) is sentinel
    assert len(calls) == 1


def test_kda_prefill_outputs_and_fp32_states_are_identical(monkeypatch):
    from vllm.third_party.flash_linear_attention.ops import index

    from vllm_fl.dispatch.backends.vendor.metax.patches import kda_metadata as m

    kernels = importlib.import_module(
        "vllm.models.glm5next.nvidia.ops.third_party.kda.kernels"
    )
    state_module = importlib.import_module(
        "vllm.third_party.flash_linear_attention.ops.chunk_delta_h"
    )
    for module, name in [
        (kernels, "prepare_chunk_indices"),
        (state_module, "prepare_chunk_offsets"),
    ]:
        monkeypatch.setattr(module, name, getattr(module, name))
    cu_cpu = torch.tensor([0, 1024, 2048], dtype=torch.int32)
    cu = cu_cpu.cuda()
    metadata = SimpleNamespace(
        prefill_query_start_loc=cu,
        num_prefills=2,
        chunk_indices=index.prepare_chunk_indices(cu_cpu, 64).cuda(),
        chunk_offsets=index.prepare_chunk_offsets(cu_cpu, 64).cuda(),
    )
    ctx = SimpleNamespace(attn_metadata={"layer": metadata})
    torch.manual_seed(317)
    shape = (1, 2048, 8, 128)
    data = dict(
        q=torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.1,
        k=torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.1,
        v=torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.1,
        raw_g=torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.1,
        beta=torch.rand(1, 2048, 8, device="cuda"),
        A_log=torch.zeros(1, 1, 8, 128, device="cuda"),
        g_bias=torch.zeros(128 * 8, device="cuda"),
        initial_state=torch.randn(2, 8, 128, 128, device="cuda") * 0.01,
    )

    def compute():
        values = {k: v.clone() for k, v in data.items()}
        return tuple(
            x.clone()
            for x in kernels.chunk_kda_with_fused_gate(
                **values,
                cu_seqlens=cu,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                safe_gate=True,
                lower_bound=-5.0,
            )
        )

    gold = compute()
    monkeypatch.setattr(m, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(m, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(
        m,
        "get_effective_config",
        lambda: {"kda_metadata": {"reuse_precomputed_chunks": True}},
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="glm5_next_text")
        )
    )
    assert m.install_kda_metadata_reuse(config)
    actual = compute()
    for a, b in zip(actual, gold):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
