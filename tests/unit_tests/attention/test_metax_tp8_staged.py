# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""TP8 routing and changed-input graph replay with locked native scratch."""

import os
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA"
)


def _config(model_type="glm5_next_text", tp=8, pp=1, dcp=1, pcp=1, ubatch=False):
    return NS(
        model_config=NS(
            hf_text_config=NS(
                model_type=model_type,
                num_attention_heads=64,
                kv_lora_rank=512,
                qk_rope_head_dim=0,
            )
        ),
        parallel_config=NS(
            tensor_parallel_size=tp,
            pipeline_parallel_size=pp,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
            use_ubatching=ubatch,
        ),
    )


def test_target_draft_and_other_model_scope():
    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla import sparse

    for name in ("glm5_next", "glm5_next_text", "glm5_next_mtp"):
        assert sparse._tp8_staged_scope(_config(name), 8, "auto")
    for cfg in (
        _config("deepseek_v3"),
        _config(tp=4),
        _config(pp=2),
        _config(dcp=2),
        _config(pcp=2),
        _config(ubatch=True),
    ):
        assert not sparse._tp8_staged_scope(cfg, 8, "auto")
    assert not sparse._tp8_staged_scope(_config(), 16, "auto")
    assert not sparse._tp8_staged_scope(_config(), 8, "fp8_ds_mla")


@pytest.mark.parametrize("skip,rope", [(True, 0), (False, 0), (True, 64)])
def test_nope_query_alias_uses_native_tensor_interface(monkeypatch, skip, rope):
    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla import sparse

    impl = object.__new__(sparse.MacaSparseMLAImpl)
    impl._tp8_skip_query_copy = skip
    q = torch.empty(64, 8, 512, device="cuda", dtype=torch.bfloat16)
    pe = torch.empty(64, 8, rope, device="cuda", dtype=torch.bfloat16)
    inputs = (q, pe)
    seen = []

    def native(self, query, *args):
        seen.append(query)
        return query, None

    monkeypatch.setattr(sparse.FlashMLASparseImpl, "forward_mqa", native)
    impl.forward_mqa(inputs, None, None, None)
    assert seen[0] is (q if skip and rope == 0 else inputs)


@pytest.mark.parametrize("mode", [None, "staged", "sdk", "invalid"])
def test_explicit_policy(monkeypatch, mode):
    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla import sparse

    cfg = {} if mode is None else {"sparse_mla": {"tp8_head_padding": mode}}
    monkeypatch.setattr(sparse, "get_effective_config", lambda: cfg)
    if mode == "invalid":
        with pytest.raises(ValueError, match="staged or sdk"):
            sparse._tp8_staged_mode()
    else:
        assert sparse._tp8_staged_mode() == (mode or "sdk")


def _oracle(q, kv, indices, lengths):
    outputs, stats = [], []
    for row in range(q.shape[0]):
        ids = indices[row, : int(lengths[row])].cpu().long()
        ids = ids[(ids >= 0) & (ids < kv.shape[0])]
        if ids.numel() == 0:
            outputs.append(torch.zeros(8, 512))
            stats.append(torch.full((8,), float("inf")))
        else:
            keys = kv[ids.to(kv.device)].float().cpu().double()
            scores = q[row].float().cpu().double() @ keys.T * 0.0625
            outputs.append((scores.softmax(-1) @ keys).float())
            stats.append(scores.logsumexp(-1).float())
    return torch.stack(outputs).bfloat16(), torch.stack(stats)


@pytest.mark.parametrize("tokens", [1, 64, 128, 257])
@pytest.mark.parametrize(
    "padded,head_major", [(False, False), (True, False), (False, True)]
)
def test_locked_workspace_changed_graph(monkeypatch, tokens, padded, head_major):
    from flash_mla import flash_mla_interface

    from vllm.v1.worker.workspace import WorkspaceManager

    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla import sparse

    def forbidden_sdk(*args, **kwargs):
        raise AssertionError("Qualified path must not call SDK")

    monkeypatch.setattr(flash_mla_interface, "flash_mla_sparse_fwd", forbidden_sdk)
    impl = object.__new__(sparse.MacaSparseMLAImpl)
    impl.softmax_scale = 0.0625
    impl._tp8_staged_enabled = True
    impl._staged = sparse.resolve_op("staged_sparse_mla_fwd")
    impl._tp8_max_tokens = 512
    impl._tp8_workspace_start = 1
    impl.workspace_specs = [
        ((512, 64, 512), torch.bfloat16),
        ((512, 8, 2176), torch.float32),
        ((512, 8, 2176), torch.bfloat16),
        ((512, 8), torch.float32),
        ((1024, 8, 512), torch.float32),
    ]
    manager = WorkspaceManager(torch.device("cuda"))
    buffers = manager.get_simultaneous(*impl.workspace_specs)
    manager.lock()
    monkeypatch.setattr(sparse, "current_workspace_manager", lambda: manager)
    # Input deliberately aliases the native first (64-head) workspace view.
    padded_q = buffers[0][:tokens]
    padded_q.fill_(torch.nan)
    padded_q[:, :8].copy_(torch.randn(tokens, 8, 512, device="cuda").bfloat16() * 0.2)
    q = padded_q if padded else padded_q[:, :8]
    if head_major:
        # Actual GLM NoPE projection returns [H,T,D] transposed to [T,H,D].
        q = (torch.randn(8, tokens, 512, device="cuda").bfloat16() * 0.2).transpose(
            0, 1
        )
    kv = torch.randn(97, 512, device="cuda").bfloat16() * 0.2
    indices = torch.full((tokens, 2176), -1, device="cuda", dtype=torch.int32)
    indices[:, :73] = torch.arange(73, device="cuda", dtype=torch.int32)
    lengths = torch.full((tokens,), 73, device="cuda", dtype=torch.int32)
    out_storage = torch.full_like(padded_q, 777.0)
    out_buffer = None if tokens == 64 else out_storage if padded else out_storage[:, :8]

    def run():
        return impl._bf16_flash_mla_kernel(
            q, kv, indices, lengths, actual_num_heads=8, out=out_buffer
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for offset in (3, 11):
        q[:, :8].copy_(torch.randn_like(q[:, :8]) * 0.2)
        kv.copy_(torch.randn_like(kv) * 0.2)
        indices[:, :73] = (torch.arange(73, device="cuda") + offset) % 97
        lengths.fill_(65 - offset)
        lengths[0] = 0
        expected = _oracle(q[:, :8], kv, indices, lengths)
        for item in result:
            item.fill_(torch.nan)
        graph.replay()
        for n, (actual, reference) in enumerate(zip(result, expected)):
            torch.testing.assert_close(
                actual.cpu(),
                reference,
                rtol=0.025 if n == 0 else 1e-5,
                atol=0.001 if n == 0 else 1e-5,
            )
        assert torch.all(out_storage[:, 8:] == 777.0)
    assert manager.is_locked()
    assert all(
        a.data_ptr() == b.data_ptr()
        for a, b in zip(buffers, manager.get_simultaneous(*impl.workspace_specs))
    )
    error = (
        "Invalid TP8 sparse MLA output buffer"
        if head_major and tokens > 1
        else "must not alias"
    )
    with pytest.raises(ValueError, match=error):
        impl._bf16_flash_mla_kernel(q, kv, indices, lengths, actual_num_heads=8, out=q)

    def fail_after_write(*args):
        args[5].fill_(19.0)
        raise RuntimeError("staged execution failed")

    monkeypatch.setattr(impl, "_staged", fail_after_write)
    with pytest.raises(RuntimeError, match="staged execution failed"):
        impl._bf16_flash_mla_kernel(
            q, kv, indices, lengths, actual_num_heads=8, out=out_storage
        )
    assert torch.all(out_storage[:, :8] == 19.0)
