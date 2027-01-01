# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Compare MACA's BF16 sparse MLA call against explicit FP32 attention."""

import os
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA")
def test_sparse_mla_dispatch_and_cache_dtypes(monkeypatch):
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla import sparse
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(
        sparse,
        "get_current_vllm_config",
        lambda: SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(qk_rope_head_dim=0)
            )
        ),
    )
    config = AttentionSelectorConfig(
        head_size=512,
        dtype=torch.bfloat16,
        kv_cache_dtype="bfloat16",
        block_size=None,
        use_mla=True,
        use_sparse=True,
    )
    path = PlatformFL.get_attn_backend_cls(None, config, num_heads=8)
    assert path == f"{sparse.__name__}.MacaSparseMLABackend"
    with pytest.raises(NotImplementedError, match="kv_cache_dtype"):
        PlatformFL.get_attn_backend_cls(
            None, config._replace(kv_cache_dtype="fp8_ds_mla"), num_heads=8
        )


@pytest.mark.skipif(os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA")
@pytest.mark.parametrize("padded", [False, True])
def test_sparse_mla_tp_heads_and_valid_lengths(padded):
    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla.sparse import (
        MacaSparseMLAImpl,
    )

    rng = torch.Generator().manual_seed(317)
    q = torch.randn(2, 8, 512, generator=rng, dtype=torch.bfloat16)
    kv = torch.randn(37, 512, generator=rng, dtype=torch.bfloat16)
    indices = torch.full((2, 128), -1, dtype=torch.int32)
    indices[:, :4] = torch.tensor([[20, 4, 7, 9], [19, 3, 23, 14]])
    lengths = torch.tensor([2, 3], dtype=torch.int32)
    scale = 512**-0.5

    expected = []
    for query, row, length in zip(q, indices, lengths):
        keys = kv[row[:length].long()].float()
        scores = (query.float() @ keys.T) * scale
        expected.append(scores.softmax(-1) @ keys)

    impl = object.__new__(MacaSparseMLAImpl)
    impl.softmax_scale = scale
    q_device = q.cuda()
    if padded:
        # The tuple-query path supplies a workspace padded to 64 heads.
        q_device = torch.nn.functional.pad(q_device, (0, 0, 0, 56))
    out, _ = impl._bf16_flash_mla_kernel(
        q_device, kv.cuda(), indices.cuda(), lengths.cuda(), actual_num_heads=8
    )
    torch.testing.assert_close(
        out.float().cpu(), torch.stack(expected), rtol=0.02, atol=0.015
    )


@pytest.mark.skipif(os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA")
def test_sparse_mla_cache_write_preserves_gaps_padding_and_reuse():
    from flaggems_vllm.ops import concat_and_cache_mla

    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla.sparse import (
        MacaSparseMLAImpl,
    )

    impl = object.__new__(MacaSparseMLAImpl)
    impl._fgv_cache_writer = concat_and_cache_mla
    # The 7 trailing rows of each physical page belong to other hybrid groups.
    backing = torch.full((3, 71, 512), -21, device="cuda", dtype=torch.bfloat16)
    cache = backing[:, :64]
    expected = backing.cpu()
    scale = torch.ones((), device="cuda")
    for offset, slots, dtype in (
        (0, [65, -1, 63, 128], torch.int64),
        (7, [128, 64], torch.int32),
    ):
        values = torch.arange(offset, offset + 6).to(torch.bfloat16)
        rows = values[:, None].expand(-1, 512).contiguous()
        impl.do_kv_cache_update(
            rows.cuda(),
            rows[:, :0].cuda().unsqueeze(1),
            cache,
            torch.tensor(slots, dtype=dtype, device="cuda"),
            "bfloat16",
            scale,
        )
        for row, slot in enumerate(slots):
            if slot >= 0:
                expected[slot // 64, slot % 64] = rows[row]
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(os.getenv("GEMS_VENDOR") != "metax", reason="requires MACA")
def test_sparse_cache_writer_replay_reads_new_rows_and_slots():
    from flaggems_vllm.ops import concat_and_cache_mla

    from vllm_fl.dispatch.backends.vendor.metax.impl.attention.mla.sparse import (
        MacaSparseMLAImpl,
    )

    impl = object.__new__(MacaSparseMLAImpl)
    impl._fgv_cache_writer = concat_and_cache_mla
    storage = torch.full((2, 72, 512), -21, device="cuda", dtype=torch.bfloat16)
    page = storage[:, :64]
    rows = torch.ones(3, 512, device="cuda", dtype=torch.bfloat16)
    rope = rows[:, None, :0]
    slots = torch.tensor([0, -1, 64], device="cuda")
    scale = torch.ones((), device="cuda")

    def write():
        impl.do_kv_cache_update(rows, rope, page, slots, "auto", scale)

    write()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write()
    for slot_ids, offset in (([65, 1, -1], 7), ([-1, 63, 65], 20)):
        storage.fill_(-21)
        values = (torch.arange(3) + offset).bfloat16()[:, None].expand(-1, 512)
        rows.copy_(values)
        slots.copy_(torch.tensor(slot_ids))
        graph.replay()
        expected = torch.full_like(storage, -21, device="cpu")
        for i, slot in enumerate(slot_ids):
            if slot >= 0:
                expected[slot // 64, slot % 64] = values[i]
        torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)
