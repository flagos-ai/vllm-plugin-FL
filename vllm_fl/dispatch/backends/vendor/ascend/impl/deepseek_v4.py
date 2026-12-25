# SPDX-License-Identifier: Apache-2.0
"""Ascend adapters for the DeepSeek V4 INT8 lightning indexer."""

import torch


def available():
    import flag_gems
    import torch_npu

    return (
        callable(getattr(flag_gems, "hadamard_transform", None))
        and callable(getattr(torch_npu, "npu_dynamic_quant", None))
        and callable(getattr(torch_npu, "npu_quant_lightning_indexer", None))
    )


def _quantize(x):
    import flag_gems
    import torch_npu

    rotated = flag_gems.hadamard_transform(x.contiguous(), scale=x.size(-1) ** -0.5)
    return torch_npu.npu_dynamic_quant(rotated, dst_type=torch.int8)


def pack_index_key(key):
    """Reuse each 132-byte index row for 128 INT8 values and one FP32 scale."""
    codes, scales = _quantize(key)
    return torch.cat((codes.view(torch.uint8), scales[:, None].view(torch.uint8)), -1)


def index_topk(query, pages, weights, lengths, table, topk):
    """Each query is a separate sequence with its own causal C4 key length."""
    import torch_npu

    if pages.dtype != torch.uint8 or pages.shape[1:] != (64, 132):
        raise ValueError("DeepSeek V4 indexer expects 64 packed rows per page")
    codes, scales = _quantize(query)
    key = pages[..., :128].contiguous().view(torch.int8).unsqueeze(2)
    key_scale = pages[..., 128:].contiguous().view(torch.float32)
    return torch_npu.npu_quant_lightning_indexer(
        codes,
        key,
        weights.half(),
        scales.half(),
        key_scale.half(),
        0,
        0,
        actual_seq_lengths_query=torch.arange(
            1, query.size(0) + 1, device=query.device, dtype=torch.int32
        ),
        actual_seq_lengths_key=lengths,
        block_table=table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=topk,
        sparse_mode=3,
    ).view(query.size(0), topk)
