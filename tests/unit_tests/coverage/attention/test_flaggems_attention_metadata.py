# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for FlagGems attention used by the NVIDIA plugin."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.utils.device_utils import get_backend

pytestmark = pytest.mark.skipif(
    get_backend() != "nvidia", reason="NVIDIA FlagGems attention integration"
)


@pytest.fixture(scope="module")
def attention():
    from vllm_fl.dispatch.backends.flaggems.impl import attention

    return attention


@pytest.fixture
def batch(monkeypatch):
    from vllm.distributed import parallel_state
    from vllm.v1.attention.backend import CommonAttentionMetadata

    monkeypatch.setattr(parallel_state, "_DCP", None)
    query_start = torch.tensor([0, 2, 5], dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=query_start,
        query_start_loc_cpu=query_start,
        seq_lens=torch.tensor([19, 23], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=5,
        max_query_len=3,
        max_seq_len=23,
        block_table_tensor=torch.tensor([[2, 7], [2, 6]], dtype=torch.int32),
        slot_mapping=torch.tensor([113, 114, 100, 101, 102], dtype=torch.int64),
    )


def _builder(attention):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 4,
            get_num_kv_heads=lambda _: 2,
            get_head_size=lambda: 8,
        ),
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=4),
        cache_config=SimpleNamespace(),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE, max_cudagraph_capture_size=0
        ),
    )
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.float16
    )
    return attention.AttentionFLMetadataBuilder(
        spec, ["attn"], config, torch.device("cpu")
    )


@pytest.mark.parametrize("prefix_len", [0, 16])
def test_build_metadata_preserves_batch_and_splits_shared_prefix(
    attention, batch, prefix_len
):
    metadata = _builder(attention).build(prefix_len, batch)

    assert metadata.num_actual_tokens == 5
    assert metadata.max_query_len == 3
    assert metadata.max_seq_len == 23
    assert metadata.query_start_loc is batch.query_start_loc
    assert metadata.seq_lens is batch.seq_lens
    assert metadata.block_table is batch.block_table_tensor
    assert metadata.slot_mapping is batch.slot_mapping
    assert metadata.causal
    assert metadata.common_prefix_len == prefix_len
    assert metadata.use_cascade is bool(prefix_len)
    assert metadata.dcp_context_kv_lens is None
    if prefix_len:
        torch.testing.assert_close(
            metadata.cu_prefix_query_lens, torch.tensor([0, 5], dtype=torch.int32)
        )
        torch.testing.assert_close(
            metadata.prefix_kv_lens, torch.tensor([16], dtype=torch.int32)
        )
        torch.testing.assert_close(
            metadata.suffix_kv_lens, torch.tensor([3, 7], dtype=torch.int32)
        )
    else:
        assert metadata.cu_prefix_query_lens is None
        assert metadata.prefix_kv_lens is None
        assert metadata.suffix_kv_lens is None


@pytest.mark.parametrize(("rank", "expected"), [(0, [9, 12]), (1, [8, 8])])
def test_build_dcp_metadata_shards_context_without_query_tokens(
    attention, batch, monkeypatch, rank, expected
):
    from vllm.distributed import parallel_state

    # The CPU case needs rank metadata but no distributed process group.
    monkeypatch.setattr(
        parallel_state,
        "get_dcp_group",
        lambda: SimpleNamespace(world_size=2, rank_in_group=rank),
    )
    metadata = _builder(attention).build(0, batch)

    # Contexts are 17 and 20 tokens, interleaved across ranks in blocks of 4.
    torch.testing.assert_close(
        metadata.dcp_context_kv_lens, torch.tensor(expected, dtype=torch.int32)
    )
    assert metadata.max_dcp_context_kv_len == 12
    assert metadata.block_table is batch.block_table_tensor
    assert not metadata.use_cascade


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, True, id="shared-prefill"),
        pytest.param({"common_prefix_len": 255}, False, id="short-prefix"),
        pytest.param({"query_lens": [2] * 7}, False, id="small-batch"),
        pytest.param({"use_alibi": True}, False, id="alibi"),
        pytest.param({"use_sliding_window": True}, False, id="sliding-window"),
        pytest.param({"use_local_attention": True}, False, id="local-attention"),
        pytest.param({"dcp_world_size": 2}, False, id="dcp"),
        pytest.param({"query_lens": [1] * 8}, True, id="decode-bandwidth-limited"),
        pytest.param(
            {"query_lens": [1] * 8, "num_sms": 80}, False, id="decode-enough-sms"
        ),
    ],
)
def test_cascade_policy_respects_supported_modes_and_decode_cost(
    attention, overrides, expected
):
    config = {
        "common_prefix_len": 256,
        "query_lens": [2] * 8,
        "num_query_heads": 8,
        "num_kv_heads": 2,
        "use_alibi": False,
        "use_sliding_window": False,
        "use_local_attention": False,
        "num_sms": 8,
        "dcp_world_size": 1,
    }
    config.update(overrides)
    config["query_lens"] = np.asarray(config["query_lens"], dtype=np.int32)

    assert bool(attention.use_cascade_attention(**config)) is expected


def _impl(attention, attn_type):
    return attention.AttentionFLImpl(
        num_heads=4,
        head_size=8,
        scale=8**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        attn_type=attn_type,
    )


@pytest.mark.parametrize("attn_type", ["ENCODER", "ENCODER_ONLY"])
def test_encoder_forward_dispatches_bidirectional_attention_and_preserves_padding(
    attention, batch, monkeypatch, attn_type
):
    impl = _impl(attention, getattr(attention.AttentionType, attn_type))
    query = torch.zeros(6, 4, 8)
    key = torch.zeros(6, 2, 8)
    value = torch.arange(6, dtype=torch.float32)[:, None, None].expand(6, 2, 8)
    output = torch.full_like(query, -9)
    layer = SimpleNamespace(
        _q_scale=torch.tensor(1), _k_scale=torch.tensor(2), _v_scale=torch.tensor(3)
    )
    metadata = _builder(attention).build(0, batch)
    calls = []

    def cpu_flash_attention(**kwargs):
        # The fused kernel requires a device. With zero Q/K, its CPU oracle
        # reduces to the mean of V per request, broadcast to all query heads.
        calls.append(kwargs)
        starts = kwargs["cu_seqlens_k"].tolist()
        for start, end in zip(starts[:-1], starts[1:], strict=True):
            means = kwargs["v"][start:end].mean(dim=0).repeat_interleave(2, dim=0)
            kwargs["out"][start:end].copy_(means)

    monkeypatch.setattr(attention, "flash_attn_varlen_func", cpu_flash_attention)

    result = impl.forward(layer, query, key, value, torch.empty(0), metadata, output)

    assert result.shape == (5, 4, 8)
    assert result.data_ptr() == output.data_ptr()
    torch.testing.assert_close(output[:2], torch.full_like(output[:2], 0.5))
    torch.testing.assert_close(output[2:5], torch.full_like(output[2:5], 3.0))
    torch.testing.assert_close(output[5:], torch.full_like(output[5:], -9))
    (call,) = calls
    assert call["causal"] is False
    assert call["q"].shape[0] == call["k"].shape[0] == call["v"].shape[0] == 5
    assert call["cu_seqlens_q"] is call["cu_seqlens_k"] is batch.query_start_loc
    assert call["max_seqlen_q"] == call["max_seqlen_k"] == 3
    for name, scale in [("q_descale", 1), ("k_descale", 2), ("v_descale", 3)]:
        torch.testing.assert_close(call[name], torch.full((2, 2), scale))


def test_profiling_forward_zeroes_the_supplied_output(attention):
    impl = _impl(attention, attention.AttentionType.DECODER)
    query = torch.ones(1, 4, 8)
    output = torch.full_like(query, 9)

    result = impl.forward(
        torch.nn.Identity(),
        query,
        torch.empty(0),
        torch.empty(0),
        torch.empty(0),
        None,
        output,
    )

    assert result is output
    torch.testing.assert_close(output, torch.zeros_like(output))


@pytest.mark.parametrize("scale_name", ["output_scale", "output_block_scale"])
def test_forward_rejects_unsupported_fused_output_quantization(attention, scale_name):
    impl = _impl(attention, attention.AttentionType.DECODER)
    query = torch.ones(1, 4, 8)
    output = torch.full_like(query, 9)

    with pytest.raises(NotImplementedError, match="fused output quantization"):
        impl.forward(
            torch.nn.Identity(),
            query,
            torch.empty(0),
            torch.empty(0),
            torch.empty(0),
            None,
            output,
            **{scale_name: torch.ones(())},
        )

    torch.testing.assert_close(output, torch.full_like(output, 9))
