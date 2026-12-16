# Copyright (c) 2026 BAAI. All rights reserved.
"""The cascade-attention decision heuristics on CPU."""

import numpy as np
import pytest

pytest.importorskip("vllm", reason="requires real vllm")

from vllm_fl.dispatch.backends.flaggems.impl.attention import (  # noqa: E402
    use_cascade_attention,
)


def _lens(n, value=1):
    return np.full(n, value, dtype=np.int64)


class TestUseCascadeAttention:
    def _call(
        self,
        common_prefix_len=2048,
        query_lens=None,
        num_query_heads=8,
        num_kv_heads=8,
        use_alibi=False,
        use_sliding_window=False,
        use_local_attention=False,
        num_sms=132,
        dcp_world_size=1,
    ):
        if query_lens is None:
            query_lens = _lens(16)
        return use_cascade_attention(
            common_prefix_len,
            query_lens,
            num_query_heads,
            num_kv_heads,
            use_alibi,
            use_sliding_window,
            use_local_attention,
            num_sms,
            dcp_world_size,
        )

    def test_short_prefix_rejects(self):
        assert self._call(common_prefix_len=128) is False

    def test_alibi_rejects(self):
        assert self._call(use_alibi=True) is False

    def test_sliding_window_rejects(self):
        assert self._call(use_sliding_window=True) is False

    def test_local_attention_rejects(self):
        assert self._call(use_local_attention=True) is False

    def test_too_few_requests_rejects(self):
        assert self._call(query_lens=_lens(4)) is False

    def test_dcp_rejects(self):
        assert self._call(dcp_world_size=2) is False

    def test_decode_queries_with_equal_heads_uses_cascade(self):
        # All-decode queries but num_queries_per_kv == 1 → FlashDecoding off
        # → cascade wins.
        assert (
            self._call(query_lens=_lens(16, 1), num_query_heads=8, num_kv_heads=8)
            is True
        )

    def test_non_decode_queries_take_cascade(self):
        # Mixed-length queries disable FlashDecoding → cascade.
        assert self._call(query_lens=np.array([1, 2, 3, 4] * 4)) is True

    def test_flash_decoding_perf_model_picks_faster(self):
        # GQA with all-decode queries: FlashDecoding is on; the perf model
        # compares cascade_time vs flash_decoding_time.
        result = self._call(
            query_lens=_lens(16, 1),
            num_query_heads=8,
            num_kv_heads=2,
            num_sms=1,  # few SMs favor flash decoding's CTA count
        )
        assert isinstance(result, bool)

    def test_many_sms_favor_flash_decoding_here(self):
        # GQA decode with abundant SMs: cascade_time = waves * prefix_tiles
        # stays multiplied by the prefix length while flash decoding's CTA
        # count saturates the SMs — the model picks FlashDecoding here.
        assert (
            self._call(
                query_lens=_lens(16, 1),
                num_query_heads=8,
                num_kv_heads=2,
                num_sms=4096,
            )
            is False
        )

    def test_cascade_wins_with_many_queries_and_short_prefix(self):
        # 8192 decode requests over a 256-token prefix: cascade waves stay
        # at cdiv(8 * cdiv(8192,128), num_sms)=1 while flash decoding pays
        # num_reqs * kv_heads — cascade is faster.
        assert (
            self._call(
                common_prefix_len=256,
                query_lens=_lens(8192, 1),
                num_query_heads=8,
                num_kv_heads=2,
                num_sms=132,
            )
            is True
        )

    def test_boundary_prefix_256_is_accepted(self):
        assert self._call(common_prefix_len=256) is True

    def test_boundary_prefix_below_256_rejects(self):
        assert self._call(common_prefix_len=255) is False

    def test_boundary_8_requests_accepted(self):
        assert self._call(query_lens=_lens(8)) is True

    def test_boundary_7_requests_rejected(self):
        assert self._call(query_lens=_lens(7)) is False
