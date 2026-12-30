# Copyright (c) 2026 BAAI. All rights reserved.
"""Reference-backend MoE router numerics and io_common rank resolution."""

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

import vllm_fl.dispatch.io_common as io_common  # noqa: E402
from vllm_fl.dispatch.backends.reference.reference import (  # noqa: E402
    ReferenceBackend,
)


def _oracle_topk(gating, topk, renormalize):
    scores = torch.softmax(gating.float(), dim=-1)
    weights, indices = torch.topk(scores, topk, dim=-1)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, indices


class TestReferenceTopkSoftmax:
    def _tensors(self, tokens=6, experts=8, topk=3, dtype=torch.float32):
        g = torch.randn(tokens, experts, dtype=dtype)
        tw = torch.zeros(tokens, topk, dtype=dtype)
        ti = torch.zeros(tokens, topk, dtype=torch.int32)
        te = torch.zeros(tokens, topk, dtype=torch.int64)
        return g, tw, ti, te

    def _call(self, g, tw, ti, te, renormalize=False):
        backend = ReferenceBackend()
        return backend.topk_softmax(tw, ti, te, g, renormalize=renormalize)

    @pytest.mark.parametrize("renormalize", [False, True])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_matches_oracle(self, renormalize, dtype):
        g, tw, ti, te = self._tensors(dtype=dtype)
        self._call(g, tw, ti, te, renormalize=renormalize)
        w, i = _oracle_topk(g, tw.size(-1), renormalize)
        torch.testing.assert_close(tw, w.to(dtype), rtol=1e-2, atol=1e-2)
        assert torch.equal(ti.long(), i)

    def test_expert_index_layout_is_kernel_order(self):
        g, tw, ti, te = self._tensors(tokens=4, topk=2)
        self._call(g, tw, ti, te)
        num_tokens = g.size(0)
        topk = tw.size(-1)
        # k_idx * num_tokens + token_idx (upstream topkGating order)
        token_idx = torch.arange(num_tokens).view(-1, 1)
        k_idx = torch.arange(topk).view(1, -1)
        expected = (k_idx * num_tokens + token_idx).reshape(-1)
        assert torch.equal(te.view(-1), expected)

    def test_inplace_output_semantics(self):
        g, tw, ti, te = self._tensors()
        ret_w, ret_i = self._call(g, tw, ti, te)
        assert ret_w is tw
        assert ret_i is ti


class TestIoCommonRank:
    def setup_method(self):
        io_common._rank = None

    def teardown_method(self):
        io_common._rank = None

    def test_env_rank(self, monkeypatch):
        monkeypatch.setenv("RANK", "3")
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        assert io_common.get_rank() == 3

    def test_local_rank_fallback(self, monkeypatch):
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.setenv("LOCAL_RANK", "1")
        assert io_common.get_rank() == 1

    def test_default_rank_zero(self, monkeypatch):
        monkeypatch.delenv("RANK", raising=False)
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        assert io_common.get_rank() == 0

    def test_invalid_env_ignored(self, monkeypatch):
        monkeypatch.setenv("RANK", "not-a-number")
        monkeypatch.delenv("LOCAL_RANK", raising=False)
        assert io_common.get_rank() == 0
