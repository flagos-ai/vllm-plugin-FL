# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU-runnable tests for the Kunlunxin expert routing selectors.

``vllm_fl.dispatch.backends.vendor.kunlunxin.impl.fused_moe.experts_selector``
imports the vendor ``xtorch_ops`` extension at module level; on hosts without
the Kunlunxin runtime that import fails.  Every test therefore installs a
fake ``xtorch_ops`` module through ``monkeypatch.setitem(sys.modules, ...)``
and imports the module under test inside the test body — no collection-time
``sys.modules`` mutation, and teardown leaves nothing behind.

The selection logic under test runs its own PyTorch code end to end.  Only the
vendor ``moe_group_topk`` kernel is replaced, by a deterministic reference
(the best ``topk_group`` groups by per-group maximum, then the top ``topk``
experts among them) that also records its call arguments so each test can
assert exactly what the plugin handed to the kernel.
"""

import importlib
import sys
import types

import pytest
import torch

_MODULE_NAME = (
    "vllm_fl.dispatch.backends.vendor.kunlunxin.impl.fused_moe.experts_selector"
)

# Two token rows over eight experts, softmax-like weights, no ties in any
# selection the tests look at (group 0 = experts 0-3, group 1 = experts 4-7).
_SCORES_2X8 = torch.tensor(
    [
        [0.30, 0.05, 0.25, 0.02, 0.10, 0.08, 0.15, 0.05],
        [0.02, 0.28, 0.04, 0.22, 0.06, 0.10, 0.18, 0.10],
    ]
)
# The per-row top-2 of _SCORES_2X8 restricted to the winning group 0.
_RAW_TOP2 = torch.tensor([[0.30, 0.25], [0.28, 0.22]])
_IDS_TOP2 = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)


def _load_selector(monkeypatch, moe_group_topk=None):
    """Import the module under test with a fake ``xtorch_ops`` installed.

    The vendor extension is unavailable on CPU hosts; the fake module (and
    the vllm_fl graph imported against it) is removed again on teardown by
    ``monkeypatch`` plus the coverage conftest's ``fl_sys_modules`` fixture.
    """
    fake_ops = types.ModuleType("xtorch_ops")
    if moe_group_topk is not None:
        fake_ops.moe_group_topk = moe_group_topk
    monkeypatch.setitem(sys.modules, "xtorch_ops", fake_ops)
    return importlib.import_module(_MODULE_NAME)


def _reference_kernel(recorded):
    """Build a deterministic ``moe_group_topk`` stand-in recording its calls."""

    def moe_group_topk(
        scores_for_choice, n_group, topk_group, topk_weights, topk_ids, aux
    ):
        recorded.append(
            {
                "scores": scores_for_choice,
                "n_group": n_group,
                "topk_group": topk_group,
                "weights_buffer": topk_weights,
                "ids_buffer": topk_ids,
                "aux": aux,
            }
        )
        expert_num = scores_for_choice.shape[-1]
        group_size = expert_num // n_group
        grouped = scores_for_choice.view(-1, n_group, group_size)
        top_groups = grouped.amax(dim=-1).topk(topk_group, dim=-1).indices
        eligible = torch.zeros_like(scores_for_choice, dtype=torch.bool)
        eligible.view(-1, n_group, group_size).scatter_(
            1, top_groups.unsqueeze(-1).expand(-1, -1, group_size), True
        )
        masked = scores_for_choice.masked_fill(~eligible, float("-inf"))
        weights, ids = masked.topk(topk_weights.shape[-1], dim=-1, sorted=False)
        topk_weights.copy_(weights)
        topk_ids.copy_(ids.to(topk_ids.dtype))

    return moe_group_topk


def _sorted_by_index(weights, ids):
    """Reorder each row's (weight, id) pairs by id for order-insensitive checks."""
    order = ids.argsort(dim=-1)
    return weights.gather(-1, order), ids.gather(-1, order)


class TestVllmTopkSoftmax:
    """The ABI-compatibility top-k softmax on plain PyTorch ops."""

    GATING = torch.tensor([[1.0, 2.0, 0.5, 3.0], [0.1, 0.2, 0.3, 0.4]])

    def test_renormalize_false_keeps_plain_softmax_topk(self, monkeypatch):
        """Without renormalize the buffers hold the raw softmax top-2."""
        es = _load_selector(monkeypatch)
        weights_buf = torch.empty(2, 2, dtype=torch.float32)
        ids_buf = torch.empty(2, 2, dtype=torch.int32)
        token_expert_buf = torch.empty(2, 2, dtype=torch.int32)

        ret_weights, ret_ids = es.vllm_topk_softmax(
            weights_buf, ids_buf, token_expert_buf, self.GATING, False
        )

        # The old three-output ABI: the first two outputs are the buffers.
        assert ret_weights is weights_buf
        assert ret_ids is ids_buf
        scores = torch.softmax(self.GATING.float(), dim=-1)
        exp_w, exp_i = torch.topk(scores, k=2, dim=-1)
        got_w, got_i = _sorted_by_index(weights_buf, ids_buf)
        want_w, want_i = _sorted_by_index(exp_w, exp_i)
        torch.testing.assert_close(got_w, want_w)
        torch.testing.assert_close(got_i, want_i.to(torch.int32))
        # No renormalization: the rows carry the raw top-2 mass, not one.
        torch.testing.assert_close(weights_buf.sum(-1), exp_w.sum(-1))
        torch.testing.assert_close(
            token_expert_buf,
            torch.tensor([[0, 0], [1, 1]], dtype=torch.int32),
        )

    def test_renormalize_true_normalizes_rows(self, monkeypatch):
        """renormalize=True divides each row's weights by their sum."""
        es = _load_selector(monkeypatch)
        weights_buf = torch.empty(2, 2, dtype=torch.float32)
        ids_buf = torch.empty(2, 2, dtype=torch.int32)
        token_expert_buf = torch.empty(2, 2, dtype=torch.int32)

        es.vllm_topk_softmax(weights_buf, ids_buf, token_expert_buf, self.GATING, True)

        scores = torch.softmax(self.GATING.float(), dim=-1)
        exp_w, _exp_i = torch.topk(scores, k=2, dim=-1)
        exp_wn = exp_w / exp_w.sum(-1, keepdim=True)
        got_w, _got_i = _sorted_by_index(weights_buf, ids_buf)
        want_w, _want_i = _sorted_by_index(exp_wn, _exp_i)
        torch.testing.assert_close(got_w, want_w)
        torch.testing.assert_close(weights_buf.sum(-1), torch.ones(2))
        torch.testing.assert_close(
            token_expert_buf,
            torch.tensor([[0, 0], [1, 1]], dtype=torch.int32),
        )

    def test_outputs_follow_buffer_dtypes_and_fp32_compute(self, monkeypatch):
        """Buffers drive the output dtypes; FP64 gating is computed in FP32."""
        es = _load_selector(monkeypatch)
        weights_buf = torch.empty(2, 2, dtype=torch.float32)
        ids_buf = torch.empty(2, 2, dtype=torch.int64)
        token_expert_buf = torch.empty(2, 2, dtype=torch.int64)
        gating = self.GATING.double()

        es.vllm_topk_softmax(weights_buf, ids_buf, token_expert_buf, gating, False)

        assert ids_buf.dtype == torch.int64
        assert token_expert_buf.dtype == torch.int64
        assert weights_buf.dtype == torch.float32
        scores = torch.softmax(gating.float(), dim=-1)
        exp_w, exp_i = torch.topk(scores, k=2, dim=-1)
        got_w, got_i = _sorted_by_index(weights_buf, ids_buf)
        want_w, want_i = _sorted_by_index(exp_w, exp_i)
        torch.testing.assert_close(got_w, want_w)
        torch.testing.assert_close(got_i, want_i)
        torch.testing.assert_close(
            token_expert_buf,
            torch.tensor([[0, 0], [1, 1]], dtype=torch.int64),
        )


class TestFusedTopk:
    """The fused_topk allocation wrapper around vllm_topk_softmax."""

    GATING = torch.tensor(
        [[1.0, 2.0, 0.5, 3.0], [0.1, 0.2, 0.3, 0.4], [4.0, 3.0, 2.0, 1.0]]
    )

    def test_allocates_buffers_and_routes_through_topk_softmax(self, monkeypatch):
        """Three outputs: FP32 weights, int32 ids, token-expert row ids."""
        es = _load_selector(monkeypatch)
        hidden = torch.zeros(3, 8)

        topk_weights, topk_ids, token_expert = es.fused_topk(
            hidden, self.GATING, topk=2, renormalize=True
        )

        assert topk_weights.shape == (3, 2)
        assert topk_weights.dtype == torch.float32
        assert topk_ids.dtype == torch.int32
        assert token_expert.dtype == torch.int32
        torch.testing.assert_close(
            token_expert,
            torch.arange(3, dtype=torch.int32)[:, None].expand(3, 2),
        )
        scores = torch.softmax(self.GATING.float(), dim=-1)
        exp_w, exp_i = torch.topk(scores, k=2, dim=-1)
        exp_wn = exp_w / exp_w.sum(-1, keepdim=True)
        got_w, got_i = _sorted_by_index(topk_weights, topk_ids)
        want_w, want_i = _sorted_by_index(exp_wn, exp_i)
        torch.testing.assert_close(got_w, want_w)
        torch.testing.assert_close(got_i, want_i.to(torch.int32))
        torch.testing.assert_close(topk_weights.sum(-1), torch.ones(3))

    def test_indices_type_overrides_ids_dtype(self, monkeypatch):
        """An explicit indices_type replaces the default int32 ids."""
        es = _load_selector(monkeypatch)
        topk_weights, topk_ids, _token_expert = es.fused_topk(
            torch.zeros(3, 8),
            self.GATING,
            topk=2,
            renormalize=False,
            indices_type=torch.int64,
        )
        assert topk_ids.dtype == torch.int64
        assert topk_weights.dtype == torch.float32

    def test_token_count_mismatch_raises(self, monkeypatch):
        """A hidden/gating token-count mismatch fails the entry assertion."""
        es = _load_selector(monkeypatch)
        with pytest.raises(AssertionError, match="Number of tokens mismatch"):
            es.fused_topk(torch.zeros(3, 8), self.GATING[:2], topk=2, renormalize=True)


class TestFusedTopkBias:
    """The bias-corrected top-k selection."""

    GATING = torch.tensor([[1.0, 2.0, 0.5, 3.0], [0.1, 0.2, 0.3, 0.4]])
    BIAS = torch.tensor([5.0, 0.0, 0.0, 0.0])

    def _oracle(self):
        """Softmax scores and the top-2 the biased scores select."""
        scores = torch.softmax(self.GATING, dim=-1)
        scores_for_choice = scores + self.BIAS.unsqueeze(0)
        ids = torch.topk(scores_for_choice, k=2, dim=-1, sorted=False)[1]
        return scores, ids

    def test_bias_drives_selection_and_weights_come_from_raw_scores(self, monkeypatch):
        """Selection uses scores+bias; weights gather the raw scores."""
        es = _load_selector(monkeypatch)
        weights, ids = es.fused_topk_bias(
            torch.zeros(2, 3), self.GATING, self.BIAS, topk=2, renormalize=False
        )
        assert weights.dtype == torch.float32
        assert ids.dtype == torch.int32
        scores, exp_ids = self._oracle()
        exp_w = scores.gather(1, exp_ids)
        got_w, got_i = _sorted_by_index(weights, ids)
        want_w, want_i = _sorted_by_index(exp_w, exp_ids)
        torch.testing.assert_close(got_w, want_w)
        torch.testing.assert_close(got_i, want_i.to(torch.int32))
        # The bias really drove the selection: expert 0 wins both rows even
        # though the raw top-2 of neither row contains it.
        assert (ids == 0).any(dim=-1).all()

    def test_renormalize_true_normalizes_rows(self, monkeypatch):
        """renormalize=True divides the gathered weights by their row sums."""
        es = _load_selector(monkeypatch)
        weights, _ids = es.fused_topk_bias(
            torch.zeros(2, 3), self.GATING, self.BIAS, topk=2, renormalize=True
        )
        scores, exp_ids = self._oracle()
        exp_w = scores.gather(1, exp_ids)
        exp_wn = exp_w / exp_w.sum(-1, keepdim=True)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2))
        torch.testing.assert_close(_sorted_by_index(weights, _ids)[0], exp_wn)


class TestGroupedTopk:
    """The grouped top-k dispatching into the vendor moe_group_topk kernel."""

    def test_without_bias_kernel_sees_raw_scores(self, monkeypatch):
        """No bias: the kernel is handed the scores object unchanged."""
        recorded = []
        es = _load_selector(monkeypatch, _reference_kernel(recorded))
        scores = _SCORES_2X8.clone()

        weights, ids = es.grouped_topk(scores, 2, 1, 2, True, 1.0, None, scoring_func=0)

        assert len(recorded) == 1
        assert recorded[0]["scores"] is scores
        assert recorded[0]["n_group"] == 2
        assert recorded[0]["topk_group"] == 1
        assert recorded[0]["aux"] is None
        assert weights.dtype == torch.float32
        assert ids.dtype == torch.int32
        got_w, got_i = _sorted_by_index(weights, ids)
        torch.testing.assert_close(got_i, _IDS_TOP2)
        exp_w = _RAW_TOP2 / _RAW_TOP2.sum(-1, keepdim=True)
        torch.testing.assert_close(got_w, exp_w)

    def test_bias_used_for_selection_and_raw_gather(self, monkeypatch):
        """With a bias the kernel sees scores+bias, weights gather raw scores."""
        recorded = []
        es = _load_selector(monkeypatch, _reference_kernel(recorded))
        scores = _SCORES_2X8.clone()
        bias = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0])

        weights, ids = es.grouped_topk(
            scores, 2, 1, 2, False, 1.0, bias, scoring_func=0
        )

        assert recorded[0]["scores"] is not scores
        torch.testing.assert_close(recorded[0]["scores"], scores + bias.unsqueeze(0))
        got_w, got_i = _sorted_by_index(weights, ids)
        # Biased scores pick {0, 2} / {0, 1}; weights come from the raw scores.
        torch.testing.assert_close(
            got_i, torch.tensor([[0, 2], [0, 1]], dtype=torch.int32)
        )
        torch.testing.assert_close(got_w, torch.tensor([[0.30, 0.25], [0.02, 0.28]]))

    def test_empty_bias_is_treated_as_absent(self, monkeypatch):
        """A zero-element bias skips both the bias add and the gather."""
        recorded = []
        es = _load_selector(monkeypatch, _reference_kernel(recorded))
        scores = _SCORES_2X8.clone()
        bias = torch.zeros(0, dtype=torch.float32)

        weights, ids = es.grouped_topk(
            scores, 2, 1, 2, False, 1.0, bias, scoring_func=0
        )

        assert recorded[0]["scores"] is scores
        got_w, got_i = _sorted_by_index(weights, ids)
        torch.testing.assert_close(got_i, _IDS_TOP2)
        # No gather ran: the weights are exactly what the kernel wrote.
        torch.testing.assert_close(got_w, _RAW_TOP2)

    def test_sigmoid_scoring_func_preprocesses_scores(self, monkeypatch):
        """scoring_func=1 applies sigmoid before the bias add."""
        recorded = []
        es = _load_selector(monkeypatch, _reference_kernel(recorded))
        logits = torch.tensor([[2.0, 0.5, -1.0, 0.0, 1.0, 0.25, -0.5, 0.75]])
        bias = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

        weights, ids = es.grouped_topk(
            logits, 2, 1, 2, False, 1.0, bias, scoring_func=1
        )

        torch.testing.assert_close(
            recorded[0]["scores"], torch.sigmoid(logits) + bias.unsqueeze(0)
        )
        got_w, got_i = _sorted_by_index(weights, ids)
        torch.testing.assert_close(got_i, torch.tensor([[4, 7]], dtype=torch.int32))
        exp_w = torch.sigmoid(logits).gather(
            1, torch.tensor([[4, 7]], dtype=torch.int32)
        )
        torch.testing.assert_close(got_w, exp_w)

    def test_non_float32_bias_raises(self, monkeypatch):
        """A non-FP32 bias fails the dtype assertion before the kernel."""
        es = _load_selector(monkeypatch)
        bias = torch.ones(8, dtype=torch.float64)
        with pytest.raises(AssertionError):
            es.grouped_topk(
                _SCORES_2X8.clone(), 2, 1, 2, False, 1.0, bias, scoring_func=0
            )

    def test_routed_scaling_factor_multiplies_weights(self, monkeypatch):
        """A scaling factor other than one multiplies the final weights."""
        recorded = []
        es = _load_selector(monkeypatch, _reference_kernel(recorded))

        weights, ids = es.grouped_topk(
            _SCORES_2X8.clone(), 2, 1, 2, False, 2.5, None, scoring_func=0
        )

        got_w, got_i = _sorted_by_index(weights, ids)
        torch.testing.assert_close(got_i, _IDS_TOP2)
        torch.testing.assert_close(got_w, _RAW_TOP2 * 2.5)
