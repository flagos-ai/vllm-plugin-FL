# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: streaming/hybrid model-runner paths.

``_update_streaming_request``, ``_init_mrope_positions`` and
``_update_states_after_model_execute`` continue the method-body
extraction series over a real InputBatch. Assertions land on the real
mutated request states and batch indices.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

from tests.unit_tests.coverage.worker.test_model_runner_stage4 import _method
from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
    _req,
    _update_runner,
)

_PP_PATCH = {"get_pp_group": lambda: NS(is_last_rank=True)}


class TestUpdateStreamingRequestStage4:
    """The real _update_streaming_request body over a real InputBatch."""

    def test_streaming_request_state_refreshed_and_cleared(self):
        fn = _method("ModelRunnerFL", "_update_streaming_request")
        runner = _update_runner()
        req = _req("r1")
        req.output_token_ids.extend([7, 8])
        runner.requests["r1"] = req
        runner.input_batch.add_request(req)

        registered = []
        runner.late_interaction_runner.register_request = lambda rid, params: (
            registered.append(rid)
        )
        new_data = NS(
            req_id="r1",
            prompt_token_ids=[1, 2, 3, 4],
            mm_features=None,
            prompt_embeds=None,
            sampling_params=req.sampling_params,
            pooling_params=None,
            block_ids=([0, 5],),
            num_computed_tokens=4,
        )
        result = fn(runner, "r1", new_data)

        assert result is req
        # removed from the persistent batch for re-addition
        assert "r1" not in runner.input_batch.req_id_to_index
        # state fields refreshed from the streaming payload
        assert req.prompt_token_ids == [1, 2, 3, 4]
        assert req.num_computed_tokens == 4
        assert req.block_ids == ([0, 5],)
        # previous outputs cleared — they are now prompt context
        assert req.output_token_ids == []
        assert registered == ["r1"]

    def test_streaming_mrope_reinitializes_positions(self):
        fn = _method("ModelRunnerFL", "_update_streaming_request")
        runner = _update_runner(uses_mrope=True)
        req = _req("r1")
        runner.requests["r1"] = req
        runner.input_batch.add_request(req)

        positions = []
        runner._init_mrope_positions = lambda rs: positions.append(rs.req_id)
        new_data = NS(
            req_id="r1",
            prompt_token_ids=[1, 2],
            mm_features=None,
            prompt_embeds=None,
            sampling_params=req.sampling_params,
            pooling_params=None,
            block_ids=([0],),
            num_computed_tokens=2,
        )
        fn(runner, "r1", new_data)
        assert positions == ["r1"]


class TestInitMropePositionsStage4:
    """The real _init_mrope_positions body with a mrope-capable model."""

    def _mrope_runner(self):
        model = NS(get_mrope_input_positions=lambda tokens, features: ("POS", "DELTA"))
        runner = _update_runner(uses_mrope=True)
        runner.get_model = lambda: model
        return runner

    def test_positions_from_token_ids(self):
        fn = _method(
            "ModelRunnerFL",
            "_init_mrope_positions",
            patches={"supports_mrope": lambda model: True},
        )
        runner = self._mrope_runner()
        req = _req("r1")
        req.mm_features = []
        seen = {}

        def fake_positions(tokens, features):
            seen["tokens"] = tokens
            seen["features"] = features
            return ("POS", "DELTA")

        runner.get_model = lambda: NS(get_mrope_input_positions=fake_positions)
        fn(runner, req)
        assert req.mrope_positions == "POS"
        assert req.mrope_position_delta == "DELTA"
        assert seen["tokens"] == [1, 2, 3]
        assert seen["features"] == []

    def test_positions_from_prompt_embeds_length(self):
        fn = _method(
            "ModelRunnerFL",
            "_init_mrope_positions",
            patches={"supports_mrope": lambda model: True},
        )
        runner = self._mrope_runner()
        req = _req("r1")
        req.prompt_token_ids = None
        req.prompt_embeds = torch.zeros(5, 4)
        req.mm_features = []
        seen = {}

        def fake_positions(tokens, features):
            seen["tokens"] = tokens
            return ("POS", "DELTA")

        runner.get_model = lambda: NS(get_mrope_input_positions=fake_positions)
        fn(runner, req)
        # embeddings-only input: positions come from the sequence length
        assert seen["tokens"] == [0, 1, 2, 3, 4]

    def test_positions_no_input_raises(self):
        fn = _method(
            "ModelRunnerFL",
            "_init_mrope_positions",
            patches={"supports_mrope": lambda model: True},
        )
        runner = self._mrope_runner()
        req = _req("r1")
        req.prompt_token_ids = None
        req.prompt_embeds = None
        req.mm_features = []
        with pytest.raises(ValueError, match="either prompt_token_ids"):
            fn(runner, req)

    def test_prompt_embeds_feature_filtered_out(self):
        fn = _method(
            "ModelRunnerFL",
            "_init_mrope_positions",
            patches={"supports_mrope": lambda model: True},
        )
        runner = self._mrope_runner()
        req = _req("r1")
        req.mm_features = [
            NS(modality="prompt_embeds"),
            NS(modality="image"),
        ]
        seen = {}

        def fake_positions(tokens, features):
            seen["features"] = features
            return ("POS", "DELTA")

        runner.get_model = lambda: NS(get_mrope_input_positions=fake_positions)
        fn(runner, req)
        # prompt_embeds passthrough is filtered; image stays
        assert [f.modality for f in seen["features"]] == ["image"]


class TestUpdateStatesAfterModelExecuteStage4:
    """The real _update_states_after_model_execute body."""

    def _hybrid_runner(self):
        runner = _update_runner(
            speculative_config=NS(use_ngram_gpu=lambda: False),
            num_accepted_tokens=NS(
                gpu=torch.zeros(8, dtype=torch.int32),
                cpu=None,
            ),
            cache_config=NS(mamba_cache_mode="align"),
        )
        runner.model_config = NS(is_hybrid=True)
        return runner

    def test_non_hybrid_returns_early(self):
        fn = _method("ModelRunnerFL", "_update_states_after_model_execute")
        runner = _update_runner()
        runner.model_config = NS(is_hybrid=False)
        fn(runner, torch.zeros(2, 3, dtype=torch.int64), NS())
        # early return: nothing touched

    def test_no_spec_config_returns_early(self):
        fn = _method("ModelRunnerFL", "_update_states_after_model_execute")
        runner = _update_runner()  # speculative_config None
        runner.model_config = NS(is_hybrid=True)
        fn(runner, torch.zeros(2, 3, dtype=torch.int64), NS())

    def test_hybrid_counts_accepted_tokens(self):
        fn = _method("ModelRunnerFL", "_update_states_after_model_execute")
        runner = self._hybrid_runner()
        runner.cache_config = NS(mamba_cache_mode=None)
        # align branch is exercised separately; here take the else arm
        runner.input_batch.num_accepted_tokens_cpu_tensor = torch.zeros(
            8, dtype=torch.int32
        )
        runner.num_accepted_tokens_event = Mock()
        output = torch.tensor([[1, 2, -1], [3, -1, -1]], dtype=torch.int64)
        fn(runner, output, NS())
        # accepted = first -1 position per row
        assert runner.num_accepted_tokens.gpu[:2].tolist() == [2, 1]
        runner.num_accepted_tokens_event.record.assert_called_once()
