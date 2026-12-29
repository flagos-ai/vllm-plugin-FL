# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: drafter proposal dispatch and reload.

``propose_draft_token_ids`` (96 missing) dispatches on the speculative
method (ngram / custom_class / ngram_gpu / proposer families); the
dispatch arms are pure attribute routing over the runner state.
``reload_weights`` (34 missing) delegates through the weight-update
engine. ``initialize_attn_backend`` arms route on config flags.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

from tests.unit_tests.coverage.worker.test_model_runner_stage4 import (
    _method,
)
from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
    _update_runner,
)

_PP_PATCH = {"get_pp_group": lambda: NS(is_last_rank=True)}


class TestProposeDraftTokenIdsStage4:
    def _fn(self):
        return _method("ModelRunnerFL", "propose_draft_token_ids", patches=_PP_PATCH)

    def _so(self, total=4, to_schedule=2):
        return NS(
            total_num_scheduled_tokens=total,
            num_spec_tokens_to_schedule=to_schedule,
        )

    def _spec_runner(self, method):
        runner = _update_runner(
            speculative_config=NS(
                method=method,
                use_ngram_gpu=lambda: False,
                use_eagle=lambda: False,
                uses_draft_model=lambda: False,
                uses_extract_hidden_states=lambda: False,
            ),
            _draft_probs="stale",
            _draft_prob_req_ids="stale",
        )
        runner.drafter = Mock()
        return runner

    def test_ngram_proposal_routes_to_drafter(self):
        NgramProposer = pytest.importorskip(
            "vllm.v1.spec_decode.ngram_proposer.NgramProposer"
        )

        runner = self._spec_runner("ngram")
        runner.drafter = Mock(spec=NgramProposer)
        self._fn()(
            runner,
            self._so(),
            [[1, 2], [3]],  # sampled ids as list for ngram
            sampling_metadata=None,
            hidden_states=torch.zeros(4, 2),
            sample_hidden_states=torch.zeros(4, 2),
            aux_hidden_states=None,
            spec_decode_metadata=None,
            common_attn_metadata=None,
            slot_mappings=None,
        )
        # stale draft state cleared at entry
        assert runner._draft_probs is None
        assert runner._draft_prob_req_ids is None
        runner.drafter.propose.assert_called_once()

    def test_custom_class_proposal_routes(self):
        runner = self._spec_runner("custom_class")
        runner.drafter.propose = lambda *a, **k: [[7]]
        result = self._fn()(
            runner,
            self._so(),
            [[1], [2]],
            sampling_metadata=None,
            hidden_states=torch.zeros(4, 2),
            sample_hidden_states=torch.zeros(4, 2),
            aux_hidden_states=None,
            spec_decode_metadata=None,
            common_attn_metadata=None,
            slot_mappings=None,
        )
        assert result == [[7]]

    def test_draft_state_cleared_for_custom_class(self):
        runner = self._spec_runner("custom_class")
        runner.drafter.propose = lambda *a, **k: None
        self._fn()(
            runner,
            self._so(),
            [[1]],
            sampling_metadata=None,
            hidden_states=torch.zeros(4, 2),
            sample_hidden_states=torch.zeros(4, 2),
            aux_hidden_states=None,
            spec_decode_metadata=None,
            common_attn_metadata=None,
            slot_mappings=None,
        )
        assert runner._draft_probs is None


class TestReloadWeightsStage4:
    def _fn(self):
        return _method(
            "ModelRunnerFL",
            "reload_weights",
            patches={
                "initialize_layerwise_reload": lambda m: None,
                "finalize_layerwise_reload": lambda m, c: None,
            },
        )

    def _runner(self):
        runner = _update_runner(lora_config=None)
        model = torch.nn.Linear(2, 2)
        for param in model.parameters():
            param.requires_grad_(False)
        loaded = []
        model.load_weights = lambda it: loaded.extend(it)
        runner.get_model = lambda: model
        runner.load_config = None
        runner.model_config = NS(
            dtype=torch.float16, seed=0, max_model_len=8, quantization=None
        )
        runner.reset_lora_state = lambda: None
        runner.reset_encoder_cache = lambda: None
        runner.reset_mm_cache = lambda: None
        return runner, loaded

    def test_iterator_path_loads_weights(self):
        runner, loaded = self._runner()
        weights = [("weight", torch.ones(2, 2))]
        self._fn()(runner, weights_iterator=weights)
        assert loaded == list(weights)

    def test_kernel_format_copies_params(self):
        runner, loaded = self._runner()
        model = runner.get_model()
        before = model.weight.detach().clone()
        new_weight = torch.ones_like(model.weight) * 5
        # kernel format: params copied directly, load_weights not used
        self._fn()(
            runner,
            weights_iterator=[("weight", new_weight)],
            is_checkpoint_format=False,
        )
        assert loaded == []  # checkpoint path untouched
        assert torch.equal(model.weight.detach(), new_weight)
        assert not torch.equal(model.weight.detach(), before)
