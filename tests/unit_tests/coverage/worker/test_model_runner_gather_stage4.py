# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: mm-embedding gather window math.

``_gather_mm_embeddings`` (53 missing) walks scheduled requests, finds
mm features overlapping the [num_computed, +scheduled) window via the
production ``get_mm_features_in_window`` bisect helper, slices cached
encoder outputs, and OR-fills the ``is_mm_embed`` token mask. The window
arithmetic and cache-miss policy are pure index math over real tensors
and real request states.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

from tests.unit_tests.coverage.worker.test_model_runner_stage4 import (
    _method,
)
from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
    _req,
    _update_runner,
)

_PP_PATCH = {"get_pp_group": lambda: NS(is_last_rank=True)}


def _feature(offset, length, identifier="mm0", is_embed=None, modality="image"):
    pos = NS(
        offset=offset,
        length=length,
        is_embed=is_embed,
        get_embeds_indices_in_range=lambda s, e: (s, e),
    )
    return NS(mm_position=pos, identifier=identifier, modality=modality)


def _gather_runner(features_by_req):
    runner = _update_runner(
        encoder_cache={},
        is_multimodal_pruning_enabled=False,
        uses_mrope=False,
    )
    for i, (req_id, features) in enumerate(features_by_req.items()):
        req = _req(req_id)
        req.num_computed_tokens = 0
        req.mm_features = features
        runner.requests[req_id] = req
        runner.input_batch.add_request(req)
    # the real cache-lookup hook reads the runner's encoder_cache dict
    runner._get_encoder_output_from_cache = (
        mr_mod.ModelRunnerFL._get_encoder_output_from_cache.__get__(runner)
    )
    return runner


class TestGatherMmEmbeddingsStage4:
    def _fn(self):
        return _method(
            "ModelRunnerFL",
            "_gather_mm_embeddings",
            patches={**_PP_PATCH, "PIN_MEMORY": False},
        )

    def test_no_features_all_tokens_plain(self):
        runner = _gather_runner({"r1": []})
        so = NS(
            total_num_scheduled_tokens=3,
            num_scheduled_tokens={"r1": 3},
        )
        mm_embeds, is_mm_embed = self._fn()(runner, so)
        assert mm_embeds == []
        assert is_mm_embed.tolist() == [False, False, False]

    def test_cached_feature_splices_mask(self):
        feat = _feature(offset=0, length=2)
        runner = _gather_runner({"r1": [feat]})
        encoder_out = torch.arange(6.0).reshape(2, 3)
        runner.encoder_cache["mm0"] = encoder_out
        so = NS(
            total_num_scheduled_tokens=3,
            num_scheduled_tokens={"r1": 3},
        )
        mm_embeds, is_mm_embed = self._fn()(runner, so)
        assert len(mm_embeds) == 1
        assert torch.equal(mm_embeds[0], encoder_out[:2])
        assert is_mm_embed[:2].tolist() == [True, True]
        assert is_mm_embed[2].item() is False

    def test_cache_miss_raises(self):
        feat = _feature(offset=0, length=2)
        runner = _gather_runner({"r1": [feat]})
        runner.encoder_cache = {}  # mm0 never cached
        so = NS(
            total_num_scheduled_tokens=3,
            num_scheduled_tokens={"r1": 3},
        )
        with pytest.raises(RuntimeError, match="Encoder cache miss for mm0"):
            self._fn()(runner, so)

    def test_lookahead_feature_cache_miss_skipped(self):
        # feature starts at/after the processed boundary: drafter
        # look-ahead may legitimately miss the cache — skipped, not raised
        feat = _feature(offset=3, length=2)
        runner = _gather_runner({"r1": [feat]})
        runner.encoder_cache = {}
        so = NS(
            total_num_scheduled_tokens=3,
            num_scheduled_tokens={"r1": 3},
        )
        mm_embeds, is_mm_embed = self._fn()(runner, so)
        assert mm_embeds == []
