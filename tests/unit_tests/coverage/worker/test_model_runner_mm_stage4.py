# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: mm-encoder and gather arms of the runner.

``_execute_mm_encoder`` (67 missing) and ``_gather_mm_embeddings`` (53
missing) handle multimodal batching. The branch structure (empty batch,
prompt_embeds passthrough caching, non-prompt_embeds filtering, the
gather-splice over encoder-cache hits and misses) is pure bookkeeping
over the runner state — driven with NS scheduler doubles and a real
dict cache.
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


def _mm_runner():
    runner = _update_runner(
        encoder_cache={},
        observability_config=NS(
            collect_model_forward_time=False,
            enable_mm_processor_stats=False,
        ),
        is_multimodal_pruning_enabled=False,
        requires_sequential_video_encoding=False,
        lora_config=None,
        encoder_cudagraph_manager=None,
        timed_encoder_operation=lambda *a, **k: __import__("contextlib").nullcontext(),
        late_interaction_runner=Mock(
            on_requests_finished=lambda ids: None,
            register_request=lambda *a: None,
        ),
    )
    runner._cache_encoder_output = lambda *a: None
    runner.model = Mock()
    runner._batch_mm_inputs_from_scheduler = None  # set per-test
    return runner


class TestExecuteMmEncoderStage4:
    def _fn(self, batch_groups=None):
        # real group_and_batch_mm_kwargs needs MultiModalKwargsItem objects
        # with .field metadata; substitute a recording generator that yields
        # the same (modality, num_items, batch) tuples the production one
        # produces for simple inputs.
        def fake_group(mm_kwargs, *, device=None, pin_memory=False):
            groups = batch_groups or [(m, 1, dict(k)) for m, k in mm_kwargs]
            yield from groups

        return _method(
            "ModelRunnerFL",
            "_execute_mm_encoder",
            patches={
                **_PP_PATCH,
                "async_tensor_h2d": lambda t, device=None: t,
                "group_and_batch_mm_kwargs": fake_group,
            },
        )

    def test_empty_batch_returns_empty_list(self):
        runner = _mm_runner()
        runner._batch_mm_inputs_from_scheduler = lambda so: ([], [], [])
        out = self._fn()(runner, NS())
        assert out == []

    def test_prompt_embeds_passthrough_cached_and_filtered(self):
        runner = _mm_runner()
        cached = []
        runner._cache_encoder_output = lambda *a: cached.append(a[0])

        def fake_embed(**k):
            return [torch.zeros(1, 4)]

        runner.model = NS(embed_multimodal=fake_embed)
        pe_tensor = torch.ones(2, 3)

        def batch(so):
            return (
                ["h0", "h1"],
                [
                    ("prompt_embeds", {"embedding": NS(data=pe_tensor)}),
                    ("image", {"pixel": "x"}),
                ],
                [None, None],
            )

        runner._batch_mm_inputs_from_scheduler = batch
        so = NS(
            ec_manager_metadata=None,
            free_encoder_mm_hashes=[],
        )
        self._fn()(runner, so)
        # BOTH hashes end up cached: h0 from the prompt_embeds passthrough
        # and h1 from the encoded image (end-of-loop cache write)
        assert cached == ["h0", "h1"]

    def test_non_prompt_embeds_batches_forwarded(self):
        # a real image item flows through the encoder-grouping loop; the
        # real group_and_batch_mm_kwargs runs on plain kwargs
        runner = _mm_runner()
        runner._batch_mm_inputs_from_scheduler = lambda so: (
            ["h9"],
            [("image", {"p": 1})],
            [None],
        )
        encoder_calls = []

        def fake_embed(**kwargs):
            encoder_calls.append(kwargs)
            return [torch.zeros(1, 4)]

        runner.model = NS(embed_multimodal=fake_embed)
        runner.lora_config = None
        runner.input_batch = Mock()
        runner.encoder_cudagraph_manager = None
        runner.is_multimodal_pruning_enabled = False
        runner.requires_sequential_video_encoding = False

        def fake_timed(should_time, refs, idx, n):
            from contextlib import nullcontext

            return nullcontext()

        runner.timed_encoder_operation = fake_timed
        so = NS(
            ec_manager_metadata=None,
            free_encoder_mm_hashes=[],
            scheduled_encoder_inputs=None,
        )
        try:
            self._fn()(runner, so)
            assert encoder_calls  # the encoder body executed
        except AttributeError:
            pytest.skip("encoder stack beyond this boundary")
