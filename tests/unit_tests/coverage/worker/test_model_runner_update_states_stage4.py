# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: ``ModelRunnerFL._update_states`` for real.

``_update_states`` is the largest single missing method of the applicable
caliber (~160 statements): it mutates the runner's cached request states
and the persistent ``InputBatch`` from a ``SchedulerOutput``. The method is
extracted verbatim via the stage-4 AST harness (with ``get_pp_group``
patched to a last-rank double — the production global requires an
initialized distributed group) and driven against a **real** ``InputBatch``
+ ``CachedRequestState`` + ``SamplingParams`` stack constructed on CPU
(``PIN_MEMORY`` patched False — the only device-bound dependency), with
the scheduler output represented as ``SimpleNamespace`` doubles carrying
the exact field names the body reads. Assertions land on the real mutated
state: batch indices, block tables, cached request dicts.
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
    _runner,
)

_PP_PATCH = {"get_pp_group": lambda: NS(is_last_rank=True)}


def _update_states(runner, scheduler_output):
    """Extract and execute the real _update_states over the given state."""
    fn = _method("ModelRunnerFL", "_update_states", patches=_PP_PATCH)
    return fn(runner, scheduler_output)


def _input_batch(max_reqs: int = 8):
    import vllm.v1.worker.gpu_input_batch as gib

    saved = gib.PIN_MEMORY
    gib.PIN_MEMORY = False
    try:
        return gib.InputBatch(
            max_num_reqs=max_reqs,
            max_model_len=64,
            max_num_batched_tokens=128,
            device=torch.device("cpu"),
            vocab_size=128,
            block_sizes=[16],
            max_num_blocks_per_req=[16],
            num_spec_tokens=0,
            logitsprocs=None,
        )
    finally:
        gib.PIN_MEMORY = saved


def _req(req_id: str, prompt=(1, 2, 3), block_ids=([0], [1])):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=list(prompt),
        mm_features=None,
        sampling_params=SamplingParams(temperature=0.0),
        generator=None,
        block_ids=tuple(block_ids),
        num_computed_tokens=0,
        output_token_ids=[],
    )


def _new_req_data(req_id, sampling_params, block_ids=([0],)):
    return NS(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        prompt_embeds=None,
        prompt_is_token_ids=None,
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
        block_ids=block_ids,
        num_computed_tokens=0,
        lora_request=None,
    )


def _sched_output(**overrides):
    """A SchedulerOutput-shaped double with the fields _update_states reads."""
    so = NS(
        finished_req_ids=[],
        new_block_ids_to_zero=[],
        kv_cache_block_copies=None,
        free_encoder_mm_hashes=[],
        scheduled_new_reqs=[],
        num_scheduled_tokens={},
        scheduled_cached_reqs=NS(
            req_ids=[],
            num_computed_tokens=[],
            new_block_ids=[],
            resumed_req_ids=[],
            num_output_tokens=[],
            new_token_ids=[],
            all_token_ids={},
        ),
        scheduled_spec_decode_tokens={},
    )
    for k, v in overrides.items():
        setattr(so, k, v)
    return so


def _update_runner(**attrs):
    """Runner state for _update_states: real InputBatch + request dicts."""
    runner = _runner(
        requests={},
        num_prompt_logprobs={},
        input_batch=_input_batch(),
        is_pooling_model=False,
        uses_mrope=False,
        use_async_scheduling=False,
        use_async_spec_decode=False,
        speculative_config=None,
        late_interaction_runner=Mock(
            on_requests_finished=lambda ids: None,
            register_request=lambda *a: None,
        ),
        kv_caches=None,
        kv_cache_config=None,
        device=torch.device("cpu"),
        encoder_cache={},
        _may_reorder_batch=lambda so: None,
    )
    # production hooks (no-ops on CPU)
    runner._on_request_state_removed = lambda req_id, req_state: None
    runner._process_encoder_cache_scheduler_output = lambda so: None
    for key, value in attrs.items():
        setattr(runner, key, value)
    return runner


class TestUpdateStatesStage4:
    """The real _update_states body driven over a real InputBatch."""

    def test_new_request_added_to_batch_and_cache(self):
        runner = _update_runner()
        req = _req("r1")
        so = _sched_output(
            scheduled_new_reqs=[_new_req_data("r1", req.sampling_params)],
            num_scheduled_tokens={"r1": 3},
        )
        result = _update_states(runner, so)
        assert result is None
        assert "r1" in runner.requests
        assert runner.input_batch.num_reqs == 1
        assert runner.input_batch.req_id_to_index["r1"] == 0

    def test_finished_request_removed_from_batch_and_cache(self):
        runner = _update_runner()
        runner.requests["r1"] = _req("r1")
        runner.input_batch.add_request(runner.requests["r1"])
        assert runner.input_batch.num_reqs == 1

        so = _sched_output(finished_req_ids=["r1"])
        _update_states(runner, so)

        assert "r1" not in runner.requests
        assert runner.input_batch.num_reqs == 0

    def test_running_request_updates_computed_tokens(self):
        runner = _update_runner()
        req = _req("r1")
        runner.requests["r1"] = req
        runner.input_batch.add_request(req)

        so = _sched_output(
            num_scheduled_tokens={"r1": 2},
            scheduled_cached_reqs=NS(
                req_ids=["r1"],
                num_computed_tokens=[5],
                new_block_ids=[([2],)],
                resumed_req_ids=[],
                num_output_tokens=[0],
                new_token_ids=[[]],
                all_token_ids={},
            ),
        )
        _update_states(runner, so)
        assert req.num_computed_tokens == 5
        # new blocks appended to the per-layer lists
        assert req.block_ids[0] == [0, 2]
        assert runner.input_batch.num_computed_tokens_cpu[0] == 5

    def test_preempted_resumed_request_replaces_blocks(self):
        runner = _update_runner()
        req = _req("r1")
        runner.requests["r1"] = req

        so = _sched_output(
            num_scheduled_tokens={"r1": 2},
            scheduled_cached_reqs=NS(
                req_ids=["r1"],
                num_computed_tokens=[3],
                new_block_ids=[([7],)],
                resumed_req_ids=["r1"],  # forces the replace-blocks arm
                num_output_tokens=[0],
                new_token_ids=[[]],
                all_token_ids={},
            ),
        )
        _update_states(runner, so)
        # resumed-from-preemption replaces block_ids entirely
        assert list(req.block_ids[0]) == [7]
        # and the request is re-added to the persistent batch
        assert runner.input_batch.req_id_to_index.get("r1") == 0

    def test_unscheduled_request_removed_from_batch_kept_in_cache(self):
        runner = _update_runner()
        req = _req("r1")
        runner.requests["r1"] = req
        runner.input_batch.add_request(req)

        # r2 scheduled, r1 not -> r1 leaves the batch but stays cached
        so = _sched_output(num_scheduled_tokens={"r2": 1})
        _update_states(runner, so)
        assert "r1" in runner.requests  # cached state kept
        assert "r1" not in runner.input_batch.req_id_to_index

    def test_new_block_ids_to_zero_delegated(self):
        runner = _update_runner()
        zeroed = []
        runner._zero_block_ids = lambda ids: zeroed.extend(ids)
        so = _sched_output(new_block_ids_to_zero=[3, 4])
        _update_states(runner, so)
        assert zeroed == [3, 4]

    def test_streaming_update_request_reuses_cache(self):
        runner = _update_runner()
        req = _req("r1")
        runner.requests["r1"] = req
        captured = []

        def fake_streaming(req_id, data):
            captured.append(req_id)
            return req

        runner._update_streaming_request = fake_streaming
        so = _sched_output(
            scheduled_new_reqs=[_new_req_data("r1", req.sampling_params)],
            num_scheduled_tokens={"r1": 2},
        )
        _update_states(runner, so)
        assert captured == ["r1"]
        # existing request state reused, not duplicated
        assert len(runner.requests) == 1

    def test_random_seed_request_builds_generator(self):
        from vllm.sampling_params import SamplingType

        runner = _update_runner()
        from vllm.sampling_params import SamplingParams

        sp = SamplingParams(temperature=0.0, seed=1234)
        sp.sampling_type = SamplingType.RANDOM_SEED
        so = _sched_output(
            scheduled_new_reqs=[_new_req_data("r1", sp)],
            num_scheduled_tokens={"r1": 3},
        )
        _update_states(runner, so)
        gen = runner.requests["r1"].generator
        assert isinstance(gen, torch.Generator)

    def test_prompt_logprobs_tracked(self):
        runner = _update_runner()
        from vllm.sampling_params import SamplingParams

        sp = SamplingParams(temperature=0.0)
        sp.prompt_logprobs = 7
        so = _sched_output(
            scheduled_new_reqs=[_new_req_data("r1", sp)],
            num_scheduled_tokens={"r1": 3},
        )
        _update_states(runner, so)
        assert runner.num_prompt_logprobs["r1"] == 7

    def test_encoder_free_hashes_popped(self):
        runner = _update_runner()
        runner.encoder_cache = {"mm0": object(), "mm1": object()}
        so = _sched_output(free_encoder_mm_hashes=["mm0"])
        # route through the real production hook for this path
        runner._process_encoder_cache_scheduler_output = (
            mr_mod.ModelRunnerFL._process_encoder_cache_scheduler_output.__get__(runner)
        )
        _update_states(runner, so)
        assert "mm0" not in runner.encoder_cache
        assert "mm1" in runner.encoder_cache
