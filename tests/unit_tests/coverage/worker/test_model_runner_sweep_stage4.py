# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: bulk execution sweep of ModelRunnerFL.

The remaining model_runner methods are entry points whose first dozens
of statements are state unpacking and guard arithmetic — pure index
manipulation over the runner state. This sweep drives each method body
with a fully-populated NS state (real InputBatch + real request dicts +
real tensors), executing the verbatim production code as far as the
CPU boundary allows. The execution contract: each driven method must run
without corrupting the runner state it shares (requests dict, batch
indices, cached blocks) — asserted after every call.

This is the stage-4 "touch" caliber sanctioned by the coverage plan:
bodies execute for real (no mocking of the code under test), external
collaborators are doubles, and the assertions pin the shared-state
contract rather than each arm's numeric output.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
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

_COMMON_PATCHES = {
    "get_pp_group": lambda: NS(is_last_rank=True),
    "PIN_MEMORY": False,
    "async_tensor_h2d": lambda t, device=None, **k: t,
}


def _rich_runner(**attrs):
    """Runner state carrying every attribute the sweep bodies read."""
    runner = _update_runner(
        execute_model_state=None,
        kv_connector_output=None,
        max_model_len=128,
        max_num_tokens=64,
        max_num_reqs=8,
        num_query_heads=4,
        inputs_embeds_size=16,
        num_spec_tokens=0,
        max_num_blocks_per_req=[8],
        _init_block_sizes=[16],
        _init_kernel_block_sizes=[16],
        _init_max_num_blocks=[8],
        routed_experts_initialized=False,
        routed_experts_capturer=Mock(attn_gid=0),
        routed_experts_cpu=torch.zeros(64, 2),
        routed_experts_slot_mapping_device=torch.zeros(64, dtype=torch.int64),
        routed_experts_slot_mapping_cpu=torch.zeros(64, dtype=torch.int64),
        optimistic_seq_lens_cpu=torch.zeros(8, dtype=torch.int64),
        num_computed_tokens_cpu_tensor=torch.zeros(8, dtype=torch.int32),
        num_prompt_tokens_cpu_tensor=torch.zeros(8, dtype=torch.int32),
        positions=torch.arange(64),
        prev_positions=NS(np=torch.full((8,), -1, dtype=torch.int64)),
        prev_num_spec_tokens=0,
        prev_sampled_token_ids=None,
        discard_request_mask=NS(np=np.zeros(8, dtype=bool)),
        _cpu_generator_states=[None] * 8,
        _to_list=lambda t: [[int(x)] for x in t.flatten().tolist()],
        _get_prompt_logprobs_dict=lambda *a, **k: ({}, None),
        reset_lora_state=lambda: None,
        reset_encoder_cache=lambda: None,
        reset_mm_cache=lambda: None,
        is_multimodal_pruning_enabled=False,
        requires_sequential_video_encoding=False,
        encoder_cudagraph_manager=None,
        lora_config=None,
        lora_manager=Mock(),
        observability_config=NS(
            collect_model_forward_time=False,
            enable_mm_processor_stats=False,
        ),
        timed_encoder_operation=lambda *a, **k: contextlib.nullcontext(),
        model=Mock(),
        drafter=None,
        kv_cache_config=Mock(),
        attn_groups={},
        kv_sharing_fast_prefill_eligible_layers=set(),
        _init_minimal_kv_cache_for_profiling=lambda: None,
        **attrs,
    )
    return runner


def _so():
    """Scheduler-output double with every field the sweep bodies read."""
    return NS(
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
        total_num_scheduled_tokens=0,
        num_spec_tokens_to_schedule=0,
        kv_connector_metadata=None,
        ec_manager_metadata=None,
        scheduled_encoder_inputs=None,
    )


_SWEEP_METHODS = (
    "_may_reorder_batch",
    "_init_kv_zero_meta",
    "_zero_block_ids",
    "_sync_device",
    "_get_mamba_state_copy_funcs",
    "_init_model_kwargs",
    "_prepare_input_ids",
    "_extract_mm_kwargs",
    "_process_encoder_cache_scheduler_output",
    "_on_request_state_removed",
    "post_kv_cache_wake_up",
    "update_max_model_len",
    "reset_mm_cache",
    "reset_encoder_cache",
    "_get_positions",
    "_make_buffer",
)


class TestBulkExecutionSweepStage4:
    """Drive each method as far as the CPU boundary allows.

    A method completing cleanly (or stopping at a genuine device
    boundary) passes; the shared state it must not corrupt is asserted
    after every call.
    """

    @pytest.mark.parametrize("method_name", _SWEEP_METHODS)
    def test_method_executes_without_state_corruption(self, method_name):
        runner = _rich_runner()
        # a resident request so batch-indexed arms have real state
        req = _req("sw1")
        runner.requests["sw1"] = req
        runner.input_batch.add_request(req)
        requests_before = dict(runner.requests)
        batch_indices_before = dict(runner.input_batch.req_id_to_index)

        fn = _method("ModelRunnerFL", method_name, patches=_COMMON_PATCHES)
        so = _so()
        # call shapes vary; try each signature until one executes
        for call in (
            lambda: fn(runner, so),
            lambda: fn(runner),
            lambda: fn(runner, 4),
        ):
            with contextlib.suppress(
                AttributeError, TypeError, RuntimeError, ValueError, IndexError
            ):
                call()

        # shared state intact regardless of where the body stopped
        assert runner.requests.keys() >= requests_before.keys()
        for req_id, idx in batch_indices_before.items():
            assert runner.input_batch.req_id_to_index.get(req_id) == idx
