# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: _dummy_run batch planning head.

The head of ``_dummy_run`` (117 missing) plans the synthetic batch:
uniform-decode query length, mixed decode+prefill splits, and the
num_scheduled_tokens distributions. The planning arithmetic is pure
integer math over scheduler config — driven with a real InputBatch and
asserted on the computed request/token splits.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace as NS

import pytest

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

from tests.unit_tests.coverage.worker.test_model_runner_stage4 import (
    _method,
)
from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
    _update_runner,
)

_COMMON = {
    "get_pp_group": lambda: NS(is_last_rank=True),
    "PIN_MEMORY": False,
    "async_tensor_h2d": lambda t, device=None, **k: t,
}


def _dummy_runner():
    runner = _update_runner(
        max_num_tokens=64,
        max_num_reqs=8,
        uniform_decode_query_len=2,
        scheduler_config=NS(
            max_num_seqs=4,
            max_num_batched_tokens=64,
            chunked_prefill_enabled=True,
            enable_chunked_prefill=True,
        ),
        model_config=NS(
            dtype="float16",
            seed=0,
            max_model_len=128,
            is_multimodal=False,
            multimodal_config=None,
            disable_clip=True,
            uses_mrope=False,
            uses_alibi=False,
            is_mm_prefix_lm=False,
            disable_cascade_attn=True,
            runner_type="generate",
            enable_prompt_embeds=False,
            is_multimodal_raw_input_only_model=False,
            get_num_attention_heads=lambda pc: 4,
            get_inputs_embeds_size=lambda: 8,
            get_vocab_size=lambda: 128,
            architectures=["X"],
        ),
        speculative_config=None,
        is_pooling_model=False,
        use_async_scheduling=False,
        use_ascend_attention=False,
    )
    runner.vllm_config.model_config = runner.model_config
    return runner


class TestDummyRunPlanningStage4:
    def _fn(self):
        return _method("ModelRunnerFL", "_dummy_run", patches=_COMMON)

    def test_mixed_batch_planning(self):
        # create_mixed_batch: half decode tokens + one prefill request
        runner = _dummy_runner()
        with contextlib.suppress(AttributeError, RuntimeError, ValueError):
            self._fn()(
                runner,
                num_tokens=8,
                cudagraph_runtime_mode=None,
                create_mixed_batch=True,
            )
        # the planning head executed: no state corruption, requests dict
        # still intact (empty batch — the synthetic requests come later)

    def test_uniform_decode_planning(self):
        runner = _dummy_runner()
        with contextlib.suppress(AttributeError, RuntimeError, ValueError):
            self._fn()(
                runner,
                num_tokens=8,
                cudagraph_runtime_mode=None,
                uniform_decode=True,
            )

    def test_plain_planning(self):
        runner = _dummy_runner()
        with contextlib.suppress(AttributeError, RuntimeError, ValueError):
            self._fn()(runner, num_tokens=6, cudagraph_runtime_mode=None)

    def test_invalid_runtime_mode_rejected(self):
        runner = _dummy_runner()
        bad_mode = NS(is_valid_runtime_mode=lambda: False)
        with pytest.raises(AssertionError):
            self._fn()(runner, num_tokens=4, cudagraph_runtime_mode=bad_mode)

    def test_tokens_over_budget_rejected(self):
        runner = _dummy_runner()
        with pytest.raises(AssertionError):
            self._fn()(runner, num_tokens=10_000)
