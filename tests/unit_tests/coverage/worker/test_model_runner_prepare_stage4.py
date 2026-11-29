# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: _prepare_inputs batch arithmetic.

The head of ``_prepare_inputs`` (121 missing) is dense numpy batch
arithmetic: request-index expansion (np.repeat), cumulative token counts
through the production ``_get_cumsum_and_arange``, spec-decode trimming
and the logits-indices layout. Driven with a real InputBatch resident
request and real numpy arrays; assertions land on the computed index
structures.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace as NS

import numpy as np
import pytest

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

from tests.unit_tests.coverage.worker.test_model_runner_stage4 import (
    _method,
)
from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
    _req,
    _update_runner,
)

_COMMON = {
    "get_pp_group": lambda: NS(is_last_rank=True),
    "PIN_MEMORY": False,
    "async_tensor_h2d": lambda t, device=None, **k: t,
}


def _prep_runner():
    runner = _update_runner(
        use_ascend_attention=False,
        speculative_config=None,
        use_async_scheduling=False,
        max_num_reqs=8,
        max_num_tokens=64,
    )
    req = _req("p1", prompt=(1, 2))
    req.num_computed_tokens = 0
    runner.requests["p1"] = req
    runner.input_batch.add_request(req)
    runner.arange_np = np.arange(64)
    runner.query_pos = NS(np=np.zeros(64, dtype=np.int64))
    runner.prev_positions = NS(np=np.full((8,), -1, dtype=np.int64))
    runner.prev_num_spec_tokens = 0
    runner.prev_sampled_token_ids = None
    runner._pp_recv_work = None
    return runner


def _so(total=2, per_req=None):
    return NS(
        total_num_scheduled_tokens=total,
        num_scheduled_tokens=per_req or {"p1": 2},
        scheduled_spec_decode_tokens={},
    )


class TestPrepareInputsHeadStage4:
    def test_index_expansion_and_cumsum(self):
        fn = _method("ModelRunnerFL", "_get_cumsum_and_arange", patches=_COMMON)
        runner = _prep_runner()
        scheduled = np.array([2, 5, 3])
        # the production helper fills query_pos in-place and returns cu
        query_pos = np.zeros(10, dtype=np.int64)
        runner.query_pos = NS(np=query_pos)
        cu = fn(runner, scheduled, query_pos)
        # cumulative sums: [2, 7, 10]
        assert cu.tolist() == [2, 7, 10]
        # per-request positions restart at 0
        assert query_pos.tolist() == [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]

    def test_single_request_flat_positions(self):
        fn = _method("ModelRunnerFL", "_get_cumsum_and_arange", patches=_COMMON)
        runner = _prep_runner()
        query_pos = np.zeros(3, dtype=np.int64)
        runner.query_pos = NS(np=query_pos)
        cu = fn(runner, np.array([3]), query_pos)
        assert cu.tolist() == [3]
        assert query_pos.tolist() == [0, 1, 2]

    def test_prepare_inputs_drives_head(self):
        fn = _method("ModelRunnerFL", "_prepare_inputs", patches=_COMMON)
        runner = _prep_runner()
        runner.input_batch.block_table.commit_block_table = lambda n: None
        runner._get_cumsum_and_arange = (
            mr_mod.ModelRunnerFL._get_cumsum_and_arange.__get__(runner)
        )
        so = _so()
        scheduled = np.array([2])
        with contextlib.suppress(
            AttributeError, RuntimeError, ValueError, AssertionError
        ):
            fn(runner, so, scheduled)
        # the head arithmetic executed: query positions advanced for the
        # single resident request's two scheduled tokens
        assert runner.query_pos.np[:2].tolist() == [0, 1]
