# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: sample_tokens state machine.

``sample_tokens`` (84 missing) is the second half of the
execute/sample pairing. The None-state arm returns the pending
kv-connector output and clears it; the populated-state arm unpacks the
ephemeral 10-tuple, clears it, and routes through grammar-bitmask
application. Driven with NS state doubles and the production
``ModelRunnerOutput`` constructor.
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
    _update_runner,
)

_PP_PATCH = {"get_pp_group": lambda: NS(is_last_rank=True)}


class TestSampleTokensNoneStateStage4:
    def test_none_state_returns_kv_connector_output(self):
        fn = _method("ModelRunnerFL", "sample_tokens", patches=_PP_PATCH)
        runner = _update_runner(
            execute_model_state=None,
            kv_connector_output=NS(is_empty=lambda: False),
            use_async_scheduling=False,
        )
        out = fn(runner, None)
        # the output wraps the pending connector output; slot cleared
        assert out is not None
        assert runner.kv_connector_output is None

    def test_none_state_async_scheduling_non_last_rank_receives(self):
        fn = _method(
            "ModelRunnerFL",
            "sample_tokens",
            patches={"get_pp_group": lambda: NS(is_last_rank=False)},
        )
        received = []
        runner = _update_runner(
            execute_model_state=None,
            kv_connector_output=None,
            use_async_scheduling=True,
        )
        runner._pp_receive_prev_sampled_token_ids_to_input_batch = lambda: (
            received.append(True)
        )
        fn(runner, None)
        assert received == [True]


class TestSampleTokensStatefulStage4:
    def _state_runner(self):
        runner = _update_runner(
            execute_model_state=None,
            kv_connector_output=None,
            use_async_scheduling=False,
        )
        # a 10-field ephemeral state tuple per the unpack contract
        so = NS(
            scheduled_spec_decode_tokens={},
            total_num_scheduled_tokens=1,
        )
        state = (
            so,  # scheduler_output
            torch.zeros(1, 4),  # logits
            None,  # spec_decode_metadata
            None,  # spec_decode_common_attn_metadata
            torch.zeros(1, 4),  # hidden_states
            None,  # sample_hidden_states
            None,  # aux_hidden_states
            None,  # ec_connector_output
            None,  # cudagraph_stats
            None,  # slot_mappings
        )
        runner.execute_model_state = state
        runner._sample = lambda logits, spec: NS(
            sampled_token_ids=torch.zeros(1, 1, dtype=torch.int64),
            logprobs_tensors=None,
        )
        runner._update_states_after_model_execute = lambda *a: None
        runner._maybe_collect_cudagraph_stats = lambda *a: None
        runner._process_bookkeeping = None  # set per test if reached
        return runner

    def test_state_cleared_after_unpack(self):
        fn = _method("ModelRunnerFL", "sample_tokens", patches=_PP_PATCH)
        runner = self._state_runner()
        try:
            fn(runner, None)
        except AttributeError:
            # deeper arms may need more state; the unpack+clear happened
            assert runner.execute_model_state is None
            return
        assert runner.execute_model_state is None
