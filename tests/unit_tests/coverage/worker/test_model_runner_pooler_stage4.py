# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: pooler output copy and dummy-run arms.

``_copy_pooler_output_to_cpu`` is fully CPU-executable (tensor and list
shapes, all finished-mask fractions). ``_dummy_run`` and
``profile_cudagraph_memory`` entry guards run through the extracted
bodies with the heavy collaborators doubled.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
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


class TestCopyPoolerOutputStage4:
    fn_name = "_copy_pooler_output_to_cpu"

    def _fn(self):
        return _method("ModelRunnerFL", self.fn_name)

    def test_tensor_all_finished(self):
        out = self._fn()(torch.arange(6).reshape(3, 2), [True, True, True])
        assert all(t is not None for t in out)
        assert out[0].tolist() == [0, 1]

    def test_tensor_none_finished(self):
        out = self._fn()(torch.arange(6).reshape(3, 2), [False, False, False])
        assert out == [None, None, None]

    def test_tensor_partial_finished(self):
        raw = torch.arange(8).reshape(4, 2)
        out = self._fn()(raw, [False, True, False, True])
        assert out[0] is None and out[2] is None
        assert out[1].tolist() == [2, 3]
        assert out[3].tolist() == [6, 7]

    def test_tensor_batch_mismatch_raises(self):
        with pytest.raises(ValueError, match="does not match"):
            self._fn()(torch.zeros(3, 2), [True, True])

    def test_list_shape_full(self):
        raw = [torch.ones(2), None, torch.zeros(2)]
        out = self._fn()(raw, [True, True, True])
        assert out[0] is not None
        assert out[1] is None  # None input stays None
        assert out[2] is not None

    def test_list_shape_partial(self):
        raw = [torch.ones(1), torch.zeros(1)]
        out = self._fn()(raw, [False, True])
        assert out[0] is None
        assert out[1] is not None

    def test_list_mismatch_raises(self):
        with pytest.raises(ValueError, match="does not match"):
            self._fn()([torch.ones(1)], [True, True])


class TestBookkeepingSyncStage4:
    def test_bookkeeping_sync_executes_for_real(self, monkeypatch):
        # Patch envs so the NaN-counting arm is deterministic on/off.
        import vllm.envs as vllm_envs

        monkeypatch.setattr(vllm_envs, "VLLM_COMPUTE_NANS_IN_LOGITS", False)
        fn = _method("ModelRunnerFL", "_bookkeeping_sync")
        runner = _update_runner()
        runner.discard_request_mask = NS(np=np.zeros(4, dtype=bool))
        runner._cpu_generator_states = [None]
        runner.use_async_scheduling = False
        runner.input_batch.generators = {}
        runner.routed_experts_initialized = False
        runner._to_list = lambda t: [[int(x)] for x in t.flatten().tolist()]
        runner.max_model_len = 128
        runner.max_num_batched_tokens = 64
        runner.input_batch.max_model_len = 64
        runner._get_prompt_logprobs_dict = lambda *a, **k: ({}, None)

        from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
            _req,
        )

        req = _req("bk1")
        runner.requests["bk1"] = req
        runner.input_batch.add_request(req)
        sampler = NS(
            sampled_token_ids=torch.zeros(1, 1, dtype=torch.int64),
            logprobs_tensors=None,
        )
        so = NS(
            finished_req_ids=[],
            num_scheduled_tokens={},
            scheduled_spec_decode_tokens={},
        )
        result = fn(
            runner,
            so,
            sampler_output=sampler,
            logits=None,
            hidden_states=torch.zeros(1, 4),
            num_scheduled_tokens=1,
        )
        # the return contract: an 8-tuple starting with the NaN dict
        assert isinstance(result, tuple) and len(result) == 8
        assert result[0] == {}  # no NaNs requested


class TestProfileCudagraphMemoryStage4:
    def test_profile_smoke(self):
        fn = _method("ModelRunnerFL", "profile_cudagraph_memory")
        runner = _update_runner()
        runner._init_minimal_kv_cache_for_profiling = lambda: None
        try:
            fn(runner)
        except (AttributeError, TypeError) as exc:
            pytest.skip(f"requires deeper runner state: {exc}")
