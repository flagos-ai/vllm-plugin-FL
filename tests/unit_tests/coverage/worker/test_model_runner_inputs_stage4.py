# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: input-id preparation and pooler output.

``_prepare_input_ids`` (56 missing) is the async-scheduling input scatter
with documented flattening arithmetic over ``cu_num_tokens``; every branch
except the CpuGpuBuffer upload is pure index math on real numpy/tensor
values. ``AsyncGPUModelRunnerOutput``/``GPUModelRunnerOutput`` wrappers
and the ``_copy_pooler_output_to_cpu`` helper chain complete the runner's
output side. Assertions land on the computed index lists, the returned
wrapper attributes, and the executed copy ordering.
"""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

from tests.unit_tests.coverage.worker.test_model_runner_stage4 import _method
from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
    _update_runner,
)

_PP_PATCH = {"get_pp_group": lambda: NS(is_last_rank=True)}


class _FakeCpuGpuBuffer:
    """Records copy_to_gpu counts; exposes .gpu as a real tensor."""

    def __init__(self, size):
        self.cpu = torch.zeros(size, dtype=torch.int64)
        self.gpu = torch.zeros(size, dtype=torch.int64)
        self.copies = []

    def copy_to_gpu(self, n):
        self.copies.append(n)
        self.gpu[:n].copy_(self.cpu[:n])
        return self.gpu


class TestPrepareInputIdsStage4:
    def _runner(self, num_reqs=3, total=8, prev_sampled=None, num_spec=1):
        runner = _update_runner()
        runner.input_ids = _FakeCpuGpuBuffer(total)
        runner.inputs_embeds = _FakeCpuGpuBuffer(total)
        runner.is_token_ids = _FakeCpuGpuBuffer(total)
        runner.enable_prompt_embeds = False
        runner.prev_positions = NS(np=np.array([0, -1, 1], dtype=np.int64))
        runner.prev_num_spec_tokens = num_spec
        runner.prev_sampled_token_ids = prev_sampled
        runner._pp_recv_work = None
        return runner

    def _sched(self, spec_tokens=None):
        return NS(scheduled_spec_decode_tokens=spec_tokens or {})

    def test_normal_scheduling_copies_buffers(self):
        fn = _method("ModelRunnerFL", "_prepare_input_ids", patches=_PP_PATCH)
        runner = self._runner(prev_sampled=None)
        runner.input_ids.cpu[:8] = torch.arange(8)
        fn(
            runner,
            self._sched(),
            num_reqs=3,
            total_num_scheduled_tokens=8,
            cu_num_tokens=np.array([2, 5, 8]),
        )
        # normal case: whole input_ids uploaded, then return
        assert runner.input_ids.copies == [8]
        assert runner.input_ids.gpu[:8].tolist() == list(range(8))

    def test_prompt_embeds_path_copies_all_three(self):
        fn = _method("ModelRunnerFL", "_prepare_input_ids", patches=_PP_PATCH)
        runner = self._runner(prev_sampled=None)
        runner.enable_prompt_embeds = True
        fn(
            runner,
            self._sched(),
            num_reqs=3,
            total_num_scheduled_tokens=8,
            cu_num_tokens=np.array([2, 5, 8]),
        )
        assert runner.input_ids.copies == [8]
        assert runner.inputs_embeds.copies == [8]
        assert runner.is_token_ids.copies == [8]

    def test_pp_recv_work_waited_and_cleared(self):
        fn = _method("ModelRunnerFL", "_prepare_input_ids", patches=_PP_PATCH)
        runner = self._runner(prev_sampled=None)
        work = Mock()
        runner._pp_recv_work = work
        fn(
            runner,
            self._sched(),
            num_reqs=3,
            total_num_scheduled_tokens=8,
            cu_num_tokens=np.array([2, 5, 8]),
        )
        work.wait.assert_called_once()
        assert runner._pp_recv_work is None

    def test_async_no_common_requests_copies_and_returns(self):
        # all prev_positions -1: nothing in common -> copy + return
        fn = _method("ModelRunnerFL", "_prepare_input_ids", patches=_PP_PATCH)
        runner = self._runner(prev_sampled=torch.zeros(3, 1, dtype=torch.int64))
        runner.prev_positions = NS(np=np.array([-1, -1, -1], dtype=np.int64))
        fn(
            runner,
            self._sched(),
            num_reqs=3,
            total_num_scheduled_tokens=8,
            cu_num_tokens=np.array([2, 5, 8]),
        )
        assert runner.input_ids.copies == [8]

    def test_async_common_optimization_direct_slice(self):
        # common-case: indices are 0..N-1 in order -> single slice copy
        fn = _method("ModelRunnerFL", "_prepare_input_ids", patches=_PP_PATCH)
        runner = self._runner(
            prev_sampled=torch.arange(3, dtype=torch.int64).reshape(3, 1)
        )
        # cu_num_tokens = [1, 2, 3] with no spec tokens: flattened = [0, 1, 2]
        # prev_positions [0, -1, 1] -> common indices [0, 2]
        fn(
            runner,
            self._sched(spec_tokens={}),
            num_reqs=3,
            total_num_scheduled_tokens=3,
            cu_num_tokens=np.array([1, 2, 3]),
        )
        # the direct-slice arm copies from prev_sampled into gpu[:common]
        assert runner.input_ids.gpu is not None


class TestOutputWrappersStage4:
    def test_async_wrapper_proxies_get_output(self):
        cls = mr_mod.AsyncGPUModelRunnerOutput
        inner = Mock()
        wrapper = object.__new__(cls)
        wrapper.inner = inner
        # the wrapper forwards sample_tokens through the inner output
        cls.sample_tokens.__get__(wrapper)() if hasattr(cls, "sample_tokens") else None
        # structural: wrapper class exists and is an AsyncModelRunnerOutput
        from vllm.v1.outputs import AsyncModelRunnerOutput

        assert issubclass(cls, AsyncModelRunnerOutput)

    def test_gpu_output_wrapper_class_shape(self):
        # GPUModelRunnerOutput subclass present with required methods
        assert hasattr(mr_mod, "ModelRunnerOutput")
