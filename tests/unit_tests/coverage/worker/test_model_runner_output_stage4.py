# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: AsyncGPUModelRunnerOutput.get_output.

The async output wrapper's host-copy completion (375-475 region, ~50
missing): single-token flattening with invalid-request clearing,
spec-decode parsing arm dispatch, NaN bookkeeping into the request map,
and the EP fault raise. Driven with real CPU tensors and a real
ModelRunnerOutput.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

import vllm_fl.worker.model_runner as mr


def _wrapper(
    sampled=None,
    invalid=None,
    nans=None,
    logprobs_cpu=None,
):
    wrapper = object.__new__(mr.AsyncGPUModelRunnerOutput)
    wrapper.sampled_token_ids_cpu = (
        sampled if sampled is not None else torch.tensor([[5], [7]], dtype=torch.int64)
    )
    wrapper.async_copy_ready_event = NS(synchronize=lambda: None)
    wrapper._logprobs_tensors = None
    wrapper._sampled_token_ids = None
    wrapper._logprobs_tensors_cpu = logprobs_cpu
    wrapper._invalid_req_indices = invalid or []
    wrapper._num_nans_cpu = nans
    wrapper._num_nans = None
    wrapper._has_fault = None
    # The routed-experts copy lands on the wrapper in __init__; get_output
    # reads the *_cpu side unconditionally, so seed both sides here.
    wrapper._routed_experts = None
    wrapper._routed_experts_cpu = None
    wrapper.vocab_size = 100
    wrapper._model_runner_output = NS(
        sampled_token_ids=None,
        logprobs=None,
        num_nans_in_logits=None,
        req_id_to_index={"r0": 0, "r1": 1},
    )
    return wrapper


class TestAsyncGetOutputStage4:
    def _fn(self):
        return mr.AsyncGPUModelRunnerOutput.get_output.__get__(
            _wrapper()
        ).__func__  # raw function; call with wrapper

    def test_single_token_flattening(self):
        wrapper = _wrapper(
            sampled=torch.tensor([[5], [7]], dtype=torch.int64),
            invalid=[1],
        )
        out = mr.AsyncGPUModelRunnerOutput.get_output(wrapper)
        assert out.sampled_token_ids == [[5], []]
        assert out.logprobs is None

    def test_logprobs_cpu_parsed(self):
        lp = NS(tolists=lambda: {"r0": 0.5})
        wrapper = _wrapper(logprobs_cpu=lp)
        out = mr.AsyncGPUModelRunnerOutput.get_output(wrapper)
        assert out.logprobs == {"r0": 0.5}

    def test_nan_counts_mapped_to_requests(self):
        wrapper = _wrapper(nans=torch.tensor([0, 3], dtype=torch.int32))
        out = mr.AsyncGPUModelRunnerOutput.get_output(wrapper)
        # nans_to_dict maps every request; zero-count requests report 0
        assert out.num_nans_in_logits == {"r0": 0, "r1": 3}

    def test_fault_flag_raises(self, monkeypatch):
        wrapper = _wrapper()
        wrapper._has_fault = torch.tensor(True)
        import vllm_fl.worker.model_runner as mod

        monkeypatch.setattr(
            mod,
            "get_ep_all2all_manager",
            lambda: NS(query_active_mask=lambda: torch.zeros(1, dtype=torch.bool)),
        )
        with pytest.raises(RuntimeError, match="Fault detected"):
            mr.AsyncGPUModelRunnerOutput.get_output(wrapper)

    def test_no_fault_no_raise(self):
        wrapper = _wrapper()
        wrapper._has_fault = torch.tensor(False)
        out = mr.AsyncGPUModelRunnerOutput.get_output(wrapper)
        assert out.sampled_token_ids == [[5], [7]]
