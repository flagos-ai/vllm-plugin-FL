"""Exercise the MiniCPM async hook against the installed vLLM output class."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_fl.worker.step_prep import _make_async_output_init


@pytest.mark.gpu
@pytest.mark.parametrize("with_nan_counts", [False, True])
@pytest.mark.parametrize("keyword_call", [False, True])
def test_async_output_can_be_consumed(with_nan_counts, keyword_call, backend):
    # This hook uses CUDA streams on NVIDIA and the CUDA-shaped Iluvatar/MetaX
    # runtimes. A generic gpu marker also selects NPU/MUSA/GCU accelerators.
    if backend not in {"nvidia", "tianshu", "metax"}:
        pytest.skip("Requires a supported CUDA stream runtime")
    if not torch.cuda.is_available():
        pytest.skip("Requires an available CUDA stream runtime")

    # Other vendors need not provide the upstream CUDA runner at collection.
    from vllm.v1.worker.gpu_model_runner import AsyncGPUModelRunnerOutput

    original = AsyncGPUModelRunnerOutput.__init__
    if "num_nans" not in inspect.signature(original).parameters:
        pytest.skip("upstream does not expose NaN tracking")
    wrapped = _make_async_output_init(original)
    obj = AsyncGPUModelRunnerOutput.__new__(AsyncGPUModelRunnerOutput)
    output = SimpleNamespace(req_id_to_index={"request": 0})
    values = dict(
        model_runner_output=output,
        sampled_token_ids=torch.tensor([[42]], device="cuda"),
        logprobs_tensors=None,
        invalid_req_indices=[],
        async_output_copy_stream=torch.cuda.Stream(),
        vocab_size=130560,
        check_ep_fault=False,
        num_nans=torch.tensor([0], device="cuda") if with_nan_counts else None,
    )
    if keyword_call:
        wrapped(obj, **values)
    else:
        wrapped(obj, *values.values())
    result = obj.get_output()
    assert result.sampled_token_ids == [[42]]
    if with_nan_counts:
        assert result.num_nans_in_logits == {"request": 0}


def test_diagnostic_options_delegate_unchanged():
    def original(
        self,
        model_runner_output,
        sampled_token_ids,
        logprobs_tensors,
        invalid_req_indices,
        async_output_copy_stream,
        vocab_size,
        check_ep_fault=False,
        num_nans=None,
    ):
        recorder(check_ep_fault=check_ep_fault, num_nans=num_nans)

    recorder = Mock()
    hook = _make_async_output_init(original)
    sentinel = object()
    hook(
        object(),
        None,
        torch.zeros((1, 1)),
        None,
        [],
        None,
        130560,
        check_ep_fault=True,
        num_nans=sentinel,
    )
    recorder.assert_called_once_with(check_ep_fault=True, num_nans=sentinel)


def test_legacy_routed_experts_delegate_unchanged():
    def original(
        self,
        model_runner_output,
        sampled_token_ids,
        logprobs_tensors,
        invalid_req_indices,
        async_output_copy_stream,
        vocab_size,
        routed_experts=None,
    ):
        recorder(routed_experts)

    recorder = Mock()
    hook = _make_async_output_init(original)
    experts = object()
    hook(
        object(),
        None,
        torch.zeros((1, 1)),
        None,
        [],
        None,
        130560,
        routed_experts=experts,
    )
    recorder.assert_called_once_with(experts)
