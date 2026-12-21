# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU and LPU contracts for the EVAS V2 sampler replacement."""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches import sampler
from vllm_fl.dispatch.backends.vendor.evas.patches.sampler import (
    _DRAFT_NOISE_SALT,
    _device_argmax,
    _gumbel_sample_lpu,
    _mix_seed,
    _per_token,
)


def _require_lpu():
    from tests.utils.device_utils import get_backend, is_accelerator_available

    if get_backend() != "evas" or not is_accelerator_available():
        pytest.skip("requires an LPU device")


def test_device_argmax_fallback_returns_none(monkeypatch):
    monkeypatch.setattr(sampler, "_FG_ARGMAX", False)
    assert _device_argmax(torch.zeros(2, 3)) is None

    def boom(logits, dim=-1):
        raise RuntimeError("argmax unavailable")

    monkeypatch.setattr(sampler, "_FG_ARGMAX", boom)
    assert _device_argmax(torch.zeros(2, 3)) is None


def test_per_token_reuses_host_mapping():
    values = torch.tensor([0.5, 1.5, 2.5])
    mapping = torch.tensor([2, 0, 2, 1])
    mapping_host = mapping.cpu().long()
    got = _per_token(values, mapping, mapping_host)
    assert got.tolist() == [2.5, 0.5, 2.5, 1.5]
    assert _per_token(values, mapping).tolist() == got.tolist()


def test_mix_seed_separates_draft_stream():
    assert _mix_seed(123, 7, False) != _mix_seed(123, 7, True)
    assert _mix_seed(123, 7, True) == _mix_seed(123, 7 + _DRAFT_NOISE_SALT, False)


def test_gumbel_sample_greedy_rows_match_argmax():
    logits = torch.tensor([[1.0, 3.0, 2.0], [5.0, 0.0, 4.0]])
    sampled = _gumbel_sample_lpu(
        logits,
        torch.tensor([0, 1]),
        torch.tensor([0.0, 0.0]),
        torch.tensor([42, 43]),
        torch.tensor([0, 0]),
        apply_temperature=False,
        is_drafting=False,
    )
    assert sampled.tolist() == [1, 0]
    assert sampled.dtype == torch.int64


def test_gumbel_sample_random_rows_are_deterministic():
    logits = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]])
    args = (
        logits,
        torch.tensor([0, 1]),
        torch.tensor([0.8, 0.8]),
        torch.tensor([7, 7]),
        torch.tensor([3, 5]),
        True,
        False,
    )
    first = _gumbel_sample_lpu(*args)
    second = _gumbel_sample_lpu(*args)
    assert torch.equal(first, second)
    assert first.dtype == torch.int64
    assert all(0 <= int(v) < logits.shape[1] for v in first)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_greedy_argmax_tie_breaking_matches_host(dtype):
    _require_lpu()
    flag_gems = pytest.importorskip("flag_gems")
    dev = torch.zeros(1, device="lpu").device
    logits_cpu = torch.tensor(
        [
            [1.0, 2.0, 2.0, 0.0],
            [3.0, 1.0, 3.0, 2.0],
            [5.0, 5.0, 5.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=dtype,
    )
    expected = logits_cpu.float().argmax(dim=-1)
    logits = logits_cpu.to(dev)
    dev_argmax = flag_gems.argmax(logits, dim=-1).cpu()
    assert torch.equal(dev_argmax, expected), (dtype, dev_argmax, expected)
    sampled = _gumbel_sample_lpu(
        logits,
        torch.arange(4, dtype=torch.int64, device=dev),
        torch.zeros(4, device=dev),
        torch.zeros(4, dtype=torch.int64, device=dev),
        torch.zeros(4, dtype=torch.int64, device=dev),
        True,
        False,
    ).cpu()
    assert sampled.dtype == torch.int64
    assert torch.equal(sampled, expected), (dtype, sampled, expected)
