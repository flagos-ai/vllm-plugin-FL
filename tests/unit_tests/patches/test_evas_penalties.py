# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU and LPU contracts for the device-side EVAS V2 penalties patch."""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches.penalties import apply_penalties


def _require_lpu():
    from tests.utils.device_utils import get_backend, is_accelerator_available

    if get_backend() != "evas" or not is_accelerator_available():
        pytest.skip("requires an LPU device")


def _reference_apply_penalties(
    logits,
    expanded_idx_mapping,
    token_ids,
    expanded_local_pos,
    repetition_penalty,
    frequency_penalty,
    presence_penalty,
    prompt_bin_mask,
    output_bin_counts,
):
    """Previous host implementation kept as the semantic oracle."""
    num_tokens, vocab_size = logits.shape
    mapping = expanded_idx_mapping.cpu().long()
    positions = expanded_local_pos.cpu().long()
    repetitions = repetition_penalty.cpu().float()
    frequencies = frequency_penalty.cpu().float()
    presences = presence_penalty.cpu().float()
    words = prompt_bin_mask.cpu().tolist()
    out = logits.cpu().float().clone()
    counts_all = output_bin_counts.cpu().float()
    for token_idx in range(num_tokens):
        req = int(mapping[token_idx])
        repetition = float(repetitions[req])
        frequency = float(frequencies[req])
        presence = float(presences[req])
        if repetition == 1.0 and frequency == 0.0 and presence == 0.0:
            continue
        pos = int(positions[token_idx])
        start = token_idx - pos
        counts = counts_all[req].clone()
        if pos:
            for token in token_ids[start + 1 : start + 1 + pos].cpu().long().tolist():
                counts[token] += 1
        seen = counts > 0
        row = out[token_idx]
        if repetition != 1.0:
            in_prompt = torch.tensor(
                [bool(words[req][t // 32] & (1 << (t % 32))) for t in range(vocab_size)]
            )
            scale = torch.where(
                in_prompt | seen, torch.tensor(repetition), torch.ones(())
            )
            row = row * torch.where(row > 0, 1.0 / scale, scale)
        if frequency:
            row = row - frequency * counts
        if presence:
            row = row - presence * seen.float()
        out[token_idx] = row
    return out.to(logits.dtype)


def _case(dtype=torch.float32, vocab_size=67, seed=11):
    mapping = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 3, 3], dtype=torch.int64)
    positions = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 0, 1], dtype=torch.int32)
    token_ids = torch.tensor(
        [5, 31, 32, 32, 63, 64, 1, 1, vocab_size - 1, 0], dtype=torch.int32
    )
    words = (vocab_size + 31) // 32
    prompt_bin_mask = torch.zeros(4, words, dtype=torch.int32)
    for req in range(4):
        tokens = [0, 31, 32, 63, 64, vocab_size - 1]
        for token in tokens:
            if token >= vocab_size:
                continue
            word = prompt_bin_mask[req, token // 32].item()
            bit = 1 << (token % 32)
            if bit >= 1 << 31:
                bit -= 1 << 32
            prompt_bin_mask[req, token // 32] = word | bit
    output_bin_counts = torch.zeros(4, vocab_size, dtype=torch.int32)
    for req in range(4):
        output_bin_counts[req, 1] = 1 + req
        output_bin_counts[req, 32] = 2
        output_bin_counts[req, vocab_size - 1] = 1
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(len(mapping), vocab_size, generator=gen, dtype=dtype)
    logits[0, 0] = -float("inf")
    logits[2, 5] = -3.5
    repetition = torch.tensor([1.0, 1.2, 0.9, 0.5], dtype=torch.float32)
    frequency = torch.tensor([0.0, 0.1, 0.0, 0.3], dtype=torch.float32)
    presence = torch.tensor([0.0, 0.0, 0.2, 0.4], dtype=torch.float32)
    return (
        logits,
        mapping,
        token_ids,
        positions,
        repetition,
        frequency,
        presence,
        prompt_bin_mask,
        output_bin_counts,
    )


def _to(tensors, device):
    return tuple(t.to(device) for t in tensors)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vocab_size", [67, 129])
def test_apply_penalties_matches_host_reference(dtype, vocab_size):
    args = _case(dtype=dtype, vocab_size=vocab_size)
    expected = _reference_apply_penalties(*args)
    logits = args[0].clone()
    apply_penalties(logits, *args[1:])
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)


def test_apply_penalties_leaves_noop_rows_bitwise_unchanged():
    args = _case()
    logits = args[0].clone()
    noop = list(args)
    noop[4] = torch.ones_like(args[4])
    noop[5] = torch.zeros_like(args[5])
    noop[6] = torch.zeros_like(args[6])
    original = logits.clone()
    apply_penalties(logits, *noop[1:])
    assert torch.equal(logits, original)


def test_apply_penalties_empty_batch_is_a_noop():
    logits = torch.empty(0, 64, dtype=torch.float32)
    mapping = torch.empty(0, dtype=torch.int64)
    token_ids = torch.empty(0, dtype=torch.int32)
    positions = torch.empty(0, dtype=torch.int32)
    scalar = torch.ones(0, dtype=torch.float32)
    masks = torch.zeros(0, 2, dtype=torch.int32)
    counts = torch.zeros(0, 64, dtype=torch.int32)
    apply_penalties(
        logits, mapping, token_ids, positions, scalar, scalar, scalar, masks, counts
    )
    assert logits.shape == (0, 64)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_apply_penalties_matches_host_reference_on_lpu(dtype):
    _require_lpu()
    args = _case(dtype=dtype, vocab_size=151936)
    expected = _reference_apply_penalties(*args)
    logits = args[0].clone()
    dev_args = _to(args, torch.device("lpu"))
    logits_dev = logits.to(torch.device("lpu"))
    mapping, token_ids, positions, *rest = dev_args[1:]
    apply_penalties(
        logits_dev,
        mapping,
        token_ids,
        positions,
        *rest,
    )
    torch.testing.assert_close(logits_dev.cpu(), expected, atol=1e-5, rtol=1e-5)
