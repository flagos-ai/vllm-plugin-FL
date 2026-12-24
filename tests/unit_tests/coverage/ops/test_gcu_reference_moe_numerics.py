# Copyright (c) 2026 BAAI. All rights reserved.

"""Numerical contracts for the GCU reference-MoE routing replacements.

``vllm_fl/dispatch/backends/vendor/gcu/impl/reference_moe.py`` rewrites the
vendor-neutral reference MoE routing helpers so that every routing index
tensor stays int32 and the per-expert counts are accumulated in
4096-column chunks. The routing contract itself must not change, so every
case below derives the expected ``sorted_ids`` / ``expert_ids`` /
``num_tokens_post_padded`` triple from an independent plain-Python bucket
sort, and the ``topk_softmax_gcu`` outputs from an independent fp64
softmax plus a descending selection. The GCU outputs are additionally
compared against the pristine reference backend implementation for
parity. The patch installer is exercised on its happy path only; the
failure rollback already has a dedicated test elsewhere.
"""

import builtins
import importlib.util
import logging
import math
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_GCU_SOURCE = (
    _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/impl/reference_moe.py"
)
_REFERENCE_BACKEND_SOURCE = (
    _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/reference/reference.py"
)
_REFERENCE_IMPL_SOURCE = (
    _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/reference/impl/fused_moe.py"
)

_LOADED = False


def _load_under_test():
    """Load ``reference_moe`` under test once, at test time."""
    global _LOADED, gcu_reference_moe
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location(
        "gcu_reference_moe_numerics_under_test", _GCU_SOURCE
    )
    gcu_reference_moe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gcu_reference_moe)
    _LOADED = True


@pytest.fixture(autouse=True)
def _unapplied_patch_state(monkeypatch):
    """Give every test a fresh, restorable patch-state dictionary."""
    _load_under_test()
    monkeypatch.setattr(gcu_reference_moe, "_PATCH_STATE", {"applied": False})


@contextmanager
def _captured_logger_records(logger):
    """Capture INFO+ logger output with a temporary handler and level.

    Both the handler and the logger level are restored on exit.
    """
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def _reference_align(
    topk_ids,
    block_size,
    num_experts,
    expert_map=None,
    pad_sorted_ids=False,
    ignore_invalid_experts=False,
):
    """Independent bucket sort and padding oracle over plain Python lists.

    Valid slots are routed to the bucket of their (mapped) expert id, each
    bucket is padded to a multiple of ``block_size``, and the block owners
    are derived from the cumulative bucket offsets by hand.
    """
    flat = [int(value) for value in topk_ids.reshape(-1).tolist()]
    num_slots = len(flat)
    map_values = (
        None if expert_map is None else [int(value) for value in expert_map.tolist()]
    )
    raw_bound = num_experts if map_values is None else len(map_values)

    kept = []
    for position, expert in enumerate(flat):
        if not 0 <= expert < raw_bound:
            continue
        if map_values is not None and ignore_invalid_experts:
            local = map_values[expert]
            if not 0 <= local < num_experts:
                continue
            kept.append((local, position))
        else:
            kept.append((expert, position))

    counts = [0] * num_experts
    for bucket, _ in kept:
        counts[bucket] += 1
    padded = [(count + block_size - 1) // block_size * block_size for count in counts]
    offsets = []
    running = 0
    for size in padded:
        offsets.append(running)
        running += size
    ends = [offsets[e] + padded[e] for e in range(num_experts)]
    total = sum(padded)
    if pad_sorted_ids:
        total = (total + block_size - 1) // block_size * block_size

    bound = num_slots + num_experts * (block_size - 1) + 1
    bound = (bound + block_size - 1) // block_size * block_size
    sorted_ids = [num_slots] * bound
    ranks = [0] * num_experts
    for bucket, position in kept:
        sorted_ids[offsets[bucket] + ranks[bucket]] = position
        ranks[bucket] += 1

    expert_ids = []
    for block in range(bound // block_size):
        block_start = block * block_size
        owner = -1
        if block_start < total:
            for e in range(num_experts):
                if offsets[e] <= block_start < ends[e]:
                    owner = e
                    break
        if owner >= 0 and map_values is not None and not ignore_invalid_experts:
            owner = map_values[owner]
        expert_ids.append(owner)
    return sorted_ids, expert_ids, total


def _assert_align_matches_reference(
    topk_ids,
    block_size,
    num_experts,
    expert_map=None,
    pad_sorted_ids=False,
    ignore_invalid_experts=False,
):
    expected_sorted, expected_experts, expected_total = _reference_align(
        topk_ids,
        block_size,
        num_experts,
        expert_map=expert_map,
        pad_sorted_ids=pad_sorted_ids,
        ignore_invalid_experts=ignore_invalid_experts,
    )
    sorted_ids, expert_ids, num_tokens_post_padded = (
        gcu_reference_moe.moe_align_block_size_gcu(
            None,
            topk_ids,
            block_size,
            num_experts,
            expert_map=expert_map,
            pad_sorted_ids=pad_sorted_ids,
            ignore_invalid_experts=ignore_invalid_experts,
        )
    )
    assert sorted_ids.dtype == torch.int32
    assert expert_ids.dtype == torch.int32
    assert num_tokens_post_padded.dtype == torch.int32
    assert torch.equal(sorted_ids, torch.tensor(expected_sorted, dtype=torch.int32))
    assert torch.equal(expert_ids, torch.tensor(expected_experts, dtype=torch.int32))
    assert torch.equal(
        num_tokens_post_padded, torch.tensor([expected_total], dtype=torch.int32)
    )
    return sorted_ids, expert_ids, num_tokens_post_padded


def test_align_sorts_slots_drops_invalid_ids_and_pads_per_expert():
    topk_ids = torch.tensor([[0, -1], [3, 3]], dtype=torch.int64)

    sorted_ids, expert_ids, num_tokens_post_padded = (
        gcu_reference_moe.moe_align_block_size_gcu(None, topk_ids, 2, 4)
    )

    # Hand-derived expectation. Flat ids are [0, -1, 3, 3]: the -1 row is
    # padding. Bucket 0 receives slot 0, bucket 3 receives slots 2 and 3;
    # each bucket is padded to one block of 2. The static buffer bound is
    # round_up(4 + 4 * (2 - 1) + 1, 2) == 10 and the padding sentinel is
    # the slot count 4.
    assert torch.equal(
        sorted_ids, torch.tensor([0, 4, 2, 3, 4, 4, 4, 4, 4, 4], dtype=torch.int32)
    )
    assert torch.equal(expert_ids, torch.tensor([0, 3, -1, -1, -1], dtype=torch.int32))
    assert torch.equal(num_tokens_post_padded, torch.tensor([4], dtype=torch.int32))
    assert tuple(sorted_ids.shape) == (10,)
    assert tuple(expert_ids.shape) == (5,)
    assert tuple(num_tokens_post_padded.shape) == (1,)
    assert sorted_ids.dtype == torch.int32
    assert expert_ids.dtype == torch.int32
    assert num_tokens_post_padded.dtype == torch.int32


@pytest.mark.parametrize(
    ("num_tokens", "topk", "num_experts", "block_size", "pad_sorted_ids", "ids_dtype"),
    [
        (6, 3, 5, 4, False, torch.int64),
        (11, 2, 3, 1, True, torch.int32),
        (17, 4, 7, 8, True, torch.int64),
        (9, 1, 2, 4, False, torch.int32),
    ],
)
def test_align_matches_independent_bucket_reference(
    num_tokens, topk, num_experts, block_size, pad_sorted_ids, ids_dtype
):
    generator = torch.Generator().manual_seed(11)
    topk_ids = torch.randint(
        0, num_experts + 2, (num_tokens, topk), generator=generator
    ).to(ids_dtype)
    # Seed the screening branches: a padded -1 row plus a clearly negative
    # id; the randint range already includes out-of-range experts.
    flat = topk_ids.view(-1)
    flat[0] = -1
    flat[-1] = -7

    sorted_ids, _, num_tokens_post_padded = _assert_align_matches_reference(
        topk_ids, block_size, num_experts, pad_sorted_ids=pad_sorted_ids
    )

    total = int(num_tokens_post_padded.item())
    assert total % block_size == 0
    # From the functional alignment contract: the active prefix holds each
    # routed slot exactly once, padded with the slot-count sentinel. The
    # routed set is exactly the set of in-range, non-negative positions.
    routed = (flat >= 0) & (flat < num_experts)
    expected_positions = torch.nonzero(routed).reshape(-1)
    active = sorted_ids[:total].to(torch.int64)
    kept = active[active < num_tokens * topk]
    assert torch.equal(torch.sort(kept).values, expected_positions)
    assert int((active == num_tokens * topk).sum()) == total - kept.numel()
    assert sorted_ids.numel() % block_size == 0


def test_align_accumulates_counts_across_the_4096_column_chunks():
    # num_tokens * topk == 4200 forces two chunk iterations of the chunked
    # per-expert count accumulation; the plain full-vector oracle proves
    # the chunked sum equals the single reduction.
    num_tokens, topk, num_experts, block_size = 525, 8, 13, 16
    assert num_tokens * topk > 4096
    generator = torch.Generator().manual_seed(23)
    topk_ids = torch.randint(
        0, num_experts + 1, (num_tokens, topk), generator=generator
    )
    _assert_align_matches_reference(topk_ids, block_size, num_experts)


def test_align_remaps_expert_ids_after_global_bucketing():
    # Without the ignore flag the buckets stay global and only the returned
    # block experts are pushed through the map; global ids beyond the map
    # (the 9 below) are dropped.
    expert_map = torch.tensor([1, -1, 0, 2, -1], dtype=torch.int32)
    topk_ids = torch.tensor([[0, 1], [2, 4], [9, 0], [1, 2]])
    _, expert_ids, _ = _assert_align_matches_reference(
        topk_ids, 4, 5, expert_map=expert_map
    )
    # Tokens routed to global experts 1 and 4 still occupy their buckets,
    # so their blocks exist but carry the mapped -1 owner.
    active = expert_ids[expert_ids >= 0].tolist() + [-1] * int((expert_ids == -1).sum())
    assert -1 in active
    assert 1 in active or 0 in active


def test_align_ignore_invalid_experts_drops_unowned_and_out_of_range_ids():
    # Six global experts, this rank owns local experts 0..2. Map entries
    # -1 belong to another rank; the stale 7 lands outside the local
    # expert count and must be dropped while bucketing.
    expert_map = torch.tensor([0, 1, 2, -1, 7, -1], dtype=torch.int64)
    topk_ids = torch.tensor([[0, 3], [4, 1], [5, 2], [3, 0], [1, 2]])
    _assert_align_matches_reference(
        topk_ids, 2, 3, expert_map=expert_map, ignore_invalid_experts=True
    )


def test_align_with_every_token_dropped_returns_empty_alignment():
    expert_map = torch.tensor([-1, -1], dtype=torch.int32)
    topk_ids = torch.tensor([[0, 1], [1, 0]])

    sorted_ids, expert_ids, num_tokens_post_padded = (
        gcu_reference_moe.moe_align_block_size_gcu(
            None,
            topk_ids,
            2,
            2,
            expert_map=expert_map,
            ignore_invalid_experts=True,
        )
    )

    # Hand-derived: no token survives, so the total is zero and every block
    # is inactive; the buffer bound is round_up(4 + 2 + 1, 2) == 8.
    assert torch.equal(num_tokens_post_padded, torch.tensor([0], dtype=torch.int32))
    assert torch.equal(expert_ids, torch.tensor([-1, -1, -1, -1], dtype=torch.int32))
    assert torch.equal(sorted_ids, torch.full((8,), 4, dtype=torch.int32))


def _softmax_fp64(row):
    peak = max(row)
    exps = [math.exp(value - peak) for value in row]
    total = sum(exps)
    return [value / total for value in exps]


def _reference_topk(gating_rows, top_k, correction_bias, renormalize):
    """Independent fp64 softmax and descending-selection oracle."""
    all_weights = []
    all_indices = []
    for row in gating_rows:
        probabilities = _softmax_fp64(row)
        if correction_bias is None:
            selection = probabilities
        else:
            selection = [
                probability + bias
                for probability, bias in zip(probabilities, correction_bias)
            ]
        order = sorted(range(len(row)), key=lambda j: (-selection[j], j))[:top_k]
        weights = [probabilities[j] for j in order]
        if renormalize:
            scale = sum(weights)
            weights = [weight / scale for weight in weights]
        all_indices.append(order)
        all_weights.append(weights)
    return all_weights, all_indices


_GATING_ROWS = [
    [2.0, 0.5, -1.0, 0.25],
    [0.0, 3.0, 1.0, -2.0],
    [-0.5, -1.0, 0.5, 2.5],
]
_CORRECTION_BIAS = [0.25, -0.5, 0.0, 0.75]


def _call_topk_softmax(gating_rows, top_k, *, renormalize, bias, slot_dtype):
    gating = torch.tensor(gating_rows, dtype=torch.float32)
    num_tokens = gating.shape[0]
    weights = torch.full((num_tokens, top_k), -3.0, dtype=torch.float32)
    indices = torch.full((num_tokens, top_k), -5, dtype=torch.int64)
    slots = torch.full((num_tokens, top_k), -7, dtype=slot_dtype)
    returned = gcu_reference_moe.topk_softmax_gcu(
        weights,
        indices,
        slots,
        gating,
        renormalize=renormalize,
        e_score_correction_bias=(
            None if bias is None else torch.tensor(bias, dtype=torch.float32)
        ),
    )
    assert returned[0] is weights
    assert returned[1] is indices
    return weights, indices, slots


def test_topk_softmax_without_bias_takes_weights_straight_from_selection():
    weights, indices, _ = _call_topk_softmax(
        _GATING_ROWS, 2, renormalize=False, bias=None, slot_dtype=torch.int64
    )
    expected_weights, expected_indices = _reference_topk(_GATING_ROWS, 2, None, False)
    torch.testing.assert_close(
        weights,
        torch.tensor(expected_weights, dtype=torch.float32),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.equal(indices, torch.tensor(expected_indices, dtype=torch.int64))


def test_topk_softmax_correction_bias_shifts_selection_not_weights():
    weights, indices, _ = _call_topk_softmax(
        _GATING_ROWS,
        2,
        renormalize=False,
        bias=_CORRECTION_BIAS,
        slot_dtype=torch.int64,
    )
    expected_weights, expected_indices = _reference_topk(
        _GATING_ROWS, 2, _CORRECTION_BIAS, False
    )
    torch.testing.assert_close(
        weights,
        torch.tensor(expected_weights, dtype=torch.float32),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.equal(indices, torch.tensor(expected_indices, dtype=torch.int64))
    # The fixture must discriminate the biased selection: the oracle's
    # biased order differs from its plain order, while the written weights
    # stay the unbiased probabilities at the selected experts.
    _, plain_indices = _reference_topk(_GATING_ROWS, 2, None, False)
    assert expected_indices != plain_indices


@pytest.mark.parametrize("correction_bias", [None, _CORRECTION_BIAS])
def test_topk_softmax_renormalize_makes_selected_weights_sum_to_one(
    correction_bias,
):
    weights, _, _ = _call_topk_softmax(
        _GATING_ROWS,
        2,
        renormalize=True,
        bias=correction_bias,
        slot_dtype=torch.int64,
    )
    expected_weights, _ = _reference_topk(_GATING_ROWS, 2, correction_bias, True)
    torch.testing.assert_close(
        weights,
        torch.tensor(expected_weights, dtype=torch.float32),
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(len(_GATING_ROWS)),
        rtol=1e-5,
        atol=1e-6,
    )


def test_topk_softmax_matches_reference_on_a_random_batch():
    generator = torch.Generator().manual_seed(41)
    gating = torch.randn(17, 8, generator=generator)
    gating_rows = gating.tolist()
    weights = torch.zeros(17, 4)
    indices = torch.zeros(17, 4, dtype=torch.int64)
    slots = torch.zeros(17, 4, dtype=torch.int64)
    gcu_reference_moe.topk_softmax_gcu(
        weights, indices, slots, gating, renormalize=True
    )
    expected_weights, expected_indices = _reference_topk(gating_rows, 4, None, True)
    torch.testing.assert_close(
        weights,
        torch.tensor(expected_weights, dtype=torch.float32),
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.equal(indices, torch.tensor(expected_indices, dtype=torch.int64))


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_topk_softmax_slot_map_is_token_major_and_widens_to_int64(slot_dtype):
    gating_rows = [
        [0.2, -0.4, 1.7],
        [1.1, 0.3, -0.2],
        [-0.8, 2.2, 0.4],
        [0.9, -1.3, 0.0],
        [2.5, -0.1, 0.6],
    ]
    num_tokens, top_k = 5, 3

    _, _, slots = _call_topk_softmax(
        gating_rows,
        top_k,
        renormalize=False,
        bias=None,
        slot_dtype=slot_dtype,
    )

    # Hand-derived slot-major layout: slot (i, k) maps to i + k * tokens.
    expected = [[i + k * num_tokens for k in range(top_k)] for i in range(num_tokens)]
    assert torch.equal(slots, torch.tensor(expected, dtype=slot_dtype))
    assert slots.dtype == slot_dtype


def _load_pristine_reference_backend(monkeypatch):
    real_import = builtins.__import__

    class _Backend:
        pass

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm_fl.dispatch.backends.base":
            return SimpleNamespace(Backend=_Backend)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    spec = importlib.util.spec_from_file_location(
        "pristine_reference_backend_parity_under_test", _REFERENCE_BACKEND_SOURCE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("topk_ids", "block_size", "num_experts", "expert_map", "ignore_invalid_experts"),
    [
        # Duplicated ids, a padded -1 row and an out-of-range 9.
        (
            torch.tensor([[0, -1], [2, 2], [9, 0], [2, 0]]),
            4,
            4,
            None,
            False,
        ),
        # Remap mode: buckets stay global, block experts go through the map
        # (global experts 1 and 4 are owned by another rank).
        (
            torch.tensor([[0, 1], [2, 4], [1, 3]]),
            4,
            5,
            torch.tensor([1, -1, 0, 2, -1], dtype=torch.int64),
            False,
        ),
        # Drop mode: ids mapped to -1 or past the local expert count are
        # dropped while bucketing.
        (
            torch.tensor([[0, 3], [4, 1], [5, 2], [3, 0]]),
            2,
            3,
            torch.tensor([0, 1, 2, -1, 7, -1], dtype=torch.int32),
            True,
        ),
    ],
)
def test_align_parity_with_pristine_reference_backend(
    monkeypatch,
    topk_ids,
    block_size,
    num_experts,
    expert_map,
    ignore_invalid_experts,
):
    pristine = _load_pristine_reference_backend(monkeypatch)
    expected = pristine.ReferenceBackend.moe_align_block_size(
        None,
        topk_ids,
        block_size,
        num_experts,
        expert_map=expert_map,
        ignore_invalid_experts=ignore_invalid_experts,
    )
    actual = gcu_reference_moe.moe_align_block_size_gcu(
        None,
        topk_ids,
        block_size,
        num_experts,
        expert_map=expert_map,
        ignore_invalid_experts=ignore_invalid_experts,
    )
    for pristine_output, gcu_output in zip(expected, actual):
        assert pristine_output.dtype == gcu_output.dtype
        assert torch.equal(pristine_output, gcu_output)


def test_topk_softmax_parity_with_pristine_reference_implementation():
    spec = importlib.util.spec_from_file_location(
        "pristine_reference_impl_parity_under_test", _REFERENCE_IMPL_SOURCE
    )
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)

    gating = torch.tensor(_GATING_ROWS, dtype=torch.float32)
    bias = torch.tensor(_CORRECTION_BIAS, dtype=torch.float32)
    for renormalize in (False, True):
        for correction in (None, bias):
            gcu_weights = torch.zeros(3, 2)
            gcu_indices = torch.zeros(3, 2, dtype=torch.int64)
            gcu_slots = torch.zeros(3, 2, dtype=torch.int64)
            pristine_weights = torch.full((3, 2), -9.0)
            pristine_indices = torch.full((3, 2), -9, dtype=torch.int64)
            pristine_slots = torch.full((3, 2), -9, dtype=torch.int64)
            gcu_reference_moe.topk_softmax_gcu(
                gcu_weights,
                gcu_indices,
                gcu_slots,
                gating,
                renormalize=renormalize,
                e_score_correction_bias=correction,
            )
            pristine.topk_softmax(
                pristine_weights,
                pristine_indices,
                pristine_slots,
                gating,
                renormalize,
                correction,
            )
            assert torch.equal(gcu_weights, pristine_weights)
            assert torch.equal(gcu_indices, pristine_indices)
            assert torch.equal(gcu_slots, pristine_slots)


def test_apply_patch_installs_gcu_variants_and_is_idempotent(monkeypatch):
    class _ReferenceBackend:
        @staticmethod
        def moe_align_block_size(*args, **kwargs):
            raise AssertionError("pristine method must be replaced")

    reference_module = SimpleNamespace(ReferenceBackend=_ReferenceBackend)
    impl_module = SimpleNamespace(
        topk_softmax=lambda *args, **kwargs: pytest.fail(
            "pristine implementation must be replaced"
        )
    )
    router_module = SimpleNamespace(_has_native_moe_topk=lambda: True)
    imports = []
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        imports.append(name)
        if name == "vllm_fl.dispatch.backends.reference":
            return SimpleNamespace(reference=reference_module)
        if name == "vllm_fl.dispatch.backends.reference.impl":
            return SimpleNamespace(fused_moe=impl_module)
        if name == "vllm_fl.ops.fused_moe":
            return SimpleNamespace(router=router_module)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with _captured_logger_records(gcu_reference_moe.logger) as stream:
        gcu_reference_moe.apply_reference_moe_gcu_patch()
        installed = (
            _ReferenceBackend.moe_align_block_size,
            impl_module.topk_softmax,
            router_module._has_native_moe_topk,
        )
        gcu_reference_moe.apply_reference_moe_gcu_patch()

    assert _ReferenceBackend.moe_align_block_size is (
        gcu_reference_moe.moe_align_block_size_gcu
    )
    assert impl_module.topk_softmax is gcu_reference_moe.topk_softmax_gcu
    assert router_module._has_native_moe_topk() is False
    assert installed == (
        gcu_reference_moe.moe_align_block_size_gcu,
        gcu_reference_moe.topk_softmax_gcu,
        router_module._has_native_moe_topk,
    )
    assert imports == [
        "vllm_fl.dispatch.backends.reference",
        "vllm_fl.dispatch.backends.reference.impl",
        "vllm_fl.ops.fused_moe",
    ]
    assert gcu_reference_moe._PATCH_STATE["applied"] is True
    log_text = stream.getvalue()
    assert "Patched reference MoE backend for GCU" in log_text
    assert log_text.count("Patched reference MoE backend for GCU") == 1
