# Copyright (c) 2026 BAAI. All rights reserved.

"""MUSA cudagraph ladder configuration contracts.

``vllm_fl/dispatch/backends/vendor/musa/graph_config.py`` thins the
cudagraph capture ladder so the graphs fit MUSA device memory, and lists
the MCCL collectives that must run eagerly between captured regions.
``append_collective_splitting_ops`` and
``limit_cudagraph_capture_sizes`` were already exercised indirectly
through the platform configuration tests; the two fallback branches of
``thin_cudagraph_capture_sizes`` never ran: the evenly-sampled ladder for
inputs without a usable power-of-two ladder, and the downsample that
keeps at most ``MUSA_MAX_CUDAGRAPH_CAPTURE_SIZES`` entries. This module
drives the three functions directly and pins:

* appending the five c10d collectives into an empty list, skipping
  entries already present (a pre-existing tuple entry is not
  duplicated, and an idempotent second call adds nothing);
* the fallback sampler on a 15-size odd ladder with no power of two:
  ``count = 10``, ``step = 1.5`` picks indices ``0, 1, 3, 4, 6, 7, 9,
  10, 12, 13``, appends the missing largest size (31), then downsamples
  the 11 entries back to 10 — hand-derived end to end;
* the largest-size append for a short power-of-two ladder
  (``[1, 2, 4, 8, 9]``);
* vLLM's default 51-size ladder reduces to exactly the ten power-of-two
  capture sizes ``[1, 2, 4, 8, 16, 32, 64, 128, 256, 512]``;
* ``limit_cudagraph_capture_sizes`` leaves short ladders (and configs
  without a ladder) untouched, and writes the thinned ladder back into
  the compilation config.

The module is pure Python (``graph_config`` imports nothing beyond
``typing``), so it is collected and runs unchanged on every platform's
unit job — the same convention as the platform-neutral vendor coverage
files. No skip gates are needed.
"""

from types import SimpleNamespace

from vllm_fl.dispatch.backends.vendor.musa.graph_config import (
    MUSA_COLLECTIVE_SPLITTING_OPS,
    MUSA_MAX_CUDAGRAPH_CAPTURE_SIZES,
    append_collective_splitting_ops,
    limit_cudagraph_capture_sizes,
    thin_cudagraph_capture_sizes,
)

# vLLM 0.32 default piecewise ladder (51 sizes).
_DEFAULT_VLLM_LADDER = [
    1,
    2,
    4,
    8,
    *range(16, 257, 8),
    *range(272, 513, 16),
]


def test_append_collective_splitting_ops_appends_all_five():
    splitting_ops: list[str] = []

    assert append_collective_splitting_ops(splitting_ops) is True

    assert splitting_ops == list(MUSA_COLLECTIVE_SPLITTING_OPS)
    # The tuple is the contract the platform tests pin; keep it distinct
    # and stable.
    assert len(set(MUSA_COLLECTIVE_SPLITTING_OPS)) == 5

    # Idempotent: every entry is already present, nothing is added and
    # the caller learns the list was not modified.
    assert append_collective_splitting_ops(splitting_ops) is False
    assert splitting_ops == list(MUSA_COLLECTIVE_SPLITTING_OPS)


def test_append_collective_splitting_ops_fills_only_missing_entries():
    splitting_ops = ["_c10d_functional::all_reduce"]

    assert append_collective_splitting_ops(splitting_ops) is True

    # The pre-existing entry is itself part of the tuple, so it stays
    # first without being duplicated; only the four missing entries
    # follow it.
    assert splitting_ops == [
        "_c10d_functional::all_reduce",
        "_c10d_functional::all_reduce_",
        "_c10d_functional::reduce_scatter",
        "_c10d_functional::all_gather_into_tensor",
        "_c10d_functional::wait_tensor",
    ]


def test_thin_cudagraph_capture_sizes_samples_odd_ladder_end_to_end():
    # No power of two anywhere: the ladder fallback must sample the range
    # evenly instead (count=10, step=1.5 -> indices 0,1,3,4,6,7,9,10,12,
    # 13 -> 3,5,9,11,15,17,21,23,27,29), append the missing largest size
    # 31, then downsample the 11 entries back to at most 10 (keeping
    # indices 0,1,2,3,4,6,7,8,9 plus the largest).
    odds = list(range(3, 32, 2))

    kept = thin_cudagraph_capture_sizes(odds)

    assert kept == [3, 5, 9, 11, 15, 21, 23, 27, 29, 31]
    assert len(kept) <= MUSA_MAX_CUDAGRAPH_CAPTURE_SIZES


def test_thin_cudagraph_capture_sizes_appends_largest_size():
    # Four powers of two skip the fallback; the largest size 9 is not a
    # power of two and must still be captured.
    assert thin_cudagraph_capture_sizes([1, 2, 4, 8, 9]) == [1, 2, 4, 8, 9]


def test_thin_cudagraph_capture_sizes_keeps_power_of_two_ladder():
    assert thin_cudagraph_capture_sizes(_DEFAULT_VLLM_LADDER) == [
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
        256,
        512,
    ]


def test_limit_cudagraph_capture_sizes_leaves_short_ladders_alone():
    config = SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4])

    assert limit_cudagraph_capture_sizes(config) is None
    assert config.cudagraph_capture_sizes == [1, 2, 4]

    # A config without any ladder attribute also stays untouched.
    assert limit_cudagraph_capture_sizes(SimpleNamespace()) is None


def test_limit_cudagraph_capture_sizes_thins_and_updates_config():
    config = SimpleNamespace(cudagraph_capture_sizes=list(_DEFAULT_VLLM_LADDER))

    kept = limit_cudagraph_capture_sizes(config)

    assert kept is not None
    assert config.cudagraph_capture_sizes == kept
    assert kept == [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    assert len(kept) <= MUSA_MAX_CUDAGRAPH_CAPTURE_SIZES
