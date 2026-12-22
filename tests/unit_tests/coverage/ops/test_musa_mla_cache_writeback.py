# Copyright (c) 2026 BAAI. All rights reserved.

"""MLA cache writeback contracts on real MUSA S5000 tensors.

The CPU-side semantics of ``concat_and_cache_mla``
(``vllm_fl/dispatch/backends/vendor/musa/mla_cache_ops.py``) are pinned by
``tests/unit_tests/test_musa_mla_prefill.py`` (concat rows, padded-slot
skip, quantized-cache rejection) — all with
CPU tensors. What a CPU run cannot prove is the device path: the operator
is a pure PyTorch advanced-index scatter, and on MUSA every kernel behind
that scatter — the boolean-mask gather, the indexed writes and the
on-device ``slot_mapping.to(torch.long)`` conversion — is torch_musa
vendor code. This module therefore re-runs the normal writeback with every
tensor resident on ``musa``:

* every written slot must equal a hand-derived expected row — literal
  constants in the first case, plain-Python arithmetic in the second —
  compared with ``torch.equal``, because the write is a pure copy of
  dyadic values;
* the cache is pre-filled with a ``-777.0`` sentinel and every unselected
  slot — including the rows of padded ``slot_mapping == -1`` tokens and the
  last row a naive negative index would wrap onto — must keep the
  sentinel in every column.

There is deliberately no CPU fallback. The module is skipped on other
platforms' CI jobs and on ad-hoc machines without ``torch_musa`` or a
MUSA device, but the MUSA CI job itself fails hard — never skips green —
when the extension or the device is missing. Each test asserts that the
tensors handed to the operator live on ``musa``, and results are read back
to the host only for the value comparison — the ``.cpu()``-readback
convention of the other device-resident coverage contracts.

Vendor scope: MUSA-only increment under ``tests/unit_tests/coverage/``.
"""

import os

import pytest
import torch

# Vendor-scope gate: every vendor CI job runs the whole
# ``tests/unit_tests`` tree on hardware without a MUSA runtime, so
# non-MUSA platforms must skip this module before its vendor import.
# The MUSA CI job itself is gated hard: with FL_TEST_PLATFORM=musa
# a missing torch_musa or an unavailable device is a collection failure,
# not a skip, so a broken MUSA environment can never pass green. An
# unset FL_TEST_PLATFORM means a direct pytest run, and the torch_musa
# probes below then skip ad-hoc runs on machines without the MUSA
# extension instead of erroring.
_test_platform = os.environ.get("FL_TEST_PLATFORM")
if _test_platform and _test_platform != "musa":
    pytest.skip("MUSA-specific unit tests only run on MUSA", allow_module_level=True)

if _test_platform == "musa":
    import torch_musa  # noqa: F401

    if not torch.musa.is_available():
        raise RuntimeError(
            "FL_TEST_PLATFORM=musa but torch_musa reports no available MUSA device"
        )
else:
    pytest.importorskip("torch_musa")
    if not torch.musa.is_available():
        pytest.skip("No MUSA device available", allow_module_level=True)

from vllm_fl.dispatch.backends.vendor.musa.mla_cache_ops import (
    concat_and_cache_mla,
)

_SENTINEL = -777.0


@pytest.mark.gpu
def test_concat_and_cache_mla_writes_hand_derived_rows_on_musa():
    latent, rope = 4, 2
    # Hand-derived fixture: distinct dyadic values per token, so a swap
    # of rows, a partial write or an off-by-one slot is always visible.
    kv_c_rows = [
        [1.0, -2.0, 3.5, -4.25],
        [0.25, 6.0, -7.5, 8.0],
        [-9.25, 10.5, -11.0, 12.75],
    ]
    k_pe_rows = [
        [[0.5, -0.75]],
        [[1.25, -1.5]],
        [[2.0, -2.25]],
    ]
    # Non-monotonic int32 slots — the operator converts them on device —
    # spread over both cache blocks, with row 7 as the last row overall.
    slots = [5, 0, 7]
    # Expected rows written out by hand as cat(kv_c[token], k_pe[token]).
    expected = {
        5: [1.0, -2.0, 3.5, -4.25, 0.5, -0.75],
        0: [0.25, 6.0, -7.5, 8.0, 1.25, -1.5],
        7: [-9.25, 10.5, -11.0, 12.75, 2.0, -2.25],
    }

    device = torch.device("musa")
    kv_cache = torch.full((2, 4, 1, latent + rope), _SENTINEL, device=device)
    kv_c = torch.tensor(kv_c_rows, dtype=torch.float32, device=device)
    k_pe = torch.tensor(k_pe_rows, dtype=torch.float32, device=device)
    slot_mapping = torch.tensor(slots, dtype=torch.int32, device=device)
    for tensor in (kv_c, k_pe, kv_cache, slot_mapping):
        assert tensor.device.type == "musa"

    concat_and_cache_mla(
        kv_c, k_pe, kv_cache, slot_mapping, "auto", torch.ones(1, device=device)
    )

    assert kv_cache.device.type == "musa"
    rows = kv_cache.view(-1, latent + rope).cpu()
    for slot, expected_row in expected.items():
        assert torch.equal(rows[slot], torch.tensor(expected_row))
    # Every unselected slot keeps the sentinel in every column: the mask
    # of still-sentinel rows must match the slot selection exactly.
    still_sentinel = rows.eq(_SENTINEL).all(dim=-1)
    assert still_sentinel.tolist() == [
        row not in expected for row in range(rows.shape[0])
    ]


@pytest.mark.gpu
def test_concat_and_cache_mla_padded_slots_skip_and_keep_sentinel_on_musa():
    latent, rope = 16, 4
    width = latent + rope
    tokens = 5
    # Two padded tokens carry slot -1; the operator must skip them rather
    # than wrap the Python negative index onto the last cache row. The
    # written slots cross the block boundary of the flat row view.
    slots = [12, -1, 3, 6, -1]
    written = {12, 3, 6}

    def _row(token: int) -> list[float]:
        # Hand-derived row: ascending quarters in the latent half,
        # descending quarters in the rope half — all dyadic, so the copy
        # must be exact.
        return [(token + 1) + 0.25 * j for j in range(latent)] + [
            -0.5 * (token + 1) - 0.25 * r for r in range(rope)
        ]

    device = torch.device("musa")
    kv_cache = torch.full((2, 8, 1, width), _SENTINEL, device=device)
    kv_c = torch.tensor(
        [_row(t)[:latent] for t in range(tokens)],
        dtype=torch.float32,
        device=device,
    )
    k_pe = torch.tensor(
        [[_row(t)[latent:]] for t in range(tokens)],
        dtype=torch.float32,
        device=device,
    )
    slot_mapping = torch.tensor(slots, dtype=torch.int64, device=device)
    for tensor in (kv_c, k_pe, kv_cache, slot_mapping):
        assert tensor.device.type == "musa"

    concat_and_cache_mla(
        kv_c, k_pe, kv_cache, slot_mapping, "auto", torch.ones(1, device=device)
    )

    assert kv_cache.device.type == "musa"
    rows = kv_cache.view(-1, width).cpu()
    for token, slot in ((0, 12), (2, 3), (3, 6)):
        assert torch.equal(rows[slot], torch.tensor(_row(token)))
    # slot -1 must not wrap onto the last row of the flat view.
    assert torch.equal(rows[-1], torch.full((width,), _SENTINEL))
    still_sentinel = rows.eq(_SENTINEL).all(dim=-1)
    assert still_sentinel.tolist() == [
        row not in written for row in range(rows.shape[0])
    ]
