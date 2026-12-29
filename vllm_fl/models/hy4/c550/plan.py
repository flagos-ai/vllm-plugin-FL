# SPDX-License-Identifier: Apache-2.0
"""CPU-only request planning. Never read lengths back from the accelerator."""

from typing import NamedTuple


class Plan(NamedTuple):
    rows: int
    decode: int
    width: int
    requests: list[int]
    refs: list[list[int]]
    long_decode: bool = False

    @property
    def path(self) -> str:
        if self.width <= 2048:
            # QPACK is qualified only when every active request fits 2048.
            # A long decode changes the route, never the prefill scratch width.
            return "union" if self.long_decode else "causal"
        if self.width <= 4096:
            return "spatial"
        return "direct"


def plan_prefill(starts, bounds, rows, columns):
    """Use CPU upper bounds only to select a safe kernel and scratch size."""
    if (
        not starts
        or starts[0] != 0
        or starts[-1] != rows
        or len(starts) != len(bounds) + 1
        or not 1 < rows <= 2048
    ):
        return None
    requests, refs = [], []
    decode = width = 0
    long_decode = False
    for req, (first, last, bound) in enumerate(zip(starts, starts[1:], bounds)):
        length = last - first
        if length == bound == 0:
            continue
        if not 1 <= length <= bound <= min(columns * 64, 66560):
            return None
        if length == 1:
            if requests:
                return None
            long_decode = long_decode or bound > 2048
            decode += 1
            continue
        width = max(width, bound)
        for base in range(first, last, 4):
            requests.append(req)
            refs.append(
                [
                    row if row < last else -1
                    for row in range(base, base + 4)
                    for _ in range(8)
                ]
            )
    if not requests or decode > 64:
        return None
    return Plan(rows, decode, ((width + 511) // 512) * 512, requests, refs, long_decode)
