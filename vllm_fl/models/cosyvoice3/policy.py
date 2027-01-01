# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
# In the 6561-entry vocabulary, 2**8 indices use only 0 and 1 in their
# eight base-3 digits. Error traces spend almost the entire utterance in
# this subset. Its membership is empirical, not a silence label for a code.
RATE = 25
WINDOW = 10
FSQ = 3**8
VOCAB = FSQ + 200
COMPACT = frozenset(sum(((k >> i) & 1) * 3**i for i in range(8)) for k in range(256))

# After the first window, release as soon as sampling reaches a distant
# code. No high-distance ID is forced. Cap intervention at one second.
DISTANT = frozenset(
    k for k in range(FSQ) if sum(k // 3**i % 3 == 2 for i in range(8)) >= 4
)


def onset_budget(limit):
    # The shipped model requests 2..20 speech codes per text token. Give
    # long prompts their minimum decoding budget before treating a pause
    # as collapse, bounded by two seconds and the remaining half-budget.
    return min(limit // 2, 2 * RATE, max(RATE, limit // 10))


def selected_at(history, limit):
    n = onset_budget(limit)
    if n < WINDOW or len(history) < n:
        return None
    # Require concentration over the entire prefix, not a single pause.
    if sum(k in COMPACT for k in history[:n]) * 10 >= 9 * n:
        return n
    return None


def blocked(history, limit):
    at = onset_budget(limit)
    n = len(history)
    if n < at or n >= min(at + RATE, limit) or selected_at(history, limit) is None:
        return ()
    if n >= at + WINDOW and any(k in DISTANT for k in history[at:]):
        return ()
    return tuple(sorted(COMPACT.union(history)))
