# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
import weakref

import torch

from vllm.v1.sample.logits_processor import LogitsProcessor
from vllm.v1.sample.logits_processor.builtin import process_dict_updates

from .policy import FSQ, VOCAB, blocked, selected_at

_processors = weakref.WeakSet()


def snapshot():
    if len(_processors) != 1:
        raise RuntimeError("Expected exactly one active local speech sampler")
    (processor,) = _processors
    return {
        key: getattr(processor, key)
        for key in ("calls", "masked", "started", "requests", "steps")
    }


class SpeechOnset(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        _processors.add(self)
        self.entries = {}
        self.calls = 0
        self.masked = 0
        self.started = 0
        self.requests = 0
        self.steps = 0

    def is_argmax_invariant(self):
        return False

    def update_state(self, batch_update):
        def bind(params, prompt, history):
            if params.top_k != 25 or set(params.stop_token_ids or []) != set(
                range(FSQ, VOCAB)
            ):
                raise RuntimeError("Expected the CosyVoice3 FSQ sampling contract")
            self.requests += 1
            return history, int(params.max_tokens)

        process_dict_updates(self.entries, batch_update, bind)

    def apply(self, logits):
        if logits.ndim != 2 or logits.shape[1] != VOCAB:
            raise RuntimeError("Expected 6761 speech logits")
        self.calls += 1
        rows = []
        cols = []
        for row, (history, limit) in self.entries.items():
            ids = blocked(history, limit)
            if not ids:
                continue
            if row < 0 or row >= len(logits) or ids[0] < 0 or ids[-1] >= FSQ:
                raise RuntimeError("Misaligned active speech request")
            self.started += int(len(history) == selected_at(history, limit))
            self.steps += 1
            rows.extend([row] * len(ids))
            cols.extend(ids)
            # Prevent an early stop from returning just the degenerate prefix.
            logits[row, FSQ:] = float("-inf")
        if rows:
            self.masked += len(cols)
            idx = torch.tensor([rows, cols], dtype=torch.long, device=logits.device)
            logits[idx[0], idx[1]] = float("-inf")
        return logits
