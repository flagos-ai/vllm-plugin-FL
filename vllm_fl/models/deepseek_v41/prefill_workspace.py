# SPDX-License-Identifier: Apache-2.0
"""Model-owned scratch for serial eager prefill attention.

Target layers share this object. Draft models keep separate storage. Buffers
are never captured by decode graphs, and reuse is ordered on one CUDA stream.
"""

import math

import torch


class PrefillWorkspace:
    def __init__(self, max_tokens):
        self.max_tokens = max_tokens
        self.buffers = {}
        self.device = self.stream = None
        self.layout_ready = False
        self.warmed_exchange = set()

    def bind(self, device):
        stream = torch.cuda.current_stream(device).cuda_stream
        if self.device is None:
            self.device, self.stream = device, stream
        elif self.device != device or self.stream != stream:
            raise RuntimeError("prefill scratch requires its owning device and stream")

    def tensor(self, name, shape, dtype):
        if self.device is None:
            raise RuntimeError("prefill scratch must be bound before allocation")
        count = math.prod(shape)
        old = self.buffers.get(name)
        if old is None or old.numel() < count:
            old = torch.empty((count,), dtype=dtype, device=self.device)
            self.buffers[name] = old
        elif old.dtype != dtype:
            raise ValueError("prefill scratch dtype changed")
        return old[:count].view(shape)
