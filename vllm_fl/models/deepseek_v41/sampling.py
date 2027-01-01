# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Use the native sampling pool to stage temperature and RNG seeds on C550."""

import torch

from vllm.v1.worker.gpu import buffer_utils


class DeviceSamplingTensor(buffer_utils.UvaBackedTensor):
    """Keep request-slot updates and the pool lifetime owned by SamplingStates."""

    def __init__(self, original):
        self.dtype = original.dtype
        self.cpu = original.cpu
        self.np = original.np
        self.pool = original.pool
        self.copy_to_uva()

    def copy_to_uva(self, n=None):
        # The caller publishes the active prefix through this upstream method.
        self.gpu = self.pool.copy_to_gpu(self.np[:n] if n is not None else self.np)
        return self.gpu


def stage_sampling_metadata(state):
    """Only redirect the two fields reread by the speculative sampler."""
    if (
        not buffer_utils.is_uva_available()
        or torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550"
    ):
        return
    sources = (state.temperature, state.seeds)
    if all(isinstance(src, DeviceSamplingTensor) for src in sources):
        return
    if not all(
        isinstance(src, buffer_utils.UvaBackedTensor)
        and callable(getattr(src.pool, "copy_to_gpu", None))
        for src in sources
    ):
        raise RuntimeError("The V4.1 sampler needs a native UVA staging pool")
    state.temperature, state.seeds = (DeviceSamplingTensor(src) for src in sources)
