# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RoPE cache initialization on MUSA when FlagGems to_copy is enabled."""

from __future__ import annotations

import pytest
import torch

from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

from vllm_fl.ops import rotary_embedding as rotary_mod
from vllm_fl.ops.rotary_embedding import RotaryEmbeddingFL


def test_non_musa_keeps_upstream_cache_path(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(rotary_mod.current_platform, "device_type", "cuda")
    monkeypatch.setattr(
        RotaryEmbedding, "_compute_cos_sin_cache", lambda self: sentinel
    )
    layer = object.__new__(RotaryEmbeddingFL)

    assert layer._compute_cos_sin_cache() is sentinel


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires a MUSA device",
)
def test_musa_cache_is_computed_on_cpu_and_moved(monkeypatch):
    monkeypatch.setattr(rotary_mod.current_platform, "device_type", "musa")
    layer = object.__new__(RotaryEmbeddingFL)
    layer.rotary_dim = 8
    layer.base = 10000.0
    layer.max_position_embeddings = 16

    cache = layer._compute_cos_sin_cache()

    assert cache.device.type == "musa"
    inv_freq = 1.0 / (
        layer.base
        ** (torch.arange(0, layer.rotary_dim, 2, dtype=torch.float) / layer.rotary_dim)
    )
    t = torch.arange(layer.max_position_embeddings, dtype=torch.float)
    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    expected = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    torch.testing.assert_close(cache.cpu(), expected, rtol=1e-6, atol=1e-6)
