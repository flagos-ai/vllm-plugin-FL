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

"""Real MUSA graph capture/replay for the FlagGems embedding custom op."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch_musa")

import vllm_fl.dispatch.backends.flaggems.impl.musa_ops as musa_ops  # noqa: E402

pytestmark = pytest.mark.gpu


def _graph_class():
    graph_cls = getattr(torch.musa, "MUSAGraph", None)
    if graph_cls is None:
        graph_cls = getattr(torch.musa, "CUDAGraph", None)
    if graph_cls is None:
        pytest.skip("the MUSA runtime exposes no graph handle")
    return graph_cls


@pytest.mark.skipif(
    not hasattr(torch, "musa") or not torch.musa.is_available(),
    reason="requires a MUSA device",
)
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_embedding_graph_capture_and_replay(index_dtype):
    torch.manual_seed(0)
    weight = torch.randn((4096, 128), device="musa", dtype=torch.bfloat16)
    indices = torch.randint(0, 4096, (8192,), device="musa", dtype=index_dtype)

    side_stream = torch.musa.Stream()
    side_stream.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(side_stream):
        for _ in range(3):
            musa_ops.embedding(weight, indices)
    torch.musa.current_stream().wait_stream(side_stream)
    torch.musa.synchronize()

    graph = _graph_class()()
    with torch.musa.graph(graph):
        out = musa_ops.embedding(weight, indices)
    torch.musa.synchronize()

    new_indices = torch.randint(0, 4096, (8192,), device="musa", dtype=index_dtype)
    indices.copy_(new_indices)
    out.fill_(math.nan)
    torch.musa.synchronize()

    graph.replay()
    torch.musa.synchronize()

    assert out.shape == (8192, 128)
    assert out.dtype == torch.bfloat16
    assert indices.dtype == index_dtype
    assert not torch.isnan(out.float()).any(), "replay did not write the output"

    expected = F.embedding(new_indices.cpu().long(), weight.cpu())
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
