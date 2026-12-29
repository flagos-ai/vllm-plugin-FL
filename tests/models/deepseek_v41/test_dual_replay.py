# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise V4.1 host selection with real graph buffers and changing inputs."""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.metax.patches.deepseek_v41.graph import EntryGraph
from vllm_fl.models.deepseek_v41.indexer_entry import IndexerEntryRoute

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires MetaX C550"),
]


@pytest.mark.parametrize("rows", [32, 64])
def test_replay_uses_agreed_graph_and_current_input(rows):
    if torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550":
        pytest.skip("requires MetaX C550")
    x = torch.zeros((rows, 512), dtype=torch.float32, device="cuda")
    y = torch.empty_like(x)

    def capture(bias):
        torch.add(x, bias, out=y)
        torch.cuda.synchronize()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            torch.add(x, bias, out=y)
        return captured

    route = IndexerEntryRoute()
    entry = EntryGraph(route, capture(1), capture(2))
    for i, long_entry in enumerate((False, True, False)):
        route.runtime = long_entry
        x.fill_(100 * i)
        y.fill_(float("nan"))
        entry.replay()
        torch.cuda.synchronize()
        expected = torch.full((rows, 512), 100 * i + (2 if long_entry else 1))
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
