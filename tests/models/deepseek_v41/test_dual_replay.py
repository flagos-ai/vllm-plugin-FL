# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise V4.1 host selection with real graph buffers and changing inputs.

Use torchrun with two ranks to also exercise asymmetric entry selection.
"""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from vllm_fl.dispatch.backends.vendor.metax.patches.deepseek_v41.graph import EntryGraph
from vllm_fl.models.deepseek_v41.indexer_entry import IndexerEntryRoute

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires MetaX C550"),
]


@pytest.fixture(scope="module")
def cpu_group(tmp_path_factory):
    if torch.cuda.get_device_name().replace(" ", "_") != "MetaX_C550":
        pytest.skip("requires MetaX C550")
    if dist.is_initialized():
        pytest.skip("run graph agreement tests in isolated processes")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("gloo")
    else:
        rendezvous = tmp_path_factory.mktemp("v41") / "rendezvous"
        dist.init_process_group(
            "gloo", init_method=rendezvous.as_uri(), rank=0, world_size=1
        )
    try:
        yield SimpleNamespace(
            cpu_group=dist.group.WORLD, world_size=dist.get_world_size()
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rows", [32, 40, 48, 56, 64])
def test_replay_uses_agreed_graph_and_current_input(rows, cpu_group):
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
    entry = EntryGraph(
        route, capture(1), capture(2), ep=cpu_group, local_graph=capture(3)
    )
    for i, long_entry in enumerate((False, True, dist.get_rank() == 0, True, False)):
        route.runtime = long_entry
        x.fill_(100 * i)
        y.fill_(float("nan"))
        entry.replay()
        torch.cuda.synchronize()
        unanimous = i in (1, 3) or (i == 2 and cpu_group.world_size == 1)
        bias = 3 if unanimous else 2 if long_entry else 1
        expected = torch.full((rows, 512), 100 * i + bias, dtype=torch.float32)
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)


def test_device_sampling_views_track_reused_request_slots(cpu_group):
    from vllm.v1.worker.gpu import buffer_utils
    from vllm.v1.worker.gpu.sample.states import SamplingStates

    from vllm_fl.models.deepseek_v41.sampling import (
        DeviceSamplingTensor,
        stage_sampling_metadata,
    )

    if not buffer_utils.is_uva_available():
        pytest.skip("the tested profile requires host UVA")
    state = SamplingStates(max_num_reqs=32, vocab_size=129280)
    pools = (state.temperature.pool, state.seeds.pool)
    stage_sampling_metadata(state)
    assert isinstance(state.temperature, DeviceSamplingTensor)
    assert isinstance(state.seeds, DeviceSamplingTensor)
    assert (state.temperature.pool, state.seeds.pool) == pools
    for i in range(4):
        temperature = torch.arange(32, dtype=torch.float32) * 0.25 + i
        seeds = torch.arange(32, dtype=torch.int64) + 2**40 + i
        state.temperature.cpu.copy_(temperature)
        state.seeds.cpu.copy_(seeds)
        state.apply_staged_writes()
        torch.testing.assert_close(
            state.temperature.gpu.cpu(), temperature, atol=0, rtol=0
        )
        assert torch.equal(state.seeds.gpu.cpu(), seeds)
