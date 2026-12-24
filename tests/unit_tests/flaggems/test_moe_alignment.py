import pytest
import torch

from vllm_fl.dispatch.backends.flaggems.impl.fused_moe import (
    moe_align_block_size_flaggems,
)
from vllm_fl.dispatch.capabilities import get_flaggems_operator


@pytest.mark.gpu
@pytest.mark.parametrize(
    "rows,topk,experts,block",
    [(0, 8, 256, 16), (1, 8, 256, 16), (33, 2, 7, 4), (1024, 8, 256, 64)],
)
@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("ep,ignore", [(False, False), (True, False), (True, True)])
def test_moe_alignment(rows, topk, experts, block, pad, ep, ignore):
    if get_flaggems_operator("moe_align_block_size") is None:
        pytest.skip("moe_align_block_size is unavailable")
    ids = torch.arange(rows * topk, device="cuda", dtype=torch.int32)
    ids = (ids % (experts + 2) - 1).reshape(topk, rows).T
    mapping = torch.arange(experts, device="cuda", dtype=torch.int32)
    mapping[1::2] = -1
    mapping = mapping if ep else None

    def run():
        return moe_align_block_size_flaggems(ids, block, experts, mapping, pad, ignore)

    def check(result):
        sorted_ids, expert_ids, padded = (value.cpu() for value in result)
        flat = ids.cpu().flatten()
        count = flat.numel()
        capacity = count + experts * (block - 1)
        if pad:
            capacity = (capacity + block - 1) // block * block
        if count < experts:
            capacity = min(capacity, count * block)
        assert sorted_ids.shape == (capacity,)
        assert expert_ids.shape == ((capacity + block - 1) // block,)
        assert padded.shape == (1,)
        assert all(value.dtype == torch.int32 for value in result)
        local = mapping.cpu() if ep else torch.arange(experts)
        offset = 0
        for expert in range(experts):
            routes = (flat == expert).nonzero().flatten()
            if not routes.numel() or (ignore and local[expert] < 0):
                continue
            length = (len(routes) + block - 1) // block * block
            actual = sorted_ids[offset : offset + length]
            assert torch.equal(actual[actual != count].sort().values, routes)
            blocks = expert_ids[offset // block : (offset + length) // block]
            assert (blocks == local[expert]).all()
            offset += length
        assert padded.item() == offset
        assert (sorted_ids[offset:] == count).all()

    check(run())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = run()
    ids.fill_(-1)
    graph.replay()
    check(replayed)
    ids.fill_(experts - 2)
    graph.replay()
    check(replayed)
