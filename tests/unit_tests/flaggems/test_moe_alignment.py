import pytest
import torch

from vllm_fl.dispatch.backends.flaggems.impl.fused_moe import (
    moe_align_block_size_flaggems,
)
from vllm_fl.dispatch.capabilities import get_flaggems_operator


def test_alignment_counts_only_populated_expert_blocks(monkeypatch):
    from vllm_fl.dispatch.backends.flaggems.impl import fused_moe

    def align(*args, **kwargs):
        # Expert 4 discards route 2. The final block contains only padding.
        return (
            torch.tensor([0, 1, 2, 3, 3, 3], dtype=torch.int32),
            torch.tensor([0, 4, 0], dtype=torch.int32),
            torch.tensor([12345], dtype=torch.int32),
        )

    monkeypatch.setattr(fused_moe, "get_flaggems_operator", lambda name: align)
    sorted_ids, experts, padded = moe_align_block_size_flaggems(
        torch.tensor([[0, 0, -1]]), 2, 4
    )
    assert padded.tolist() == [2]
    all_ids, gemm_experts, gemm_padded = experts._fl_gemm_routes
    assert gemm_padded.tolist() == [4]
    assert gemm_experts[:2].tolist() == [0, -1]
    assert all_ids[2].item() == 2
    assert sorted_ids.tolist() == [0, 1, 3, 3, 3, 3]


@pytest.mark.gpu
@pytest.mark.parametrize(
    "rows,topk,experts,block",
    [
        (0, 8, 256, 16),
        (1, 8, 256, 16),
        (33, 2, 7, 4),
        (512, 8, 256, 64),
        (1024, 8, 256, 64),
    ],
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
