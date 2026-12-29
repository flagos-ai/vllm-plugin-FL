# SPDX-License-Identifier: Apache-2.0
"""Original row order, ragged tails and candidate view writeback contracts."""

from types import SimpleNamespace

import pytest
import torch

from vllm_fl.models.deepseek_v41.config import (
    BALANCE_INDEXER_QUERIES,
    PARTITION_INDEXER_QUERIES,
    balance_indexer_queries,
    indexer_graph_token_counts,
)
from vllm_fl.models.deepseek_v41.query_sharding import (
    query_shard,
    restore_interleaved_queries,
)


@pytest.mark.parametrize("rows", [8, 9, 15, 62, 64, 255, 256, 535, 8191, 8192])
@pytest.mark.parametrize("interleaved", [False, True])
def test_rank_major_payload_restores_exact_original_order(rows, interleaved):
    identity = torch.arange(rows, dtype=torch.int64)
    payload = torch.stack((identity, identity * 65537 - 2**40, identity + 2**40), dim=1)
    owned = []
    coverage = []
    for rank in range(8):
        selection, sizes = query_shard(rows, 8, rank, interleaved=interleaved)
        part = payload[selection].contiguous()
        assert part.shape[0] == sizes[rank]
        assert min(sizes) >= 1 and max(sizes) <= (rows + 7) // 8
        owned.append(part)
        coverage.extend(identity[selection].tolist())

        # Candidate source and reindex use the same ownership. A strided
        # contiguous() copy must be written back into the original storage.
        candidates = torch.full_like(payload, -1)
        temporary = candidates[selection].contiguous()
        temporary.copy_(part)
        candidates[selection].copy_(temporary)
        torch.testing.assert_close(candidates[selection], part, rtol=0, atol=0)
        missing = torch.ones(rows, dtype=torch.bool)
        missing[selection] = False
        assert (candidates[missing] == -1).all()
    assert sorted(coverage) == list(range(rows))
    gathered = torch.cat(owned, dim=0)
    output = torch.empty_like(payload)
    if interleaved:
        restore_interleaved_queries(gathered, output, 8)
    else:
        output.copy_(gathered)
    torch.testing.assert_close(output, payload, rtol=0, atol=0)


@pytest.mark.parametrize("args", [(7, 8, 0), (8, 0, 0), (8, 8, 8), (8, 8, -1)])
def test_no_empty_or_invalid_shards(args):
    with pytest.raises(ValueError):
        query_shard(*args)


def config(**options):
    return SimpleNamespace(
        additional_config=options,
        parallel_config=SimpleNamespace(tensor_parallel_size=8, data_parallel_size=2),
    )


def test_balance_is_explicit_and_requires_partition():
    assert not balance_indexer_queries(config())
    with pytest.raises(ValueError, match="requires"):
        balance_indexer_queries(config(**{BALANCE_INDEXER_QUERIES: True}))
    enabled = config(**{BALANCE_INDEXER_QUERIES: True, PARTITION_INDEXER_QUERIES: True})
    assert balance_indexer_queries(enabled)
    enabled.parallel_config.tensor_parallel_size = 2
    with pytest.raises(ValueError, match="DP2/TP8"):
        balance_indexer_queries(enabled)


def test_balance_rejects_non_boolean():
    with pytest.raises(ValueError, match="bool"):
        balance_indexer_queries(config(**{BALANCE_INDEXER_QUERIES: 1}))


@pytest.mark.parametrize(
    "spec,sizes,expected",
    [
        (1, [1, 12, 20, 64], {1, 2, 12, 20, 64}),
        (5, [20, 40], {20, 24, 40, 42}),
        (1, [], set()),
    ],
)
def test_capture_domain_includes_uniform_rounding(spec, sizes, expected):
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=sizes),
        speculative_config=SimpleNamespace(num_speculative_tokens=spec),
    )
    assert indexer_graph_token_counts(cfg) == expected
