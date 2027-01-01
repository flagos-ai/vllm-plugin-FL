# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Row ownership, native gather reuse and explicit vendor policy contracts."""

import ast
import inspect
import os
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[3]


def definition(path, name, namespace):
    source = ROOT / path
    nodes = [
        n
        for n in ast.parse(source.read_text()).body
        if getattr(n, "name", None) == name
    ]
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace
    )
    return namespace[name]


@dataclass
class Chunk:
    token_start: int
    token_end: int
    cu_seqlen_ks: list
    cu_seqlen_ke: list
    token_to_seq: list
    skip_kv_gather: bool = False
    block_table: object = None
    max_local_total_seq_lens: int = 4096


def chunk(start, end, skip=False):
    return Chunk(
        start,
        end,
        list(range(start, end)),
        list(range(start + 1, end + 1)),
        [3] * (end - start),
        skip,
        object(),
    )


def planner():
    return definition(
        "vllm_fl/worker/indexer_row_exchange.py",
        "ZigzagIndexerRows",
        {"replace": replace},
    )


@pytest.mark.parametrize("rows", [1, 15, 16, 17, 127, 128, 257, 378, 4091, 4096])
@pytest.mark.parametrize("prefix", [0, 7])
def test_every_query_owned_once_with_decode_prefix(rows, prefix):
    original = chunk(prefix, prefix + rows)
    plan = planner()([original], prefix, prefix + rows)
    owned = []
    work = []
    for rank in range(8):
        local = []
        for part in plan.chunks:
            narrow = plan.narrow(part, rank)
            if narrow is not None:
                lo, hi, ks, ke = narrow
                assert ks == list(range(lo, hi)) and ke == list(range(lo + 1, hi + 1))
                local += list(range(lo, hi))
                assert part.block_table is original.block_table
        owned += local
        work.append(sum(i - prefix + 1 for i in local))
    assert sorted(owned) == list(range(prefix, prefix + rows))
    assert sum(not c.skip_kv_gather for c in plan.chunks) == 1
    if rows % 16 == 0:
        assert len(set(work)) == 1
    assert original.token_start == prefix and not original.skip_kv_gather


def test_multiple_native_kv_gathers_keep_original_order_and_reuse():
    original = [chunk(3, 93), chunk(93, 211, True), chunk(211, 381)]
    plan = planner()(original, 3, 381)
    assert [c.block_table for c in plan.chunks if not c.skip_kv_gather] == [
        original[0].block_table,
        original[2].block_table,
    ]
    for base in original:
        pieces = [c for c in plan.chunks if c.block_table is base.block_table]
        assert [x for c in pieces for x in c.cu_seqlen_ks] == base.cu_seqlen_ks
        assert pieces[0].skip_kv_gather == base.skip_kv_gather
        assert all(c.skip_kv_gather for c in pieces[1:])
    assert plan.signature(plan.chunks) == plan.fingerprint
    plan.chunks[0] = replace(plan.chunks[0], cu_seqlen_ke=[99])
    assert plan.signature(plan.chunks) != plan.fingerprint


@pytest.mark.parametrize(
    "chunks,start,capacity",
    [
        ([chunk(1, 9)], 0, 9),
        ([chunk(0, 4), chunk(3, 9)], 0, 9),
        ([chunk(0, 4), chunk(5, 9)], 0, 9),
        ([chunk(0, 9)], 0, 8),
    ],
)
def test_invalid_row_mapping_is_rejected_before_transport(chunks, start, capacity):
    with pytest.raises(ValueError):
        planner()(chunks, start, capacity)


def policy(choice):
    native_rows = NS(from_metadata=lambda metadata, n: "native")
    module = NS(PrefillRowShard=native_rows)

    class Indexer:
        def __init__(self, vllm_config):
            self.config = vllm_config

    attention = NS(Indexer=Indexer)
    torch = NS(
        bfloat16="bf16",
        cuda=NS(get_device_name=lambda: "MetaX C550", synchronize=lambda: None),
    )
    namespace = dict(
        get_effective_config=lambda: {"sparse_mla": {"indexer_query_cp": choice}},
        torch=torch,
        inspect=inspect,
        wraps=wraps,
        ExitStack=ExitStack,
        importlib=NS(
            import_module=lambda name: (
                module if name.endswith("sparse_indexer") else attention
            )
        ),
        IndexerRowExchange=lambda *args: NS(rank=0, warmup=lambda: None),
        ZigzagIndexerRows=planner(),
        current_workspace_manager=lambda: NS(
            get_persistent_resource=lambda key, factory: factory()
        ),
        get_tp_group=lambda: None,
        logger=NS(info_once=lambda *args: None),
    )
    function = definition(
        "vllm_fl/dispatch/backends/vendor/metax/patches/indexer_query_partition.py",
        "configure_indexer_query_partition",
        namespace,
    )
    config = NS(
        scheduler_config=NS(max_num_batched_tokens=4096),
        model_config=NS(
            dtype="bf16",
            hf_text_config=NS(
                model_type="glm5_next",
                index_n_heads=32,
                index_head_dim=128,
                index_kpool=4,
                index_topk=2048,
            ),
        ),
        parallel_config=NS(
            tensor_parallel_size=8,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
        ),
        compilation_config=NS(cudagraph_mode=NS(mixed_mode=lambda: NS(name="NONE"))),
    )
    return function, config, module, native_rows


@pytest.mark.parametrize("choice", [None, False])
def test_default_does_not_require_qualified_model(choice):
    fn, _, module, original = policy(choice)
    assert fn(None) is False and module.PrefillRowShard is original


@pytest.mark.parametrize(
    "choice",
    [
        True,
        {},
        {"min_tokens": 0},
        {"min_tokens": True},
        {"min_tokens": 4097},
        {"min_tokens": 256, "other": 1},
    ],
)
def test_invalid_selection_fails_before_install(choice):
    if isinstance(choice, dict):
        choice = dict(choice, min_score_elements=1)
    fn, config, module, original = policy(choice)
    with pytest.raises(ValueError):
        fn(config)
    assert module.PrefillRowShard is original


@pytest.mark.parametrize(
    "field,value",
    [
        ("tensor_parallel_size", 4),
        ("decode_context_parallel_size", 8),
        ("use_ubatching", True),
    ],
)
def test_unsupported_topology_fails_before_install(field, value):
    fn, config, module, original = policy({"min_tokens": 256, "min_score_elements": 1})
    setattr(config.parallel_config, field, value)
    with pytest.raises(NotImplementedError):
        fn(config)
    assert module.PrefillRowShard is original


def test_native_small_rows_and_changed_metadata():
    fn, config, module, original = policy({"min_tokens": 256, "min_score_elements": 1})
    assert fn(config) and fn(config)
    selected = module.PrefillRowShard
    assert selected is not original
    assert selected.from_metadata(NS(chunks=[chunk(0, 128)]), 0) == "native"
    metadata = NS(chunks=[chunk(3, 381)])
    first = selected.from_metadata(metadata, 3)
    assert selected.from_metadata(metadata, 3).plan is first.plan
    metadata.chunks = [chunk(3, 260)]
    second = selected.from_metadata(metadata, 3)
    assert second.plan is not first.plan and second.plan.rows == 257
    config.scheduler_config.max_num_batched_tokens = 8192
    with pytest.raises(RuntimeError, match="before model construction"):
        fn(config)


@pytest.mark.parametrize("value", [0, True, 1.5])
def test_invalid_work_threshold(value):
    fn, config, _, _ = policy({"min_tokens": 256, "min_score_elements": value})
    with pytest.raises(ValueError, match="min_score_elements"):
        fn(config)


def test_work_threshold_counts_native_score_rectangles():
    fn, config, module, _ = policy(
        {"min_tokens": 256, "min_score_elements": 12 * 1024 * 1024}
    )
    assert fn(config)
    assert (
        module.PrefillRowShard.from_metadata(NS(chunks=[chunk(0, 1024)]), 0) == "native"
    )
    metadata = NS(chunks=[chunk(0, 1024)])
    metadata.chunks[0].max_local_total_seq_lens = 16384
    assert module.PrefillRowShard.from_metadata(metadata, 0).plan.rows == 1024


@pytest.mark.skipif(
    os.getenv("GEMS_VENDOR") != "metax" or os.getenv("WORLD_SIZE") != "8",
    reason="requires torchrun --nproc-per-node=8 on reserved C550",
)
def test_compact_transport_replay_reads_changed_rows_and_preserves_other_storage():
    from datetime import timedelta

    import torch
    import torch.distributed as dist

    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        init_workspace_manager,
    )

    from vllm_fl.worker.indexer_row_exchange import IndexerRowExchange
    from vllm_fl.worker.runtime import _initialize_fl_runtime

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    dist.init_process_group("nccl", timeout=timedelta(seconds=120))
    init_workspace_manager(torch.device("cuda", rank))
    _initialize_fl_runtime(rank)
    group = NS(world_size=8, rank_in_group=rank, device_group=dist.group.WORLD)
    exchange = IndexerRowExchange(current_workspace_manager(), group, 4096)
    exchange.warmup()
    try:
        for rows, prefix in [(1, 0), (17, 7), (128, 3), (378, 7), (4096, 0), (4089, 7)]:
            plan = planner()([chunk(prefix, prefix + rows)], prefix, 4096)
            backing = torch.full(
                (prefix + rows + 2, 2201), -777, device="cuda", dtype=torch.int32
            )
            buffer = backing[:, :2176]
            exchange.exchange(buffer, plan, 2051)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                exchange.exchange(buffer, plan, 2051)
            for seed in [3, 7, 11]:
                expected = torch.full(backing.shape, -777, dtype=torch.int32)
                pools = (
                    torch.arange(rows)[:, None] * 19
                    + torch.arange(512)[None] * 7
                    + seed
                ) % 8192
                pools[
                    (torch.arange(rows)[:, None] + torch.arange(512)[None]) % 17 == 0
                ] = -1
                tokens = torch.where(
                    pools[:, :, None] >= 0,
                    pools[:, :, None] * 4 + torch.arange(4)[None, None],
                    -1,
                ).reshape(rows, 2048)
                expected[prefix : prefix + rows, :2048] = tokens
                expected[prefix : prefix + rows, 2048:2051] = torch.tensor(
                    [100001 + seed, -1, 100003 + seed]
                )
                local = torch.full_like(expected, -777)
                for part in plan.chunks:
                    if plan.narrow(part, rank) is not None:
                        local[part.token_start : part.token_end, :2051] = expected[
                            part.token_start : part.token_end, :2051
                        ]
                backing.copy_(local)
                graph.replay()
                assert torch.equal(backing.cpu(), expected)
            del graph
        calls = []

        def fail(*args, **kwargs):
            calls.append(1)
            raise RuntimeError("injected collective failure")

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(dist, "all_gather_into_tensor", fail)
            with pytest.raises(RuntimeError, match="injected collective failure"):
                exchange.exchange(buffer, plan, 2051)
        assert len(calls) == 1
    finally:
        dist.destroy_process_group()
