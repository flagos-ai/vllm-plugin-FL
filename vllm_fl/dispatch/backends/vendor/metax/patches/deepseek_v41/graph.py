# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""V4.1 target/draft phase boundaries outside captured GPU graphs."""

from functools import wraps
from inspect import signature

import torch
import torch.distributed as dist

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_ep_group
from vllm.logger import init_logger
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from vllm_fl.models.deepseek_v41.config import uses_node_experts

logger = init_logger(__name__)


def _uses_dspark_dp_ep(config):
    spec = config.speculative_config
    return (
        config.model_config.hf_config.model_type == "deepseek_v41"
        and spec is not None
        and spec.method == "dspark"
        and config.parallel_config.enable_expert_parallel
        and config.parallel_config.data_parallel_size > 1
    )


def _wrap_prepare_forward(original):
    @wraps(original)
    def prepare_forward(self, num_unpadded_tokens):
        result = original(self, num_unpadded_tokens)
        if _uses_dspark_dp_ep(self.vllm_config):
            logger.info_once("V4.1 DSpark query-ready phase fence enabled")
            get_ep_group().barrier()
        return result

    return prepare_forward


def _wrap_replay(original):
    @wraps(original)
    def replay(self, desc):
        scoped = _uses_dspark_dp_ep(self.vllm_config)
        if scoped:
            logger.info_once(
                "V4.1 target/draft graph phases use explicit completion boundaries"
            )
            torch.cuda.synchronize()
            get_ep_group().barrier()
        result = original(self, desc)
        if scoped:
            torch.cuda.synchronize()
            get_ep_group().barrier()
        return result

    return replay


def _ep_agrees(ep, eligible):
    # This is a host collective, outside graph capture and graph replay. A
    # short or dummy peer must participate even when it has no local graph.
    vote = torch.tensor([int(eligible)], dtype=torch.int32, device="cpu")
    dist.all_reduce(vote, op=dist.ReduceOp.SUM, group=ep.cpu_group)
    return vote.item() == ep.world_size


class EntryGraph:
    """Mutually exclusive target graphs sharing native input and output buffers."""

    def __init__(self, route, original, long_graph, *, ep=None, local_graph=None):
        self.route = route
        self.original = original
        self.long_graph = long_graph
        self.ep = ep
        self.local_graph = local_graph

    def replay(self):
        long_entry = self.route.long
        # The Indexer is TP-local. Only bypass cross-node expert collectives
        # when all ranks, including peers serving short prompts, can do so.
        if self.ep is not None and _ep_agrees(
            self.ep, long_entry and self.local_graph is not None
        ):
            return self.local_graph.replay()
        graph = self.long_graph if long_entry else self.original
        return graph.replay()


def _capture_replicas(manager, model, state, capture, args, kwargs, ep):
    """Record additional local-expert graphs for qualified target shapes."""
    from vllm_fl.models.deepseek_v41 import node_experts

    descriptors = manager._capture_descs
    # The native memory estimator may capture only a subset of descriptors.
    # Use the actual long graphs in native capture order, preserving that limit.
    wanted = [
        desc
        for desc in manager.graphs
        if desc.num_tokens in node_experts.LOCAL_DECODE_ROWS
    ]
    if not wanted:
        return {}

    indexers = [
        m
        for m in model.modules()
        if getattr(m, "indexer_entry_route", None) is state.indexer_entry_route
        and hasattr(m, "compact_decode_tile")
    ]
    tiles = [m.compact_decode_tile for m in indexers]
    try:
        manager._capture_descs = {CUDAGraphMode.FULL: wanted}
        manager.graphs.clear()
        for indexer in indexers:
            indexer.compact_decode_tile = 1
        with node_experts.local_decode_capture() as coverage:
            capture(manager, model, state, *args, **kwargs)
        # A partial replica graph would still issue inter-node collectives.
        # It must never be replayed in a local-only slot.
        layers = set(
            range(manager.vllm_config.model_config.hf_config.num_hidden_layers)
        )
        complete = all(
            desc in manager.graphs and coverage.get(desc.num_tokens) == layers
            for desc in wanted
        )
        if not _ep_agrees(ep, complete):
            raise RuntimeError("Incomplete V4.1 local expert graph capture")
        return dict(manager.graphs)
    finally:
        manager._capture_descs = descriptors
        for indexer, tile in zip(indexers, tiles):
            indexer.compact_decode_tile = tile


def _wrap_target_capture(native_capture):
    @wraps(native_capture)
    def capture(self, model, model_state, *args, **kwargs):
        route = getattr(model_state, "indexer_entry_route", None)
        if route is None or not any(
            getattr(m, "indexer_entry_route", None) is route for m in model.modules()
        ):
            return native_capture(self, model, model_state, *args, **kwargs)
        if self.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY or self.graphs:
            raise RuntimeError(
                "Indexer capture requires fresh FULL_DECODE_ONLY descriptors"
            )
        previous = route.capture
        try:
            route.capture = False
            native_capture(self, model, model_state, *args, **kwargs)
            short = dict(self.graphs)
            self.graphs.clear()
            route.capture = True
            native_capture(self, model, model_state, *args, **kwargs)
            long_graphs = dict(self.graphs)
            if not short or short.keys() != long_graphs.keys():
                raise RuntimeError("Short and long Indexer capture descriptors differ")

            ep = None
            local = {}
            if uses_node_experts(self.vllm_config):
                ep = get_ep_group()
                local = _capture_replicas(
                    self, model, model_state, native_capture, args, kwargs, ep
                )
            for desc, original in short.items():
                self.graphs[desc] = EntryGraph(
                    route,
                    original,
                    long_graphs[desc],
                    ep=ep,
                    local_graph=local.get(desc),
                )
        except BaseException:
            self.release_graphs()
            raise
        finally:
            route.capture = previous

    return capture


def prepare():
    """Validate both native boundaries before constructing any replacements."""
    targets = (
        (
            DSparkSpeculator,
            "_prepare_eplb_forward",
            ["self", "num_unpadded_tokens"],
            _wrap_prepare_forward,
            "_fl_v41_query_ready",
        ),
        (
            CudaGraphManager,
            "run_fullgraph",
            ["self", "desc"],
            _wrap_replay,
            "_fl_v41_completion",
        ),
    )
    bindings = []
    for target, name, parameters, wrap, marker in targets:
        original = getattr(target, name)
        if list(signature(original).parameters) != parameters:
            raise RuntimeError(f"unsupported native V4.1 graph boundary: {name}")
        if not getattr(original, marker, False):
            replacement = wrap(original)
            setattr(replacement, marker, True)
            bindings.append((target, name, replacement))
    capture = ModelCudaGraphManager.capture
    if list(signature(capture).parameters)[:3] != ["self", "model", "model_state"]:
        raise RuntimeError("unsupported native V4.1 graph boundary: capture")
    if not getattr(capture, "_fl_v41_indexer_entries", False):
        replacement = _wrap_target_capture(capture)
        replacement._fl_v41_indexer_entries = True
        bindings.append((ModelCudaGraphManager, "capture", replacement))
    return bindings
