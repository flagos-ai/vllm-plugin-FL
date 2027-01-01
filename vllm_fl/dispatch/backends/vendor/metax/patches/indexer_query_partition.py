# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Select native GLM indexer row-shard orchestration for MetaX TP8."""

import importlib
import inspect
from contextlib import ExitStack
from functools import wraps

import torch

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_fl.dispatch.config import get_effective_config
from vllm_fl.worker.indexer_row_exchange import IndexerRowExchange, ZigzagIndexerRows

logger = init_logger(__name__)


def configure_indexer_query_partition(config):
    choice = get_effective_config().get("sparse_mla", {}).get("indexer_query_cp")
    if choice is None or choice is False:
        return False
    if not isinstance(choice, dict) or set(choice) != {
        "min_tokens",
        "min_score_elements",
    }:
        raise ValueError(
            "sparse_mla.indexer_query_cp requires min_tokens and min_score_elements"
        )
    minimum = choice["min_tokens"]
    min_score = choice["min_score_elements"]
    capacity = config.scheduler_config.max_num_batched_tokens
    if type(minimum) is not int or not 16 <= minimum <= capacity:
        raise ValueError("Invalid sparse_mla.indexer_query_cp.min_tokens")
    if type(min_score) is not int or min_score < 1:
        raise ValueError("Invalid sparse_mla.indexer_query_cp.min_score_elements")
    text, parallel = config.model_config.hf_text_config, config.parallel_config
    if not (
        text.model_type in ("glm5_next", "glm5_next_text", "glm5_next_mtp")
        and text.index_n_heads == 32
        and text.index_head_dim == 128
        and text.index_kpool == 4
        and text.index_topk == 2048
        and config.model_config.dtype == torch.bfloat16
        and parallel.tensor_parallel_size == 8
        and parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size
        == parallel.decode_context_parallel_size
        == 1
        and not parallel.use_ubatching
        and "C550" in torch.cuda.get_device_name()
    ):
        raise NotImplementedError("Indexer query CP requires C550 GLM BF16 TP8 Kpool4")
    if config.compilation_config.cudagraph_mode.mixed_mode().name == "FULL":
        raise NotImplementedError("Indexer zigzag rows require eager mixed prefill")
    module = importlib.import_module("vllm.models.glm5next.nvidia.sparse_indexer")
    attention = importlib.import_module("vllm.models.glm5next.common.attention")
    stamp = (minimum, min_score, capacity)
    previous = getattr(module, "_fl_indexer_query_partition", None)
    if previous == stamp:
        return True
    if previous is not None:
        raise RuntimeError("Configure indexer row partition before model construction")
    original_rows = module.PrefillRowShard
    original_init = attention.Indexer.__init__
    inspect.signature(original_rows.from_metadata).bind(None, 0)
    if "vllm_config" not in inspect.signature(original_init).parameters:
        raise RuntimeError("Native GLM indexer constructor is incompatible")

    def transport():
        workspace = current_workspace_manager()

        def reserve():
            exchange = IndexerRowExchange(workspace, get_tp_group(), capacity)
            exchange.warmup()
            torch.cuda.synchronize()
            return exchange

        return workspace.get_persistent_resource(("indexer_exchange", capacity), reserve)

    class SelectedRows:
        def __init__(self, plan):
            self.plan = plan
            self.transport = transport()

        @classmethod
        def from_metadata(cls, prefill, num_decode_tokens):
            if not prefill.chunks:
                return original_rows.from_metadata(prefill, num_decode_tokens)
            rows = max(c.token_end for c in prefill.chunks) - num_decode_tokens
            # The existing score kernel computes a rectangular M x N grid.
            # Use host metadata to avoid eager communication on small workloads.
            score_elements = sum(
                (c.token_end - c.token_start) * c.max_local_total_seq_lens
                for c in prefill.chunks
            )
            if rows < minimum or score_elements < min_score:
                return original_rows.from_metadata(prefill, num_decode_tokens)
            plan = getattr(prefill, "_fl_indexer_zigzag_plan", None)
            if (
                plan is None
                or plan.start != num_decode_tokens
                or plan.chunks is not prefill.chunks
                or plan.fingerprint != ZigzagIndexerRows.signature(prefill.chunks)
            ):
                plan = ZigzagIndexerRows(prefill.chunks, num_decode_tokens, capacity)
                prefill.chunks = plan.chunks
                prefill._fl_indexer_zigzag_plan = plan
            logger.info_once(
                "MetaX indexer prefill uses TP8 zigzag query rows and compact TopK exchange"
            )
            return cls(plan)

        def narrow(self, chunk):
            return self.plan.narrow(chunk, self.transport.rank)

        def exchange_topk(self, buffer, width):
            self.transport.exchange(buffer, self.plan, width)

    @wraps(original_init)
    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        transport()

    with ExitStack() as rollback:
        rollback.callback(setattr, module, "PrefillRowShard", original_rows)
        rollback.callback(setattr, attention.Indexer, "__init__", original_init)
        module.PrefillRowShard = SelectedRows
        attention.Indexer.__init__ = initialize
        module._fl_indexer_query_partition = stamp
        rollback.pop_all()
    return True
