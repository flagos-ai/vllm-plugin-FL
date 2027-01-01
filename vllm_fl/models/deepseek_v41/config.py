# SPDX-License-Identifier: Apache-2.0
"""Workspace sizes for the V4.1 sparse indexer."""

INDEXER_LIMIT = "deepseek_v41_indexer_max_context"
SHARE_INDEXER_WORKSPACE = "deepseek_v41_share_indexer_workspace"
PARTITION_INDEXER_QUERIES = "deepseek_v41_partition_indexer_queries"
BALANCE_INDEXER_QUERIES = "deepseek_v41_balance_indexer_queries"
INDEXER_BALANCE_MIN_ROWS = 2048
SMALL_HEAD_ATTENTION = "deepseek_v41_small_head_attention"
PREFILL_QUERY_PARALLEL = "deepseek_v41_prefill_query_parallel"
RESIDUAL_SEQUENCE_PARALLEL = "deepseek_v41_residual_sequence_parallel"


def residual_sequence_parallel(config):
    enabled = _dp2_option(config, RESIDUAL_SEQUENCE_PARALLEL)
    if enabled and not prefill_query_parallel(config):
        raise ValueError(
            f"{RESIDUAL_SEQUENCE_PARALLEL} requires {PREFILL_QUERY_PARALLEL}"
        )
    if enabled and (
        config.parallel_config.pipeline_parallel_size != 1
        or getattr(config, "lora_config", None) is not None
    ):
        raise ValueError(f"{RESIDUAL_SEQUENCE_PARALLEL} requires PP1 without LoRA")
    return enabled


def prefill_query_parallel(config):
    enabled = _dp2_option(config, PREFILL_QUERY_PARALLEL)
    if enabled and not small_head_attention(config):
        raise ValueError(f"{PREFILL_QUERY_PARALLEL} requires {SMALL_HEAD_ATTENTION}")
    return enabled


def small_head_attention(config):
    return _dp2_option(config, SMALL_HEAD_ATTENTION)


def share_indexer_workspace(config):
    return _dp2_option(config, SHARE_INDEXER_WORKSPACE)


def partition_indexer_queries(config):
    return _dp2_option(config, PARTITION_INDEXER_QUERIES)


def balance_indexer_queries(config):
    enabled = _dp2_option(config, BALANCE_INDEXER_QUERIES)
    if enabled and not partition_indexer_queries(config):
        raise ValueError(
            f"{BALANCE_INDEXER_QUERIES} requires {PARTITION_INDEXER_QUERIES}"
        )
    return enabled


def indexer_graph_token_counts(config):
    """Keep V2's NONE-mode warmup and actual capture on identical row plans."""
    sizes = config.compilation_config.cudagraph_capture_sizes or []
    speculative = getattr(config, "speculative_config", None)
    query_len = max(1, getattr(speculative, "num_speculative_tokens", 0) + 1)
    return frozenset(sizes) | frozenset(
        ((n + query_len - 1) // query_len) * query_len for n in sizes
    )


def _dp2_option(config, name):
    enabled = (getattr(config, "additional_config", None) or {}).get(name, False)
    if type(enabled) is not bool:
        raise ValueError(f"{name} must be a bool")
    if enabled and (
        config.parallel_config.tensor_parallel_size != 8
        or config.parallel_config.data_parallel_size != 2
    ):
        raise ValueError(f"{name} is restricted to the DP2/TP8 deployment")
    return enabled


def indexer_scratch_bytes(config, ratio=1):
    """Existing MetaX persistent-TopK caller scratch, with a stable upper bound."""
    length = (indexer_workspace_tokens(config) + ratio - 1) // ratio
    rows = config.scheduler_config.max_num_batched_tokens
    if partition_indexer_queries(config):
        tp = config.parallel_config.tensor_parallel_size
        sizes = config.compilation_config.cudagraph_capture_sizes or []
        # Keep the default small/unsharded and graph allowance unchanged.
        # The opt-in balanced policy also fits within this existing bound.
        unsharded_rows = max(255, max(sizes, default=0))
        rows = max((rows + tp - 1) // tp, min(rows, unsharded_rows))
    return max(8 * 1024 * 1024, rows * (((length + 4095) // 4096) * 256 + 6) * 4)


def indexer_max_context(config):
    """Logical admission limit. An unset limit uses the full model context."""
    return (config.additional_config or {}).get(INDEXER_LIMIT)


def indexer_workspace_tokens(config):
    model_limit = config.model_config.max_model_len
    limit = indexer_max_context(config)
    if limit is None:
        return model_limit
    if type(limit) is not int or not 32768 <= limit <= model_limit or limit % 64:
        raise ValueError(
            f"{INDEXER_LIMIT} must be a multiple of 64 in [32768, {model_limit}]"
        )
    if config.model_config.hf_config.model_type != "deepseek_v41":
        raise ValueError(f"{INDEXER_LIMIT} requires DeepSeek V4.1")
    block = config.cache_config.block_size or 64
    lookahead = getattr(config.speculative_config, "num_speculative_tokens", 0)
    # A speculative verify step can write past the last logical token.
    return min(model_limit, ((limit + lookahead + block) // block) * block)


LOCAL_SHARED_EXPERT = "deepseek_v41_local_shared_expert"
NODE_EXPERT_PLAN = "deepseek_v41_node_expert_plan"


def uses_node_experts(config):
    """Shared eligibility for request scheduling, sampler and graph replay."""
    options = getattr(config, "additional_config", None) or {}
    if not options.get(NODE_EXPERT_PLAN):
        return False
    p = config.parallel_config
    spec = getattr(config, "speculative_config", None)
    return (
        config.model_config.hf_config.model_type == "deepseek_v41"
        and p.data_parallel_size == 2
        and p.tensor_parallel_size == 8
        and p.pipeline_parallel_size == 1
        and p.enable_expert_parallel
        and not getattr(p, "enable_eplb", False)
        and getattr(spec, "method", None) == "dspark"
        and getattr(spec, "num_speculative_tokens", None) == 1
    )


def local_expert_config(config):
    options = getattr(config, "additional_config", None) or {}
    local_shared = _dp2_option(config, LOCAL_SHARED_EXPERT)
    if local_shared and not residual_sequence_parallel(config):
        raise ValueError(f"{LOCAL_SHARED_EXPERT} requires {RESIDUAL_SEQUENCE_PARALLEL}")
    plan = options.get(NODE_EXPERT_PLAN)
    if NODE_EXPERT_PLAN in options:
        if not isinstance(plan, str) or not plan.strip():
            raise ValueError(f"{NODE_EXPERT_PLAN} requires a nonempty placement path")
        if not local_shared or not uses_node_experts(config):
            raise ValueError(
                "Node-local experts require V4.1 DP2/TP8/PP1, static EP16, "
                "a local shared expert and one DSpark draft token"
            )
    return local_shared, plan
