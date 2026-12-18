# Copyright (c) 2026 BAAI. All rights reserved.
"""EVAS-specific adjustments to vLLM platform configuration.

Called from ``PlatformFL.apply_config_platform_defaults`` and
``PlatformFL.check_and_update_config`` for the LPU/EVAS vendor only, so no
other backend sees these changes.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

# EVAS segmented LPUGraph policy. The graph mode and capture sizes come from
# the user's compilation config; these two constants only narrow them to what
# the recorded gate has validated.
#   * The validated graph topologies use TP1 or TP4 with PP=DP=1.
#   * 8 is the largest decode bucket the 0.5 gate exercises; the shared TaskMem
#     descriptor pool is finite, so larger buckets stay uncompiled.
EVAS_GRAPH_TP_SIZES = (1, 4)
EVAS_MAX_CUDAGRAPH_SIZE = 8


def configure_evas_platform_defaults(vllm_config) -> None:
    """Use native segmented LPUGraph decode capture without Dynamo/Inductor."""
    from vllm.config.compilation import CompilationMode

    vllm_config.compilation_config.mode = CompilationMode.NONE


def update_evas_config(vllm_config) -> None:
    """Apply EVAS scheduling, compilation and LPUGraph capture policy."""
    from vllm.config import CUDAGraphMode
    from vllm.config.compilation import CompilationMode

    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config
    compilation_config = vllm_config.compilation_config
    _async_scheduling = getattr(scheduler_config, "async_scheduling", False)

    if _async_scheduling is not False:
        # EVAS LPU: async scheduling overlaps the next step's
        # CPU->LPU input copies with the current step's compute.
        # On this driver the overlap races the small-pool allocator
        # and the static graph input buffers, so turn it off rather
        # than shipping a known race. An explicit
        # ``--no-async-scheduling`` is already honoured.
        logger.warning_once(
            "EVAS: disabling async scheduling; step overlap races "
            "LPU static graph buffers and small-pool allocations."
        )
        scheduler_config.async_scheduling = False

    # EVAS collectives run through the zccl (flashevo xccl) backend;
    # vLLM's custom all-reduce assumes CUDA P2P/NVLink kernels.
    parallel_config.disable_custom_all_reduce = True
    if getattr(parallel_config, "enable_batch_sharded_sampling", False):
        logger.warning_once(
            "EVAS: disabling enable_batch_sharded_sampling because "
            "BatchSharder relies on all_to_all_single, which is not "
            "validated on the EVAS collective backend."
        )
        parallel_config.enable_batch_sharded_sampling = False

    compilation_config.mode = CompilationMode.NONE
    compilation_config.cudagraph_mm_encoder = False

    tp = getattr(parallel_config, "tensor_parallel_size", 1)
    pp = getattr(parallel_config, "pipeline_parallel_size", 1)
    dp = getattr(parallel_config, "data_parallel_size", 1)
    graph_mode = compilation_config.cudagraph_mode
    if graph_mode != CUDAGraphMode.NONE and (
        tp not in EVAS_GRAPH_TP_SIZES or pp != 1 or dp != 1
    ):
        logger.info(
            "EVAS: disabling LPUGraph for TP=%d PP=%d DP=%d. "
            "Validated topologies use TP1 or TP4 with PP=DP=1.",
            tp,
            pp,
            dp,
        )
        compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        compilation_config.cudagraph_capture_sizes = []
        compilation_config.max_cudagraph_capture_size = 0
        graph_mode = CUDAGraphMode.NONE

    if graph_mode != CUDAGraphMode.NONE:
        candidates = sorted(
            {
                size
                for size in compilation_config.cudagraph_capture_sizes or ()
                if 0 < size <= EVAS_MAX_CUDAGRAPH_SIZE
            }
        )
        max_num_seqs = getattr(scheduler_config, "max_num_seqs", None)
        if max_num_seqs:
            upper = min(int(max_num_seqs), EVAS_MAX_CUDAGRAPH_SIZE)
            candidates = [s for s in candidates if s <= upper]
        # EVAS SDK 0.2.6 has a fixed device TaskMem descriptor pool
        # shared across uploaded LPUGraphs (~7k-8k nodes total).
        # Dense models and compact MoE models (<=48 layers, e.g.
        # Qwen3.6-35B-A3B with EP=2 fused MoE + packed GDN decode)
        # fit two full buckets ([min, max], e.g. [1, 8]); deeper MoE
        # models (>48 layers or unknown depth) capture one bucket
        # ([max], e.g. [8]) instead of overflowing TaskMem.
        is_moe_model = bool(
            model_config is not None and getattr(model_config, "is_moe", False)
        )
        num_layers = None
        if model_config is not None:
            for cfg_attr in ("hf_text_config", "hf_config"):
                sub_cfg = getattr(model_config, cfg_attr, None)
                layers = getattr(sub_cfg, "num_hidden_layers", None)
                if isinstance(layers, int) and layers > 0:
                    num_layers = layers
                    break
        is_deep_moe = is_moe_model and (num_layers is None or num_layers > 48)
        if is_deep_moe and len(candidates) > 1:
            sizes = [candidates[-1]]
        elif len(candidates) > 2:
            sizes = [candidates[0], candidates[-1]]
        else:
            sizes = candidates
        if graph_mode.has_full_cudagraphs() and sizes:
            compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
            compilation_config.cudagraph_capture_sizes = sizes
            compilation_config.max_cudagraph_capture_size = max(sizes)
            logger.info(
                "EVAS: capturing segmented LPUGraph decode sizes %s",
                sizes,
            )
        else:
            if graph_mode.has_full_cudagraphs():
                logger.warning(
                    "EVAS LPUGraph capture disabled because none of the "
                    "requested sizes %s fit the supported range 1..%d. "
                    "Falling back to eager execution.",
                    compilation_config.cudagraph_capture_sizes,
                    EVAS_MAX_CUDAGRAPH_SIZE,
                )
            compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            compilation_config.cudagraph_capture_sizes = []
            compilation_config.max_cudagraph_capture_size = 0
