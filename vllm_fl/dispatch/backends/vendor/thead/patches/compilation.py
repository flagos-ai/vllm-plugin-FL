# Copyright (c) 2026 BAAI. All rights reserved.

"""T-Head PPU compilation patches for vLLM 0.32.

Removal condition: delete this module once upstream vLLM lets Mamba models
without enough cache blocks for FULL decode graphs fall back automatically
instead of raising during cudagraph resolution.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

_STATE: dict = {"installed": False}


def install_thead_compilation_patches() -> None:
    """Allow Mamba models to start with PIECEWISE graphs on T-Head.

    Upstream ``CompilationConfig.resolve_cudagraph_mode_and_sizes`` raises
    ``ValueError`` when a Mamba model requests FULL decode graphs and
    ``max_num_seqs`` exceeds the available Mamba cache blocks (#656). On the
    default non-eager startup path ``max_num_seqs`` comes from vLLM's batch
    defaults (1024 on large cards), while the PPU Mamba cache typically has
    fewer blocks, so the model cannot start at all.

    Downgrade the requested mode to PIECEWISE (or NONE when piecewise is not
    available) with a warning before delegating to upstream; FULL decode
    graphs remain usable by lowering ``max_num_seqs`` or raising
    ``gpu_memory_utilization``.
    """
    if _STATE["installed"]:
        return

    from vllm.config.compilation import CompilationConfig, CUDAGraphMode

    original = CompilationConfig.resolve_cudagraph_mode_and_sizes
    if getattr(original, "_vllm_fl_thead_mamba_fallback", False):
        _STATE["installed"] = True
        return

    def resolve_cudagraph_mode_and_sizes(
        self,
        min_cg_support,
        min_cg_attn_backend,
        uniform_decode_query_len=1,
        use_v2_model_runner=False,
        kv_cache_config=None,
        max_num_reqs=None,
        is_profiling=False,
        piecewise_capture_available=True,
    ):
        mode = self.cudagraph_mode
        if (
            not is_profiling
            and kv_cache_config is not None
            and max_num_reqs is not None
            and mode is not None
            and mode.has_full_cudagraphs()
            and getattr(kv_cache_config, "has_mamba_layers", False)
            and max_num_reqs > getattr(kv_cache_config, "num_blocks", 0)
        ):
            fallback = (
                CUDAGraphMode.PIECEWISE
                if mode.has_piecewise_cudagraphs()
                else CUDAGraphMode.NONE
            )
            logger.warning(
                "T-Head: downgrading cudagraph_mode from %s to %s because "
                "max_num_seqs (%d) exceeds available Mamba cache blocks (%d). "
                "Each decode sequence requires one Mamba cache block, so FULL "
                "decode graph capture cannot proceed; lower max_num_seqs to "
                "at most %d or increase gpu_memory_utilization to keep it.",
                mode,
                fallback,
                max_num_reqs,
                kv_cache_config.num_blocks,
                kv_cache_config.num_blocks,
            )
            self.cudagraph_mode = fallback

        return original(
            self,
            min_cg_support,
            min_cg_attn_backend,
            uniform_decode_query_len=uniform_decode_query_len,
            use_v2_model_runner=use_v2_model_runner,
            kv_cache_config=kv_cache_config,
            max_num_reqs=max_num_reqs,
            is_profiling=is_profiling,
            piecewise_capture_available=piecewise_capture_available,
        )

    resolve_cudagraph_mode_and_sizes._vllm_fl_thead_mamba_fallback = True
    CompilationConfig.resolve_cudagraph_mode_and_sizes = (
        resolve_cudagraph_mode_and_sizes
    )
    _STATE["installed"] = True
    logger.info(
        "T-Head: installed Mamba cudagraph fallback for Mamba cache block limits"
    )
