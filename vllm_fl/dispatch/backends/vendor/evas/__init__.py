# Copyright (c) 2026 BAAI. All rights reserved.
"""Evas (LPU) vendor backend for vllm-plugin-FL dispatch.

Provides the LPU attention backend (FlagGems-vLLM EVAS Triton
``flash_attn_varlen_func`` for prefill and paged decode) and the
compatibility patches under ``patches/``.
"""

from .evas import EvasBackend

__all__ = ["EvasBackend"]
