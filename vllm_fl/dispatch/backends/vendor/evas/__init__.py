# Copyright (c) 2026 BAAI. All rights reserved.
"""Evas (LPU) vendor backend for vllm-plugin-FL dispatch.

Provides the LPU attention backend (SDPA prefill + pure-PyTorch paged-attention
decode) and the compatibility patches under ``patches/``.
"""

from .evas import EvasBackend

__all__ = ["EvasBackend"]
