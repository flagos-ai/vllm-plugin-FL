# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build MRotaryEmbedding cos/sin caches on the host on MUSA.

The upstream MRotaryEmbedding cache builder runs scalar exponentiation on the
accelerator. On MUSA that reaches the PrivateUse1 host-scalar copy path and
fails during model construction. Building the cache under ``torch.device("cpu")``
and moving the finished tensor matches the HuggingFace reference while leaving
the upstream Inductor graph and MRoPE kernels unchanged.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_installed = False
_registration_state = None


def _musa() -> bool:
    try:
        import torch
        import torch_musa  # noqa: F401

        return torch.musa.is_available()
    except Exception:
        return False


def apply_musa_mrope_cache_patch() -> bool:
    """Wrap ``MRotaryEmbedding._compute_cos_sin_cache`` on MUSA."""
    global _installed, _registration_state
    if _installed:
        state = _registration_state
        if state is None:
            return True
        model_cls, original_cache = state
        current_cache = getattr(model_cls, "_compute_cos_sin_cache", None)
        if getattr(current_cache, "_vllm_fl_mrope_cpu_cache", False):
            return True
        if current_cache is not original_cache:
            logger.warning(
                "MRoPE host-cache wrapper was externally replaced; not stacking"
            )
            return False
        _installed = False
        _registration_state = None
    if not _musa():
        return False
    try:
        from vllm.model_executor.layers.rotary_embedding.mrope import (
            MRotaryEmbedding,
        )

        from vllm_fl.ops.rotary_embedding import compute_rope_cache_on_host
    except ImportError:
        return False

    original_cache = getattr(MRotaryEmbedding, "_compute_cos_sin_cache", None)
    if not callable(original_cache):
        return False
    if getattr(original_cache, "_vllm_fl_mrope_cpu_cache", False):
        _installed = True
        _registration_state = None
        return True

    def _compute_cos_sin_cache_on_host(self):
        return compute_rope_cache_on_host(lambda: original_cache(self))

    _compute_cos_sin_cache_on_host._vllm_fl_mrope_cpu_cache = True
    try:
        MRotaryEmbedding._compute_cos_sin_cache = _compute_cos_sin_cache_on_host
    except Exception:
        logger.exception("Failed to install the MRoPE host-cache wrapper")
        return False

    _registration_state = (MRotaryEmbedding, original_cache)
    _installed = True
    return True


def unapply_musa_mrope_cache_patch() -> bool:
    """Restore the upstream MRotaryEmbedding cache builder."""
    global _installed, _registration_state
    if not _installed:
        return False
    state = _registration_state
    if state is None:
        _installed = False
        return False

    model_cls, original_cache = state
    current_cache = getattr(model_cls, "_compute_cos_sin_cache", None)
    if not getattr(current_cache, "_vllm_fl_mrope_cpu_cache", False):
        if current_cache is original_cache:
            _installed = False
            _registration_state = None
        else:
            logger.warning(
                "Skipping restore of externally replaced MRoPE cache builder"
            )
        return False
    model_cls._compute_cos_sin_cache = original_cache
    _installed = False
    _registration_state = None
    return True


__all__ = ["apply_musa_mrope_cache_patch", "unapply_musa_mrope_cache_patch"]
