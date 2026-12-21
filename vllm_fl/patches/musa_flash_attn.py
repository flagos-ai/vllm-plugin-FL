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

"""Route vLLM's FlashAttention backend to the MUSA vendor FA2 interface.

Why this patch exists
---------------------
``vllm.v1.attention.backends.fa_utils`` only builds its FA entry points on CUDA.
On MUSA that branch is skipped, ``is_flash_attn_varlen_func_available()``
returns False, and selecting ``FLASH_ATTN`` fails with "FlashAttention version
not detected". The remaining backend, ``TRITON_ATTN``, degrades badly with
sequence length on S5000 (measured 13.3 s vs 1.0 s per 16k request).

The MUSA image ships ``flash_attn_interface`` (upstream FA2-style API). This
patch wires it into ``fa_utils`` so the regular vLLM FLASH_ATTN backend works.

Timing constraint
-----------------
``vllm.v1.attention.backends.flash_attn`` imports ``flash_attn_varlen_func``
from ``fa_utils`` at module import time. The patch must be applied before that
module is imported; ``PlatformFL.get_attn_backend_cls`` is such a point because
the backend class is resolved lazily afterwards.

Scope
-----
Active only on MUSA with the vendor interface present. Other platforms and
backends are untouched. Idempotent.
"""

from __future__ import annotations

from vllm.logger import init_logger

logger = init_logger(__name__)

_installed = False
_varlen_override = None
_UNHANDLED = object()


def set_musa_varlen_override(override) -> None:
    """Install an optional override for varlen attention.

    The override receives the sanitized vendor arguments and returns
    ``musa_flash_attn._UNHANDLED`` to fall back to the vendor FA2 function.
    """
    global _varlen_override
    _varlen_override = override


_FLASH_ATTN_CONDITIONAL_IMPORTS = frozenset(
    {
        "flash_attn_varlen_func",
        "get_scheduler_metadata",
        "reshape_and_cache_flash",
        "flash_attn_supports_sinks",
    }
)
_ABSENT = object()


def _musa_fa2_available() -> bool:
    try:
        import flash_attn_interface  # noqa: F401
    except ImportError:
        return False
    if not callable(getattr(flash_attn_interface, "flash_attn_varlen_func", None)):
        return False
    try:
        import torch
        import torch_musa  # noqa: F401

        return torch.musa.is_available()
    except Exception:
        return False


def apply_musa_flash_attn_patch() -> bool:
    """Install the MUSA FA2 bindings in ``vllm...fa_utils``. Idempotent."""
    global _installed
    if _installed:
        return True
    if not _musa_fa2_available():
        return False

    try:
        # Resolve through sys.modules so a caller that replaces the module
        # (tests, or a vendor fork) patches the object it actually controls;
        # ``import ... as`` would return the parent package attribute and skip
        # the replacement.
        import importlib
        import sys

        from flash_attn_interface import flash_attn_varlen_func as _vendor_varlen

        try:
            from flash_attn_interface import (
                get_scheduler_metadata as _vendor_scheduler_metadata,
            )
        except ImportError:

            def _vendor_scheduler_metadata(*args, **kwargs):
                raise NotImplementedError(
                    "MUSA FA2 does not support scheduler metadata."
                )

        from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
            triton_reshape_and_cache_flash,
        )
    except ImportError as exc:
        logger.debug("MUSA FlashAttention patch is unavailable: %s", exc)
        return False

    fa_utils = sys.modules.get("vllm.v1.attention.backends.fa_utils")
    if fa_utils is None:
        fa_utils = importlib.import_module("vllm.v1.attention.backends.fa_utils")

    def make_varlen_wrapper(target):
        def flash_attn_varlen_func(
            q,
            k,
            v,
            max_seqlen_q,
            cu_seqlens_q,
            max_seqlen_k,
            cu_seqlens_k=None,
            seqused_k=None,
            q_v=None,
            dropout_p=0.0,
            softmax_scale=None,
            causal=False,
            window_size=None,
            softcap=0.0,
            alibi_slopes=None,
            deterministic=False,
            return_attn_probs=False,
            block_table=None,
            return_softmax_lse=False,
            out=None,
            scheduler_metadata=None,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            num_splits=0,
            output_scale=None,
            fa_version=None,
            s_aux=None,
            cp_world_size=1,
            cp_rank=0,
            cp_tot_seqused_k=None,
            mask_mod=None,
            block_sparse_tensors=None,
            aux_tensors=None,
            aux_tensor_leading_dims=None,
            dynamic_causal=None,
        ):
            # vLLM's public FA interface has q_v/dropout_p and a different
            # positional order than the MUSA vendor FA2 interface. Translate
            # only the supported subset and fail loudly for unsupported args.
            if dropout_p not in (0, 0.0):
                raise NotImplementedError("MUSA FA2 does not support dropout_p > 0.")
            if alibi_slopes is not None:
                raise ValueError("MUSA FA2 does not support alibi_slopes.")
            if fa_version is not None and int(fa_version) != 2:
                raise ValueError(
                    f"MUSA FA2 only supports fa_version=2, got {fa_version}."
                )
            for name, value in (
                ("output_scale", output_scale),
                ("mask_mod", mask_mod),
                ("block_sparse_tensors", block_sparse_tensors),
                ("aux_tensor_leading_dims", aux_tensor_leading_dims),
                ("dynamic_causal", dynamic_causal),
                ("aux_tensors", aux_tensors),
            ):
                if value is not None:
                    raise NotImplementedError(f"MUSA FA2 does not support {name}.")
            if window_size is None:
                window_size = (-1, -1)
            return target(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                seqused_k=seqused_k,
                qv=q_v,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                deterministic=deterministic,
                return_attn_probs=return_attn_probs,
                block_table=block_table,
                return_softmax_lse=return_softmax_lse,
                out=out,
                scheduler_metadata=scheduler_metadata,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                num_splits=num_splits,
                s_aux=s_aux,
                cp_world_size=cp_world_size,
                cp_rank=cp_rank,
                cp_tot_seqused_k=cp_tot_seqused_k,
            )

        return flash_attn_varlen_func

    def _dispatch_varlen(*args, **kwargs):
        if _varlen_override is not None:
            result = _varlen_override(*args, **kwargs)
            if result is not _UNHANDLED:
                return result
        return _vendor_varlen(*args, **kwargs)

    flash_attn_varlen_func = make_varlen_wrapper(_dispatch_varlen)

    # The vendor interface is FA2-only. Every version probe must report 2 so
    # the FLASH_ATTN backend does not take the FA3/FA4 capability path (MUSA
    # capability numbers are not NVIDIA SM values and would mis-dispatch).
    def get_flash_attn_version(*args, **kwargs):
        return 2

    def is_fa_version_supported(fa_version: int) -> bool:
        return int(fa_version) == 2

    replacements = {
        "flash_attn_varlen_func": flash_attn_varlen_func,
        "get_scheduler_metadata": _vendor_scheduler_metadata,
        # No _C_cache_ops.reshape_and_cache_flash on MUSA; the Triton
        # implementation is the portable fallback already used by TRITON_ATTN.
        "reshape_and_cache_flash": triton_reshape_and_cache_flash,
        "compile_flash_attn_varlen_func_from_specs": None,
        "is_flash_attn_varlen_func_available": lambda: True,
        "get_flash_attn_version": get_flash_attn_version,
        "is_fa_version_supported": is_fa_version_supported,
        # These feature probes gate optional arguments the vendor API lacks.
        "flash_attn_supports_sinks": lambda: False,
        "flash_attn_supports_mla": lambda: False,
    }

    modules = [fa_utils]
    flash_attn_module = sys.modules.get("vllm.v1.attention.backends.flash_attn")
    if flash_attn_module is not None:
        modules.append(flash_attn_module)

    originals = {}
    applied = []
    try:
        for module in modules:
            for name, replacement in replacements.items():
                if (
                    module is not fa_utils
                    and not hasattr(module, name)
                    and name not in _FLASH_ATTN_CONDITIONAL_IMPORTS
                ):
                    continue
                originals[(module, name)] = getattr(module, name, _ABSENT)
                setattr(module, name, replacement)
                applied.append((module, name))
    except Exception:
        for module, name in reversed(applied):
            original = originals[(module, name)]
            if original is _ABSENT:
                if hasattr(module, name):
                    delattr(module, name)
            else:
                setattr(module, name, original)
        raise
    _installed = True
    logger.info(
        "MUSA FlashAttention v2 bindings installed in fa_utils; "
        "KV cache updates use Triton reshape_and_cache_flash"
    )
    return True
