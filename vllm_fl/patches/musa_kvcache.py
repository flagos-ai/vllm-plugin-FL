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

"""Route the MUSA vendor FLASH_ATTN KV-cache write through FlagGems-vllm.

The vendor MUSA FLASH_ATTN backend imports ``reshape_and_cache_flash`` into
two modules at import time. The KV-cache write is a numerical operator
(A1/A3) and belongs in FlagGems-vllm, while this plugin only installs the
runtime route. The patch is platform- and capability-gated, idempotent, and
atomic: target attributes and signatures are validated before any assignment,
and a partial assignment failure restores the original bindings.
"""

from __future__ import annotations

import importlib
import inspect
import threading

from vllm.logger import init_logger

logger = init_logger(__name__)

_TARGET_MODULES = (
    "vllm_musa.v1.attention.backends.fa_utils",
    "vllm_musa.v1.attention.backends.flash_attn",
)
_OP_NAME = "reshape_and_cache_flash"
_NO_DEFAULT = object()
_installed = False
_originals: dict[object, object] = {}
_lock = threading.Lock()
_warned_provider_unavailable = False


def _is_musa_platform() -> bool:
    try:
        from vllm.platforms import current_platform
    except ImportError:
        return False
    return getattr(current_platform, "device_type", "") == "musa"


def _param_signature(param: inspect.Parameter):
    default = param.default
    if default is inspect.Parameter.empty:
        return (param.name, param.kind, _NO_DEFAULT)
    return (param.name, param.kind, type(default).__name__, repr(default))


def _signature_compatible(original, replacement) -> bool:
    """Require matching parameter names, kinds, and defaults."""
    try:
        original_params = [
            _param_signature(param)
            for param in inspect.signature(original).parameters.values()
        ]
        replacement_params = [
            _param_signature(param)
            for param in inspect.signature(replacement).parameters.values()
        ]
    except (TypeError, ValueError):
        return False
    return original_params == replacement_params


def _supports_strided_layouts(flaggems_module) -> bool:
    """Whether the installed FlagGems-vllm writer handles combined K/V views."""
    return hasattr(flaggems_module, "reshape_and_cache_flash_strided")


def _make_contiguous_route(replacement, original):
    """Keep the vendor writer for layouts unsupported by an older provider."""

    def _route(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    ):
        try:
            num_heads = key.size(1)
            head_size = key.size(2)
            contiguous = (
                key.stride(1) == head_size
                and key.stride(2) == 1
                and value.stride(1) == head_size
                and value.stride(2) == 1
                and key_cache.stride(0) == value_cache.stride(0)
                and key_cache.stride(1) == num_heads * head_size
                and key_cache.stride(2) == head_size
                and key_cache.stride(3) == 1
                and value_cache.stride(1) == num_heads * head_size
                and value_cache.stride(2) == head_size
                and value_cache.stride(3) == 1
            )
        except (AttributeError, IndexError, RuntimeError):
            contiguous = False
        if contiguous:
            return replacement(
                key,
                value,
                key_cache,
                value_cache,
                slot_mapping,
                kv_cache_dtype,
                k_scale,
                v_scale,
            )
        return original(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        )

    return _route


def apply_musa_kvcache_patch() -> bool:
    """Route MUSA vendor ``reshape_and_cache_flash`` to FlagGems-vllm.

    Returns ``True`` when installed (this call or an earlier one), and ``False``
    when the patch is not applicable or the optional provider is unavailable.
    No kernel is launched while installing the patch.
    """
    global _installed, _warned_provider_unavailable
    with _lock:
        if _installed:
            return True
        if not _is_musa_platform():
            return False

        try:
            from vllm_fl.utils import use_flaggems_op
        except ImportError:
            return False
        if not use_flaggems_op(_OP_NAME):
            return False

        try:
            flaggems_op = importlib.import_module(
                "flaggems_vllm.ops.reshape_and_cache_flash"
            )
            replacement = getattr(flaggems_op, _OP_NAME)
        except (ImportError, AttributeError) as exc:
            if not _warned_provider_unavailable:
                logger.warning(
                    "FlagGems-vllm reshape_and_cache_flash is unavailable (%s); "
                    "keeping the MUSA vendor KV-cache writer.",
                    exc,
                )
                _warned_provider_unavailable = True
            return False

        modules = []
        for module_name in _TARGET_MODULES:
            try:
                modules.append(importlib.import_module(module_name))
            except ImportError as exc:
                # The platform hook may run before the vendor attention modules
                # are imported; the explicit-attention path retries later.
                logger.debug(
                    "MUSA attention module %s not loaded yet: %s", module_name, exc
                )
                return False

        supports_strided = _supports_strided_layouts(flaggems_op)
        replacements = {}
        for module in modules:
            original = getattr(module, _OP_NAME, None)
            if original is None:
                logger.warning(
                    "MUSA module %s does not expose %s; keeping the vendor writer.",
                    module.__name__,
                    _OP_NAME,
                )
                return False
            if not _signature_compatible(original, replacement):
                logger.warning(
                    "Signature mismatch for %s.%s; keeping the vendor writer.",
                    module.__name__,
                    _OP_NAME,
                )
                return False
            target = replacement
            if not supports_strided:
                target = _make_contiguous_route(replacement, original)
                if not _signature_compatible(original, target):
                    logger.warning(
                        "Cannot install a signature-compatible route for %s.%s.",
                        module.__name__,
                        _OP_NAME,
                    )
                    return False
            replacements[module] = (original, target)

        try:
            for module, (_, target) in replacements.items():
                setattr(module, _OP_NAME, target)
        except Exception:
            for module, (original, _) in replacements.items():
                try:
                    setattr(module, _OP_NAME, original)
                except Exception:
                    logger.exception(
                        "Failed to restore %s.%s during patch rollback.",
                        module.__name__,
                        _OP_NAME,
                    )
            raise

        _originals.clear()
        _originals.update(
            {module: original for module, (original, _) in replacements.items()}
        )
        _installed = True
        logger.info("Routing vllm_musa reshape_and_cache_flash through FlagGems-vllm")
        return True
