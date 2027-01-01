# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Pass existing batch chunk metadata into the native GLM KDA helpers.

Remove the alias adapters when native GLM KDA accepts and forwards the
GDNAttentionMetadata chunk arrays. No numerical kernel or state map is replaced.
"""

import importlib
from contextlib import ExitStack
from functools import wraps

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

from vllm_fl.dispatch.config import get_effective_config

logger = init_logger(__name__)


def _prepared(cu_seqlens, chunk_size, field):
    if (
        cu_seqlens is None
        or cu_seqlens.device.type != "cuda"
        or chunk_size != FLA_CHUNK_SIZE
        or not is_forward_context_available()
    ):
        return None
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return None
    # Read the current context on each call. Do not retain a tensor-address
    # cache across steps or share the per-group RecoverSSM state metadata.
    for item in metadata.values():
        if (
            getattr(item, "prefill_query_start_loc", None) is cu_seqlens
            and getattr(item, "num_prefills", 0) > 0
        ):
            value = getattr(item, field, None)
            if value is not None and value.device == cu_seqlens.device:
                return value
    return None


def _reuse_or_build(original, field):
    @wraps(original)
    def wrapped(cu_seqlens, chunk_size):
        value = _prepared(cu_seqlens, chunk_size, field)
        if value is not None:
            logger.info_once("MetaX GLM KDA consumes prepared prefill %s.", field)
            return value
        return original(cu_seqlens, chunk_size)

    wrapped._fl_metax_prepared_chunks = True
    return wrapped


def install_kda_metadata_reuse(config):
    text = getattr(getattr(config, "model_config", None), "hf_text_config", None)
    choice = get_effective_config().get("kda_metadata", {})
    if not choice.get("reuse_precomputed_chunks", False) or getattr(
        text, "model_type", None
    ) not in ("glm5_next", "glm5_next_text", "glm5_next_mtp"):
        return False
    targets = (
        (
            "vllm.models.glm5next.nvidia.ops.third_party.kda.kernels",
            "prepare_chunk_indices",
            "chunk_indices",
        ),
        (
            "vllm.third_party.flash_linear_attention.ops.chunk_delta_h",
            "prepare_chunk_offsets",
            "chunk_offsets",
        ),
    )
    with ExitStack() as rollback:
        for module_name, name, field in targets:
            module = importlib.import_module(module_name)
            original = getattr(module, name)
            if getattr(original, "_fl_metax_prepared_chunks", False):
                continue
            rollback.callback(setattr, module, name, original)
            setattr(module, name, _reuse_or_build(original, field))
        rollback.pop_all()
    return True
