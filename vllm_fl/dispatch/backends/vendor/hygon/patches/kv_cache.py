# Copyright (c) 2026 BAAI. All rights reserved.

"""Hygon KV cache binding compatibility for MTP attention layers."""

from __future__ import annotations

import functools
import logging
import sys
from collections import defaultdict

logger = logging.getLogger(__name__)


def patch_bind_kv_cache() -> None:
    """Allow Hygon's FL runner to bind multiple caches with one layer index.

    Mirrors vLLM 0.24's binding semantics, relaxing only its platform gate.
    Recheck this implementation against worker/utils.py when upgrading vLLM.
    """
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", "").lower() != "hygon":
        return

    import vllm.v1.worker.utils as worker_utils

    current_bind = worker_utils.bind_kv_cache
    if not getattr(current_bind, "_vllm_fl_hygon_kv_patched", False):
        original_bind = current_bind
        binding_logged = False

        @functools.wraps(original_bind)
        def bind_kv_cache_hygon(
            kv_caches, forward_context, runner_kv_caches, num_attn_module=1
        ):
            nonlocal binding_logged
            from vllm.platforms import current_platform

            if getattr(current_platform, "vendor_name", "").lower() != "hygon":
                return original_bind(
                    kv_caches, forward_context, runner_kv_caches, num_attn_module
                )

            assert len(runner_kv_caches) == 0
            index2name = defaultdict(list)
            for layer_name in kv_caches:
                index2name[
                    worker_utils.extract_layer_index(layer_name, num_attn_module)
                ].append(layer_name)

            for layer_index in sorted(index2name):
                for layer_name in index2name[layer_index]:
                    runner_kv_caches.append(kv_caches[layer_name])

            for layer_name, kv_cache in kv_caches.items():
                forward_context[layer_name].kv_cache = kv_cache

            if not binding_logged:
                duplicates = {
                    index: names
                    for index, names in index2name.items()
                    if len(names) > 1
                }
                logger.info(
                    "Hygon KV cache binding active: layers=%d, "
                    "duplicate layer indices=%s",
                    len(kv_caches),
                    duplicates,
                )
                binding_logged = True

        bind_kv_cache_hygon._vllm_fl_hygon_kv_patched = True
        worker_utils.bind_kv_cache = bind_kv_cache_hygon
        logger.info("Installed Hygon KV cache binding compatibility patch")

    # A from-import made before installation retains the old function object.
    # Do not import the runner here: that can create an initialization cycle.
    runner = sys.modules.get("vllm_fl.worker.model_runner")
    if runner is not None:
        runner.bind_kv_cache = worker_utils.bind_kv_cache


__all__ = ["patch_bind_kv_cache"]
