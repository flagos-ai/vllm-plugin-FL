# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-external PLE preparation for the vLLM 0.32 MetaX runner."""

from __future__ import annotations

from functools import wraps

import numpy as np

from .qwen3_8_flash_next_ple import _mrv1_prepare
from .qwen3_8_flash_next_sampling import install_sampling_contract


def is_metax():
    # Keep the worker hook importable before model runtime modules are loaded.
    from vllm.platforms import current_platform

    return getattr(current_platform, "vendor_name", None) == "metax"


def _uses_ple(runner):
    if not is_metax():
        return False
    config = runner.model_config.hf_text_config
    return bool(
        (
            getattr(config, "supports_qwen38_ngram_context", False)
            or getattr(config, "model_type", None) in {"qwen4_exp", "qwen4_exp_text"}
        )
        and getattr(config, "ple_layer_ids", ())
    )


def _install_static_block_table_reuse(runner):
    """Reuse identical active CPU rows only for the same unmodified GPU buffer."""
    if not runner.vllm_config.additional_config.get(
        "qwen38_reuse_static_metadata", False
    ):
        return
    import torch

    owner = runner.input_batch.block_table
    if getattr(runner, "_qwen38_static_tables_owner", None) is owner:
        return
    for table in owner.block_tables:
        if getattr(table, "_qwen38_commit_cached", False):
            continue
        original = table.commit_block_table
        cache = {}

        @wraps(original)
        def commit(num_reqs, _table=table, _original=original, _cache=cache):
            buffer = _table.block_table
            source = buffer.np[:num_reqs]
            gpu = buffer.gpu
            versioned = not gpu.is_inference()
            stream = torch.cuda.current_stream(gpu.device).cuda_stream
            snapshot = _cache.get("snapshot")
            if (
                versioned
                and _cache.get("gpu") is gpu
                and _cache.get("version") == gpu._version
                and _cache.get("stream") == stream
                and snapshot is not None
                and source.shape == snapshot.shape
                and np.array_equal(source, snapshot)
            ):
                return None
            result = _original(num_reqs)
            if versioned:
                # Retaining the GPU owner prevents allocator address reuse.
                _cache.update(
                    gpu=gpu,
                    version=gpu._version,
                    snapshot=source.copy(),
                    stream=stream,
                )
            else:
                _cache.clear()
            return result

        table.commit_block_table = commit
        table._qwen38_commit_cached = True
    runner._qwen38_static_tables_owner = owner


def install_qwen38_runner_hooks(runner_cls):
    """One idempotent, model-guarded preparation hook for ModelRunnerFL/MRV1."""
    if not is_metax():
        return
    if runner_cls.__dict__.get("_qwen38_ple_hooks_installed", False):
        return
    original_init = runner_cls.__init__
    original_kwargs = runner_cls._init_model_kwargs
    original_dummy = runner_cls._dummy_run
    original_attn = runner_cls._build_attention_metadata
    original_capture = getattr(runner_cls, "_warmup_and_capture", None)
    original_dispatch = getattr(
        runner_cls, "_determine_batch_execution_and_padding", None
    )

    @wraps(original_init)
    def runner_init(self, *args, **kwargs):
        config = kwargs.get("vllm_config", args[0] if args else None)
        if config is not None and is_metax():
            text_config = config.model_config.hf_text_config
            if getattr(text_config, "model_type", None) in {
                "qwen4_exp",
                "qwen4_exp_text",
            } and getattr(text_config, "ple_layer_ids", ()):
                if config.speculative_config is not None:
                    raise NotImplementedError("Qwen3.8 on MetaX requires MTP off")
                from vllm_fl.dispatch.backends.vendor.metax.patches.topk_topp_sampler import (
                    install_metax_sampling_patches,
                )

                install_metax_sampling_patches()
        result = original_init(self, *args, **kwargs)
        if _uses_ple(self):
            install_sampling_contract(self.input_batch)
            _install_static_block_table_reuse(self)
        return result

    @wraps(original_kwargs)
    def model_kwargs(self, *args, **kwargs):
        result = original_kwargs(self, *args, **kwargs)
        if _uses_ple(self):
            install_sampling_contract(self.input_batch)
            _install_static_block_table_reuse(self)
            result.update(_mrv1_prepare(self))
        return result

    @wraps(original_dummy)
    def dummy_run(self, num_tokens, *args, **kwargs):
        if not _uses_ple(self):
            return original_dummy(self, num_tokens, *args, **kwargs)
        previous = getattr(self, "_qwen38_dummy_tokens", None)
        self._qwen38_dummy_tokens = num_tokens
        try:
            return original_dummy(self, num_tokens, *args, **kwargs)
        finally:
            self._qwen38_dummy_tokens = previous

    @wraps(original_attn)
    def attention_metadata(self, *args, **kwargs):
        if not _uses_ple(self):
            return original_attn(self, *args, **kwargs)
        if self.vllm_config.additional_config.get("qwen38_fused_qsa_metadata", False):
            from vllm_fl.models.qwen4_exp.metax.common.qsa_packing import (
                qsa_metadata_build_scope,
            )

            with qsa_metadata_build_scope():
                return original_attn(self, *args, **kwargs)
        return original_attn(self, *args, **kwargs)

    if original_dispatch is not None:

        @wraps(original_dispatch)
        def dispatch(self, *args, **kwargs):
            # Native KV setup can replace InputBatch after runner construction.
            uses_ple = _uses_ple(self)
            if uses_ple:
                install_sampling_contract(self.input_batch)
                _install_static_block_table_reuse(self)
            if uses_ple and getattr(self, "_qwen38_dummy_tokens", None) is None:
                nreq = kwargs.get("num_reqs", args[1] if len(args) > 1 else 0)
                batch = self.input_batch
                if np.any(
                    batch.num_computed_tokens_cpu[:nreq]
                    < batch.num_prompt_tokens[:nreq]
                ):
                    # A two-token prompt or final prefill chunk can match K1's
                    # uniform decode shape. Its recurrent initialization must
                    # still execute eagerly, independent of tensor shape.
                    kwargs["force_eager"] = True
            return original_dispatch(self, *args, **kwargs)

        runner_cls._determine_batch_execution_and_padding = dispatch

    @wraps(original_capture)
    def warmup_and_capture(self, *args, **kwargs):
        enabled = _uses_ple(self) and self.vllm_config.additional_config.get(
            "qwen38_qsa_length_buckets", False
        )
        if not enabled:
            return original_capture(self, *args, **kwargs)
        from vllm_fl.models.qwen4_exp.metax.common.qsa_cache import (
            qsa_capture_columns,
        )

        # Largest first allows the shared graph pool to reuse its allocations.
        # The original warmup/capture method also participates in graph-memory
        # profiling, so its estimate includes all four score-width variants.
        for columns in (0, 8192, 2048, 512):
            with qsa_capture_columns(columns):
                original_capture(self, *args, **kwargs)
        return None

    if original_capture is not None:
        runner_cls._warmup_and_capture = warmup_and_capture
    runner_cls.__init__ = runner_init
    runner_cls._init_model_kwargs = model_kwargs
    runner_cls._dummy_run = dummy_run
    runner_cls._build_attention_metadata = attention_metadata
    runner_cls._qwen38_ple_hooks_installed = True
