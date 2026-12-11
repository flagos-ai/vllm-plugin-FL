# Copyright (c) 2026 BAAI. All rights reserved.

"""Real-triggered lifecycle contracts for the Ascend patch registry.

``apply_ascend_patches``
(vllm_fl/dispatch/backends/vendor/ascend/patch.py) is the production
startup path that installs every Ascend monkey-patch; the unit suite only
ever exercises fragments of it with the sub-patches stubbed out, so the
full chain (including ``patch_op_cls``, ``patch_fused_moe`` and
``patch_vision_position_interpolation``, whose bodies never ran) and the
already-complete early return are asserted here for real. The
``refresh_block_size`` cache-alignment branches that need no engine are
pinned alongside.
"""

import os
from types import SimpleNamespace

import pytest

# Platform gating follows the vendor-scoped contract pattern:
# tests/run.py exports the active CI platform as FL_TEST_PLATFORM, and
# this module's run scope is the Ascend platform recorded in
# tests/platforms/ascend.yaml (device 910c) with its CI entry in
# .github/workflows/ci.yml (test-ascend). On any other recorded platform
# the module is skipped by platform name instead of probing torch_npu,
# so on Ascend itself a missing torch_npu surfaces while importing the
# vendor backend - a hard failure, not a skip. An unset variable means
# a direct pytest run, in which case the production import runs
# normally.
_platform = os.environ.get("FL_TEST_PLATFORM")
if _platform and _platform != "ascend":
    pytest.skip(
        "Ascend-only contract test; run scope recorded in "
        "tests/platforms/ascend.yaml and .github/workflows/ci.yml "
        f"test-ascend (active platform: {_platform})",
        allow_module_level=True,
    )

import vllm_fl.dispatch.backends.vendor.ascend.patch as ascend_patch
from vllm_fl.dispatch.backends.vendor.ascend.patch import refresh_block_size


@pytest.fixture
def unpatched_ascend_registry(monkeypatch):
    from vllm.model_executor import custom_op

    # vLLM keeps the shared OOT registry when coverage fixtures evict and
    # re-import vllm_fl modules. Resetting only the flags leaves old classes
    # registered under the same names, even if their identities changed.
    ascend_names = {
        "QwenGatedDeltaNetAttention",
        "MMEncoderAttention",
        "VocabParallelEmbedding",
    }
    monkeypatch.setattr(
        custom_op,
        "op_registry_oot",
        {
            name: op
            for name, op in custom_op.op_registry_oot.items()
            if name not in ascend_names
        },
    )
    monkeypatch.setitem(ascend_patch._patch_state, "complete", False)
    monkeypatch.setitem(ascend_patch._patch_state, "core_applied", False)


def test_apply_ascend_patches_runs_the_full_chain(unpatched_ascend_registry):
    """The unstaged chain installs every production patch for real."""

    ascend_patch.apply_ascend_patches()

    assert ascend_patch._patch_state["core_applied"] is True
    assert ascend_patch._patch_state["complete"] is True

    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.models import qwen3_vl
    from vllm.v1.worker import mamba_utils

    import vllm_fl.ops.fused_moe.fused_moe as fused_moe_lib
    from vllm_fl.dispatch.backends.vendor.ascend.impl.batch_memcpy import (
        batch_memcpy,
        batch_memcpy_kernel,
    )
    from vllm_fl.dispatch.backends.vendor.ascend.impl.fused_moe import (
        fused_experts_impl as ascend_fused_experts_impl,
    )
    from vllm_fl.dispatch.backends.vendor.ascend.impl.gdn import (
        AscendQwenGatedDeltaNetAttention,
    )
    from vllm_fl.dispatch.backends.vendor.ascend.impl.mm_encoder_attention import (
        AscendMMEncoderAttention,
    )
    from vllm_fl.dispatch.backends.vendor.ascend.impl.vocab_parallel_embedding import (
        AscendVocabParallelEmbedding,
    )

    # Mamba state copy: the Ascend-safe kernel and pointer dtype bridge.
    assert mamba_utils.batch_memcpy is batch_memcpy
    assert mamba_utils.batch_memcpy_kernel is batch_memcpy_kernel
    assert mamba_utils.MambaCopyBuffers.create.__func__._vllm_fl_ascend_patched

    # Vision interpolation: the CUDA-oriented launch grid is replaced by
    # the tensor reference.
    assert (
        qwen3_vl.triton_pos_embed_interpolate is qwen3_vl.pos_embed_interpolate_native
    )

    # Fused MoE: the plugin entry point forwards to the Ascend impl.
    assert fused_moe_lib.fused_experts_impl is ascend_fused_experts_impl

    # OOT op registrations.
    assert op_registry_oot.get("QwenGatedDeltaNetAttention") is (
        AscendQwenGatedDeltaNetAttention
    )
    assert op_registry_oot.get("MMEncoderAttention") is AscendMMEncoderAttention
    assert op_registry_oot.get("VocabParallelEmbedding") is (
        AscendVocabParallelEmbedding
    )


def test_apply_ascend_patches_is_idempotent(unpatched_ascend_registry):
    """A completed registry short-circuits instead of re-installing."""
    ascend_patch.apply_ascend_patches()
    from vllm.v1.worker import mamba_utils

    installed_create = mamba_utils.MambaCopyBuffers.create.__func__
    assert ascend_patch._patch_state["complete"] is True

    ascend_patch.apply_ascend_patches()

    assert ascend_patch._patch_state["complete"] is True
    # The short-circuit must not double-wrap the installed classmethod.
    assert mamba_utils.MambaCopyBuffers.create.__func__ is installed_create


def _config(cache_config, scheduler_config, model_config):
    return SimpleNamespace(
        cache_config=cache_config,
        scheduler_config=scheduler_config,
        model_config=model_config,
    )


def test_refresh_block_size_without_cache_config_returns_early():
    vllm_config = _config(None, None, None)
    refresh_block_size(vllm_config)


def test_refresh_block_size_fills_missing_block_size():
    cache_config = SimpleNamespace(block_size=None)
    vllm_config = _config(
        cache_config,
        scheduler_config=None,
        model_config=SimpleNamespace(
            is_hybrid=False,
            hf_text_config=SimpleNamespace(model_type="qwen3_moe"),
        ),
    )

    refresh_block_size(vllm_config)

    assert cache_config.block_size == 128


def test_refresh_block_size_keeps_qwen3_next_block_size():
    """qwen3_next keeps its mamba-aligned page size; no generic upgrade."""
    cache_config = SimpleNamespace(block_size=64, enable_prefix_caching=True)
    vllm_config = _config(
        cache_config,
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        model_config=SimpleNamespace(
            is_hybrid=False,
            hf_text_config=SimpleNamespace(model_type="qwen3_next"),
        ),
    )

    refresh_block_size(vllm_config)

    assert cache_config.block_size == 64


def test_refresh_block_size_upgrades_generic_model_with_prefix_caching(caplog):
    cache_config = SimpleNamespace(block_size=64, enable_prefix_caching=True)
    vllm_config = _config(
        cache_config,
        scheduler_config=SimpleNamespace(enable_chunked_prefill=False),
        model_config=SimpleNamespace(
            is_hybrid=False,
            hf_text_config=SimpleNamespace(model_type="qwen3_moe"),
        ),
    )

    with caplog.at_level("INFO"):
        refresh_block_size(vllm_config)

    assert cache_config.block_size == 128
    assert "Block size is set to" in caplog.text


def test_refresh_block_size_upgrades_generic_model_with_chunked_prefill():
    cache_config = SimpleNamespace(block_size=64, enable_prefix_caching=False)
    vllm_config = _config(
        cache_config,
        scheduler_config=SimpleNamespace(enable_chunked_prefill=True),
        model_config=SimpleNamespace(
            is_hybrid=False,
            hf_text_config=SimpleNamespace(model_type="qwen3_moe"),
        ),
    )

    refresh_block_size(vllm_config)

    assert cache_config.block_size == 128
