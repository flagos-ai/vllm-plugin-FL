# Copyright (c) 2026 BAAI. All rights reserved.
"""Rollback and retry contracts for patches that mark their replacements.

Each patch records its idempotency marker through ``_patch_utils.mark_patched``.
A late failure in the patch group must restore both the module binding and the
marker, so a retry starts from the original callable with no stale marker.
"""

from __future__ import annotations

import sys
import types

import pytest

from vllm_fl.dispatch.backends.vendor.evas import patches
from vllm_fl.dispatch.backends.vendor.evas.patches import (
    _patch_utils,
    bad_words,
    evas_triton_guard,
    fp8_quant,
    gdn_prefill_evas,
    gdn_prefill_state,
    kernel_warmup_guard,
    kv_cache_alloc,
    logit_bias,
    logprob,
    mamba_num_accepted,
    mamba_postprocess_align,
    mm_attn,
    mm_pos_embed,
    nonblocking_copy,
    platform_compat,
    qwen2_moe_gate,
    qwen3_next_qkv_gate,
    rms_norm_operands,
    rotary,
    sum_dtype_guard,
    uva_compat,
)


def _old(*args, **kwargs):
    return "old"


def _install_fake(monkeypatch, name, **attrs):
    parts = name.split(".")
    parent = None
    for index, part in enumerate(parts, start=1):
        prefix = ".".join(parts[:index])
        is_leaf = index == len(parts)
        if is_leaf or prefix not in sys.modules:
            module = types.ModuleType(prefix)
            if not is_leaf:
                module.__path__ = []
            monkeypatch.setitem(sys.modules, prefix, module)
        else:
            module = sys.modules[prefix]
        if parent is not None:
            monkeypatch.setattr(parent, part, module, raising=False)
        parent = module
    for key, value in attrs.items():
        setattr(parent, key, value)
    return parent


def _fail_entry(monkeypatch, fail_fn):
    fail = types.ModuleType(patches.__name__ + ".fakepatch_fail")
    fail.patch_fail = fail_fn
    monkeypatch.setitem(sys.modules, fail.__name__, fail)
    return ("fakepatch_fail", "patch_fail")


@pytest.fixture
def fresh_undo(monkeypatch):
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])
    mark = _patch_utils.undo_mark()
    yield mark
    _patch_utils.undo_to(mark)


@pytest.fixture
def transaction(monkeypatch):
    monkeypatch.setattr(patches, "_applied", False)
    monkeypatch.setattr(patches, "PATCH_ERRORS", {})
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])
    monkeypatch.setattr(platform_compat, "patch_platform_compat", lambda: None)
    monkeypatch.setattr(uva_compat, "apply_uva_compat", lambda: None)

    import vllm.platforms as vllm_platforms

    monkeypatch.setattr(
        vllm_platforms,
        "current_platform",
        types.SimpleNamespace(device_type="lpu", is_rocm=lambda: False),
    )
    mark = _patch_utils.undo_mark()
    yield mark
    _patch_utils.undo_to(mark)


def _assert_group_aborted_and_retried(monkeypatch, entry, fail_fn, restored, installed):
    monkeypatch.setattr(
        patches, "_PATCH_MODULES", (entry, _fail_entry(monkeypatch, fail_fn))
    )
    with pytest.raises(RuntimeError, match="aborted at fakepatch_fail"):
        patches.apply_evas_patches()
    assert patches._applied is False
    restored()
    monkeypatch.setattr(patches, "_PATCH_MODULES", (entry,))
    patches.apply_evas_patches()
    assert patches._applied is True
    installed()


def test_mark_patched_restores_previous_marker(transaction):
    obj = types.SimpleNamespace()
    _patch_utils.mark_patched(obj, "_probe")
    assert _patch_utils.is_patched(obj, "_probe") is True
    _patch_utils.undo_to(transaction)
    assert not hasattr(obj, "_probe")

    obj._probe = "sentinel"
    mark = _patch_utils.undo_mark()
    _patch_utils.mark_patched(obj, "_probe")
    assert obj._probe is True
    _patch_utils.undo_to(mark)
    assert obj._probe == "sentinel"


def test_bad_words_marker_rolls_back_and_retries(monkeypatch, transaction):
    original = _old
    module = _install_fake(
        monkeypatch,
        "vllm.v1.worker.gpu.sample.bad_words",
        apply_bad_words=original,
    )
    captured = {}

    def fail():
        replacement = module.apply_bad_words
        assert replacement is bad_words.apply_bad_words
        assert _patch_utils.is_patched(replacement, "_evas_torch")
        captured["replacement"] = replacement
        raise RuntimeError("late failure")

    def restored():
        assert module.apply_bad_words is original
        assert not hasattr(captured["replacement"], "_evas_torch")

    def installed():
        assert module.apply_bad_words is bad_words.apply_bad_words
        assert _patch_utils.is_patched(bad_words.apply_bad_words, "_evas_torch")

    _assert_group_aborted_and_retried(
        monkeypatch, ("bad_words", "patch_bad_words"), fail, restored, installed
    )


def test_logit_bias_marker_rolls_back_and_retries(monkeypatch, transaction):
    original = _old
    module = _install_fake(
        monkeypatch,
        "vllm.v1.worker.gpu.sample.logit_bias",
        apply_logit_bias=original,
    )
    captured = {}

    def fail():
        replacement = module.apply_logit_bias
        assert replacement is logit_bias.apply_logit_bias
        assert _patch_utils.is_patched(replacement, "_evas_torch")
        captured["replacement"] = replacement
        raise RuntimeError("late failure")

    def restored():
        assert module.apply_logit_bias is original
        assert not hasattr(captured["replacement"], "_evas_torch")

    def installed():
        assert module.apply_logit_bias is logit_bias.apply_logit_bias
        assert _patch_utils.is_patched(logit_bias.apply_logit_bias, "_evas_torch")

    _assert_group_aborted_and_retried(
        monkeypatch,
        ("logit_bias", "patch_logit_bias"),
        fail,
        restored,
        installed,
    )


def test_logprob_markers_roll_back_and_retry(monkeypatch, transaction):
    original_token = _old
    original_topk = lambda *args, **kwargs: "topk"  # noqa: E731
    original_prompt = lambda *args, **kwargs: "prompt"  # noqa: E731
    module = _install_fake(
        monkeypatch,
        "vllm.v1.worker.gpu.sample.logprob",
        compute_token_logprobs=original_token,
        compute_topk_scores=original_topk,
    )
    prompt_module = _install_fake(
        monkeypatch,
        "vllm.v1.worker.gpu.sample.prompt_logprob",
        get_prompt_logprobs_token_ids=original_prompt,
    )
    replacements = (
        logprob.compute_token_logprobs,
        logprob.compute_topk_scores,
        logprob.get_prompt_logprobs_token_ids,
    )
    captured = {}

    def fail():
        assert module.compute_token_logprobs is replacements[0]
        assert module.compute_topk_scores is replacements[1]
        assert prompt_module.get_prompt_logprobs_token_ids is replacements[2]
        assert all(_patch_utils.is_patched(fn, "_evas_torch") for fn in replacements)
        captured["replacements"] = replacements
        raise RuntimeError("late failure")

    def restored():
        assert module.compute_token_logprobs is original_token
        assert module.compute_topk_scores is original_topk
        assert prompt_module.get_prompt_logprobs_token_ids is original_prompt
        assert all(not hasattr(fn, "_evas_torch") for fn in captured["replacements"])

    def installed():
        assert module.compute_token_logprobs is replacements[0]
        assert module.compute_topk_scores is replacements[1]
        assert prompt_module.get_prompt_logprobs_token_ids is replacements[2]
        assert all(_patch_utils.is_patched(fn, "_evas_torch") for fn in replacements)

    _assert_group_aborted_and_retried(
        monkeypatch, ("logprob", "patch_logprob"), fail, restored, installed
    )


def test_kv_cache_alloc_markers_roll_back_and_retry(monkeypatch, transaction):
    original_alloc = _old
    original_bind = lambda self, kv_cache: "bind"  # noqa: E731

    class MambaBase:
        bind_kv_cache = original_bind

    worker_utils = _install_fake(
        monkeypatch,
        "vllm.v1.worker.utils",
        allocate_kv_cache=original_alloc,
    )
    mamba_abstract = _install_fake(
        monkeypatch,
        "vllm.model_executor.layers.mamba.abstract",
        MambaBase=MambaBase,
    )
    monkeypatch.setattr(kv_cache_alloc, "_ORIGINAL", kv_cache_alloc._ORIGINAL)
    captured = {}

    def fail():
        allocated = worker_utils.allocate_kv_cache
        bound = mamba_abstract.MambaBase.bind_kv_cache
        assert allocated is not original_alloc
        assert bound is not original_bind
        assert _patch_utils.is_patched(allocated, "_evas_per_layer")
        assert _patch_utils.is_patched(bound, "_evas_states_bind")
        captured["allocated"] = allocated
        captured["bound"] = bound
        raise RuntimeError("late failure")

    def restored():
        assert worker_utils.allocate_kv_cache is original_alloc
        assert mamba_abstract.MambaBase.bind_kv_cache is original_bind
        assert not hasattr(captured["allocated"], "_evas_per_layer")
        assert not hasattr(captured["bound"], "_evas_states_bind")

    def installed():
        allocated = worker_utils.allocate_kv_cache
        bound = mamba_abstract.MambaBase.bind_kv_cache
        assert allocated is kv_cache_alloc._allocate_kv_cache_native
        assert bound is not original_bind
        assert _patch_utils.is_patched(allocated, "_evas_per_layer")
        assert _patch_utils.is_patched(bound, "_evas_states_bind")

    _assert_group_aborted_and_retried(
        monkeypatch,
        ("kv_cache_alloc", "patch_kv_cache_alloc"),
        fail,
        restored,
        installed,
    )


def test_gdn_prefill_evas_markers_roll_back_and_retry(monkeypatch, transaction):
    original_fla = _old
    original_prep = lambda *args, **kwargs: "prep"  # noqa: E731
    gdn = _install_fake(
        monkeypatch,
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
        fla_chunk_gated_delta_rule=original_fla,
    )
    _install_fake(
        monkeypatch,
        "vllm.third_party.flash_linear_attention.ops.chunk",
        chunk_gated_delta_rule=original_fla,
    )
    post = _install_fake(
        monkeypatch,
        "vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv",
        fused_post_conv_prep=original_prep,
    )
    monkeypatch.setattr(gdn_prefill_evas, "_PATCHED", False)
    captured = {}

    def fail():
        replacement = post.fused_post_conv_prep
        assert (
            gdn.fla_chunk_gated_delta_rule
            is gdn_prefill_evas._evas_chunk_gated_delta_rule
        )
        assert replacement is not original_prep
        assert _patch_utils.is_patched(replacement, "_evas_dense_guard")
        captured["post"] = replacement
        raise RuntimeError("late failure")

    def restored():
        assert gdn.fla_chunk_gated_delta_rule is original_fla
        assert post.fused_post_conv_prep is original_prep
        assert not hasattr(captured["post"], "_evas_dense_guard")
        assert gdn_prefill_evas._PATCHED is False

    def installed():
        assert (
            gdn.fla_chunk_gated_delta_rule
            is gdn_prefill_evas._evas_chunk_gated_delta_rule
        )
        assert post.fused_post_conv_prep is not original_prep
        assert _patch_utils.is_patched(post.fused_post_conv_prep, "_evas_dense_guard")
        assert gdn_prefill_evas._PATCHED is True

    _assert_group_aborted_and_retried(
        monkeypatch,
        ("gdn_prefill_evas", "patch_gdn_prefill_evas"),
        fail,
        restored,
        installed,
    )


def test_mamba_postprocess_align_marker_rolls_back_and_retries(
    monkeypatch, transaction
):
    original = _old

    class MambaSpecDecodeGPUContext:
        run_fused_postprocess_align = original

    _install_fake(
        monkeypatch,
        "vllm.v1.worker.mamba_utils",
        MambaSpecDecodeGPUContext=MambaSpecDecodeGPUContext,
    )
    monkeypatch.setattr(mamba_postprocess_align, "_PATCHED", False)
    captured = {}

    def fail():
        current = MambaSpecDecodeGPUContext.run_fused_postprocess_align
        assert current is mamba_postprocess_align._postprocess_align
        assert _patch_utils.is_patched(current, "_evas_plan_aligned")
        captured["replacement"] = current
        raise RuntimeError("late failure")

    def restored():
        assert MambaSpecDecodeGPUContext.run_fused_postprocess_align is original
        assert not hasattr(captured["replacement"], "_evas_plan_aligned")
        assert mamba_postprocess_align._PATCHED is False

    def installed():
        assert (
            MambaSpecDecodeGPUContext.run_fused_postprocess_align
            is mamba_postprocess_align._postprocess_align
        )
        assert _patch_utils.is_patched(
            mamba_postprocess_align._postprocess_align, "_evas_plan_aligned"
        )
        assert mamba_postprocess_align._PATCHED is True

    _assert_group_aborted_and_retried(
        monkeypatch,
        ("mamba_postprocess_align", "patch_mamba_postprocess_align"),
        fail,
        restored,
        installed,
    )


def test_gdn_prefill_state_marker_rolls_back_and_retries(monkeypatch, transaction):
    class QwenGatedDeltaNetAttention:
        def _forward_core(
            self,
            ssm_state,
            prefill_state_indices,
            prefill_has_initial_state,
            last_recurrent_state,
        ):
            initial_state = ssm_state[prefill_state_indices]
            initial_state[~prefill_has_initial_state, ...] = 0
            ssm_state[prefill_state_indices] = last_recurrent_state.to(ssm_state.dtype)

    original = QwenGatedDeltaNetAttention._forward_core
    gdn = _install_fake(
        monkeypatch,
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
        QwenGatedDeltaNetAttention=QwenGatedDeltaNetAttention,
    )
    monkeypatch.setattr(gdn_prefill_state, "_PATCHED", False)
    captured = {}

    def fail():
        replacement = gdn.QwenGatedDeltaNetAttention._forward_core
        assert replacement is not original
        assert _patch_utils.is_patched(replacement, "_evas_zero_rows")
        captured["replacement"] = replacement
        raise RuntimeError("late failure")

    def restored():
        assert gdn.QwenGatedDeltaNetAttention._forward_core is original
        assert not hasattr(captured["replacement"], "_evas_zero_rows")
        assert not hasattr(gdn, "_evas_zero_initial_state_rows")
        assert not hasattr(gdn, "_evas_gather_ssm_rows")
        assert not hasattr(gdn, "_evas_scatter_ssm_rows")
        assert gdn_prefill_state._PATCHED is False

    def installed():
        replacement = gdn.QwenGatedDeltaNetAttention._forward_core
        assert replacement is not original
        assert _patch_utils.is_patched(replacement, "_evas_zero_rows")
        assert hasattr(gdn, "_evas_zero_initial_state_rows")
        assert hasattr(gdn, "_evas_gather_ssm_rows")
        assert hasattr(gdn, "_evas_scatter_ssm_rows")
        assert gdn_prefill_state._PATCHED is True

    _assert_group_aborted_and_retried(
        monkeypatch,
        ("gdn_prefill_state", "patch_gdn_prefill_state"),
        fail,
        restored,
        installed,
    )


def test_mamba_num_accepted_marker_rolls_back_and_retries(monkeypatch, transaction):
    original = _old
    mamba_hybrid = _install_fake(
        monkeypatch,
        "vllm.v1.worker.gpu.model_states.mamba_hybrid",
        _scatter_num_accepted_kernel=original,
    )
    monkeypatch.setattr(mamba_num_accepted, "_PATCHED", False)
    captured = {}

    def fail():
        current = mamba_hybrid._scatter_num_accepted_kernel
        assert isinstance(current, mamba_num_accepted._ScatterShim)
        assert _patch_utils.is_patched(current, "_evas_shim")
        assert not hasattr(mamba_num_accepted._ScatterShim, "_evas_shim")
        captured["replacement"] = current
        raise RuntimeError("late failure")

    def restored():
        assert mamba_hybrid._scatter_num_accepted_kernel is original
        assert not hasattr(captured["replacement"], "_evas_shim")
        assert mamba_num_accepted._PATCHED is False

    def installed():
        current = mamba_hybrid._scatter_num_accepted_kernel
        assert isinstance(current, mamba_num_accepted._ScatterShim)
        assert _patch_utils.is_patched(current, "_evas_shim")
        assert mamba_num_accepted._PATCHED is True

    _assert_group_aborted_and_retried(
        monkeypatch,
        ("mamba_num_accepted", "patch_mamba_num_accepted"),
        fail,
        restored,
        installed,
    )


def test_platform_jit_monitor_marker_rolls_back_and_retries(monkeypatch):
    original = _old
    jit_monitor = _install_fake(
        monkeypatch, "vllm.utils.jit_monitor", activate=original
    )
    monkeypatch.setattr(platform_compat, "_define_evas_options_fields", lambda: None)
    monkeypatch.setattr(platform_compat, "_STEP_DONE", set())
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])
    mark = _patch_utils.undo_mark()

    platform_compat.patch_platform_compat(steps=("jit_monitor",))
    installed = jit_monitor.activate
    assert installed is not original
    assert _patch_utils.is_patched(installed, "_evas_noop")
    assert "jit_monitor" in platform_compat._STEP_DONE

    _patch_utils.undo_to(mark)
    assert jit_monitor.activate is original
    assert not hasattr(installed, "_evas_noop")
    assert "jit_monitor" not in platform_compat._STEP_DONE

    platform_compat.patch_platform_compat(steps=("jit_monitor",))
    assert jit_monitor.activate is not original
    assert _patch_utils.is_patched(jit_monitor.activate, "_evas_noop")
    assert "jit_monitor" in platform_compat._STEP_DONE

    _patch_utils.undo_to(mark)
    assert jit_monitor.activate is original


def test_platform_torch_compile_marker_rolls_back_and_retries(monkeypatch):
    original = _old
    fake_torch = types.SimpleNamespace(compile=original)
    monkeypatch.setattr(platform_compat, "torch", fake_torch)
    monkeypatch.delattr(
        platform_compat._lpu_torch_compile, "_lpu_compile_patch", raising=False
    )
    monkeypatch.setattr(platform_compat, "_STEP_DONE", set())
    monkeypatch.setattr(_patch_utils, "_UNDO_LOG", [])
    mark = _patch_utils.undo_mark()

    platform_compat.patch_platform_compat(steps=("torch_compile",))
    assert fake_torch.compile is platform_compat._lpu_torch_compile
    assert _patch_utils.is_patched(
        platform_compat._lpu_torch_compile, "_lpu_compile_patch"
    )
    assert "torch_compile" in platform_compat._STEP_DONE

    _patch_utils.undo_to(mark)
    assert fake_torch.compile is original
    assert not hasattr(platform_compat._lpu_torch_compile, "_lpu_compile_patch")
    assert "torch_compile" not in platform_compat._STEP_DONE

    platform_compat.patch_platform_compat(steps=("torch_compile",))
    assert fake_torch.compile is platform_compat._lpu_torch_compile
    assert _patch_utils.is_patched(
        platform_compat._lpu_torch_compile, "_lpu_compile_patch"
    )

    _patch_utils.undo_to(mark)
    assert fake_torch.compile is original


def test_mm_attn_marker_rolls_back_and_retries(monkeypatch, fresh_undo):
    original = _old
    module = types.SimpleNamespace(apply_sdpa=original)

    assert mm_attn._install_vit_attn(module) is True
    installed = module.apply_sdpa
    assert installed is not original
    assert _patch_utils.is_patched(installed, "_lpu_attn_patch")
    assert mm_attn._install_vit_attn(module) is True
    assert module.apply_sdpa is installed

    _patch_utils.undo_to(fresh_undo)
    assert module.apply_sdpa is original
    assert not hasattr(installed, "_lpu_attn_patch")

    assert mm_attn._install_vit_attn(module) is True
    assert module.apply_sdpa is not original
    assert _patch_utils.is_patched(module.apply_sdpa, "_lpu_attn_patch")

    _patch_utils.undo_to(fresh_undo)
    assert module.apply_sdpa is original


def test_mm_pos_embed_marker_rolls_back_and_retries(monkeypatch, fresh_undo):
    original = _old

    class Qwen3_VisionTransformer:
        fast_pos_embed_interpolate = original

    module = types.SimpleNamespace(
        pos_embed_interpolate_native=object(),
        Qwen3_VisionTransformer=Qwen3_VisionTransformer,
    )

    assert mm_pos_embed._install_qwen3_vl(module) is True
    installed = Qwen3_VisionTransformer.fast_pos_embed_interpolate
    assert installed is not original
    assert _patch_utils.is_patched(installed, "_lpu_device_pos_embed")
    assert mm_pos_embed._install_qwen3_vl(module) is True
    assert Qwen3_VisionTransformer.fast_pos_embed_interpolate is installed

    _patch_utils.undo_to(fresh_undo)
    assert Qwen3_VisionTransformer.fast_pos_embed_interpolate is original
    assert not hasattr(installed, "_lpu_device_pos_embed")

    assert mm_pos_embed._install_qwen3_vl(module) is True
    assert _patch_utils.is_patched(
        Qwen3_VisionTransformer.fast_pos_embed_interpolate,
        "_lpu_device_pos_embed",
    )

    _patch_utils.undo_to(fresh_undo)
    assert Qwen3_VisionTransformer.fast_pos_embed_interpolate is original


def test_qwen2_moe_gate_marker_rolls_back_and_retries(monkeypatch, transaction):
    original = _old

    class Qwen2MoeMLP:
        forward = original

    _install_fake(
        monkeypatch,
        "vllm.model_executor.models.qwen2_moe",
        Qwen2MoeMLP=Qwen2MoeMLP,
    )
    monkeypatch.setattr(qwen2_moe_gate, "_PATCHED", False)
    captured = {}

    def fail():
        current = Qwen2MoeMLP.forward
        assert current is not original
        assert _patch_utils.is_patched(current, "_lpu_moe_gate_patched")
        captured["replacement"] = current
        raise RuntimeError("late failure")

    def restored():
        assert Qwen2MoeMLP.forward is original
        assert not hasattr(captured["replacement"], "_lpu_moe_gate_patched")
        assert qwen2_moe_gate._PATCHED is False

    def installed():
        assert Qwen2MoeMLP.forward is not original
        assert _patch_utils.is_patched(Qwen2MoeMLP.forward, "_lpu_moe_gate_patched")
        assert qwen2_moe_gate._PATCHED is True

    _assert_group_aborted_and_retried(
        monkeypatch,
        ("qwen2_moe_gate", "patch_qwen2_moe_gate"),
        fail,
        restored,
        installed,
    )


def test_qwen3_next_qkv_gate_marker_rolls_back_and_retries(monkeypatch, transaction):
    original = _old

    class Qwen3NextAttention:
        _project_qkv_gate = original

    _install_fake(
        monkeypatch,
        "vllm.model_executor.models.qwen3_next",
        Qwen3NextAttention=Qwen3NextAttention,
    )
    monkeypatch.setattr(qwen3_next_qkv_gate, "_PATCHED", False)
    captured = {}

    def fail():
        current = Qwen3NextAttention._project_qkv_gate
        assert current is not original
        assert _patch_utils.is_patched(current, "_lpu_qkv_gate_patched")
        captured["replacement"] = current
        raise RuntimeError("late failure")

    def restored():
        assert Qwen3NextAttention._project_qkv_gate is original
        assert not hasattr(captured["replacement"], "_lpu_qkv_gate_patched")
        assert qwen3_next_qkv_gate._PATCHED is False

    def installed():
        assert Qwen3NextAttention._project_qkv_gate is not original
        assert _patch_utils.is_patched(
            Qwen3NextAttention._project_qkv_gate, "_lpu_qkv_gate_patched"
        )
        assert qwen3_next_qkv_gate._PATCHED is True

    _assert_group_aborted_and_retried(
        monkeypatch,
        ("qwen3_next_qkv_gate", "patch_qwen3_next_qkv_gate"),
        fail,
        restored,
        installed,
    )


def test_rotary_markers_roll_back_and_retry(monkeypatch, fresh_undo):
    original_interleaved = lambda *args, **kwargs: "interleaved"  # noqa: E731
    original_mrope = _old
    original_apply = lambda *args, **kwargs: "apply"  # noqa: E731

    class MRotaryEmbedding:
        forward_native = original_mrope

    mrope = _install_fake(
        monkeypatch,
        "vllm.model_executor.layers.rotary_embedding.mrope",
        apply_interleaved_rope=original_interleaved,
        MRotaryEmbedding=MRotaryEmbedding,
    )

    class ApplyRotaryEmb:
        forward_native = original_apply

    _install_fake(
        monkeypatch,
        "vllm.model_executor.layers.rotary_embedding.common",
        ApplyRotaryEmb=ApplyRotaryEmb,
    )
    captured = {}

    rotary._patch_interleaved_rope()
    rotary._patch_mrope_forward()
    rotary._patch_apply_rotary_emb_forward()
    captured["interleaved"] = mrope.apply_interleaved_rope
    captured["mrope"] = MRotaryEmbedding.forward_native
    captured["apply"] = ApplyRotaryEmb.forward_native
    assert _patch_utils.is_patched(mrope, rotary._INTERLEAVED_ATTR)
    assert _patch_utils.is_patched(captured["mrope"], "_lpu_mrope_patched")
    assert _patch_utils.is_patched(captured["apply"], "_lpu_apply_rotary_patched")

    _patch_utils.undo_to(fresh_undo)
    assert mrope.apply_interleaved_rope is original_interleaved
    assert MRotaryEmbedding.forward_native is original_mrope
    assert ApplyRotaryEmb.forward_native is original_apply
    assert not hasattr(mrope, rotary._INTERLEAVED_ATTR)
    assert not hasattr(captured["mrope"], "_lpu_mrope_patched")
    assert not hasattr(captured["apply"], "_lpu_apply_rotary_patched")

    rotary._patch_interleaved_rope()
    rotary._patch_mrope_forward()
    rotary._patch_apply_rotary_emb_forward()
    assert _patch_utils.is_patched(mrope, rotary._INTERLEAVED_ATTR)
    assert _patch_utils.is_patched(
        MRotaryEmbedding.forward_native, "_lpu_mrope_patched"
    )
    assert _patch_utils.is_patched(
        ApplyRotaryEmb.forward_native, "_lpu_apply_rotary_patched"
    )
    _patch_utils.undo_to(fresh_undo)


def test_rotary_module_marker_rolls_back_and_retries(monkeypatch, fresh_undo):
    original = _old
    rope = _install_fake(
        monkeypatch,
        "vllm_fl.ops.rotary_embedding",
        _rotary_embedding=original,
    )
    monkeypatch.setattr(rotary, "_patch_interleaved_rope", lambda: None)
    monkeypatch.setattr(rotary, "_patch_mrope_forward", lambda: None)
    monkeypatch.setattr(rotary, "_patch_apply_rotary_emb_forward", lambda: None)

    rotary.patch_rotary()
    assert rope._rotary_embedding is not original
    assert _patch_utils.is_patched(rope, rotary._PATCHED_ATTR)
    rotary.patch_rotary()
    assert _patch_utils.is_patched(rope, rotary._PATCHED_ATTR)

    _patch_utils.undo_to(fresh_undo)
    assert rope._rotary_embedding is original
    assert not hasattr(rope, rotary._PATCHED_ATTR)

    rotary.patch_rotary()
    assert rope._rotary_embedding is not original
    assert _patch_utils.is_patched(rope, rotary._PATCHED_ATTR)
    _patch_utils.undo_to(fresh_undo)
    assert rope._rotary_embedding is original


def test_rms_norm_markers_roll_back_and_retry(monkeypatch, fresh_undo):
    original = _old

    class GemmaRMSNorm:
        forward_native = original

    class RMSNormGated:
        forward_native = original

    _install_fake(
        monkeypatch,
        "vllm.model_executor.layers.layernorm",
        GemmaRMSNorm=GemmaRMSNorm,
        RMSNormGated=RMSNormGated,
    )
    layernorm = _install_fake(
        monkeypatch,
        "vllm_fl.ops.layernorm",
        _rms_norm=original,
    )
    captured = {}

    rms_norm_operands.patch_rms_norm_operands()
    captured["gemma"] = GemmaRMSNorm.forward_native
    captured["gated"] = RMSNormGated.forward_native
    assert layernorm._rms_norm is not original
    assert _patch_utils.is_patched(layernorm, rms_norm_operands._PATCHED_ATTR)
    assert _patch_utils.is_patched(captured["gemma"], "_lpu_triton_patched")
    assert _patch_utils.is_patched(captured["gated"], "_lpu_triton_patched")

    _patch_utils.undo_to(fresh_undo)
    assert layernorm._rms_norm is original
    assert GemmaRMSNorm.forward_native is original
    assert RMSNormGated.forward_native is original
    assert not hasattr(layernorm, rms_norm_operands._PATCHED_ATTR)
    assert not hasattr(captured["gemma"], "_lpu_triton_patched")
    assert not hasattr(captured["gated"], "_lpu_triton_patched")

    rms_norm_operands.patch_rms_norm_operands()
    assert _patch_utils.is_patched(layernorm, rms_norm_operands._PATCHED_ATTR)
    assert _patch_utils.is_patched(GemmaRMSNorm.forward_native, "_lpu_triton_patched")
    assert _patch_utils.is_patched(RMSNormGated.forward_native, "_lpu_triton_patched")
    _patch_utils.undo_to(fresh_undo)


def test_fp8_quant_markers_roll_back_and_retry(monkeypatch, fresh_undo):
    original_quant = _old
    original_group = lambda *args, **kwargs: "group"  # noqa: E731
    original_fp8 = lambda *args, **kwargs: "fp8"  # noqa: E731
    ops = _install_fake(
        monkeypatch,
        "vllm._custom_ops",
        scaled_fp8_quant=original_quant,
    )
    fused = _install_fake(
        monkeypatch,
        "vllm.model_executor.layers.fused_moe.utils",
        per_token_group_quant_fp8=original_group,
        _fp8_quantize=original_fp8,
    )
    from vllm_fl.dispatch.backends.vendor.evas.local import gems_ops

    monkeypatch.setattr(gems_ops, "get_gems_op", lambda name: _old)

    fp8_quant.patch_fp8_quant()
    assert ops.scaled_fp8_quant is fp8_quant._scaled_fp8_quant_lpu
    assert _patch_utils.is_patched(ops, "_lpu_scaled_fp8_quant_patched")
    assert fused.per_token_group_quant_fp8 is not original_group
    assert fused._fp8_quantize is not original_fp8
    assert _patch_utils.is_patched(fused, "_lpu_group_quant_patched")
    assert ops.scaled_fp8_quant is not original_quant
    # Idempotent: markers suppress a second wrapper install.
    first_group = fused.per_token_group_quant_fp8
    fp8_quant.patch_fp8_quant()
    assert fused.per_token_group_quant_fp8 is first_group

    _patch_utils.undo_to(fresh_undo)
    assert ops.scaled_fp8_quant is original_quant
    assert fused.per_token_group_quant_fp8 is original_group
    assert fused._fp8_quantize is original_fp8
    assert not hasattr(ops, "_lpu_scaled_fp8_quant_patched")
    assert not hasattr(fused, "_lpu_group_quant_patched")

    fp8_quant.patch_fp8_quant()
    assert _patch_utils.is_patched(ops, "_lpu_scaled_fp8_quant_patched")
    assert _patch_utils.is_patched(fused, "_lpu_group_quant_patched")
    _patch_utils.undo_to(fresh_undo)


def test_nonblocking_copy_markers_roll_back_and_retry(monkeypatch, fresh_undo):
    original_copy = lambda self, *args, **kwargs: "copy"  # noqa: E731
    original_to = lambda self, *args, **kwargs: "to"  # noqa: E731
    original_copy_to_gpu = lambda self, n=None: "gpu"  # noqa: E731

    class FakeTensor:
        copy_ = original_copy
        to = original_to

    class FakeDevice:
        pass

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = FakeTensor
    fake_torch.device = FakeDevice
    fake_torch.int32 = object()
    fake_torch.int64 = object()
    fake_torch.bool = object()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    _install_fake(monkeypatch, "vllm.logger", init_logger=lambda name: None)

    class CpuGpuBuffer:
        copy_to_gpu = original_copy_to_gpu

    _install_fake(monkeypatch, "vllm.v1.utils", CpuGpuBuffer=CpuGpuBuffer)

    nonblocking_copy.patch_nonblocking_copy()
    assert FakeTensor.copy_ is not original_copy
    assert FakeTensor.to is not original_to
    assert CpuGpuBuffer.copy_to_gpu is not original_copy_to_gpu
    assert _patch_utils.is_patched(fake_torch, "_lpu_nonblocking_copy_patched")
    assert _patch_utils.is_patched(fake_torch, "_lpu_verified_copy_to_gpu_patched")

    _patch_utils.undo_to(fresh_undo)
    assert FakeTensor.copy_ is original_copy
    assert FakeTensor.to is original_to
    assert CpuGpuBuffer.copy_to_gpu is original_copy_to_gpu
    assert not hasattr(fake_torch, "_lpu_nonblocking_copy_patched")
    assert not hasattr(fake_torch, "_lpu_verified_copy_to_gpu_patched")

    nonblocking_copy.patch_nonblocking_copy()
    assert FakeTensor.copy_ is not original_copy
    assert CpuGpuBuffer.copy_to_gpu is not original_copy_to_gpu
    assert _patch_utils.is_patched(fake_torch, "_lpu_nonblocking_copy_patched")
    assert _patch_utils.is_patched(fake_torch, "_lpu_verified_copy_to_gpu_patched")
    _patch_utils.undo_to(fresh_undo)


def test_runtime_guard_markers_roll_back_and_retry(fresh_undo):
    original = _old
    for guard, name, marker in (
        (evas_triton_guard, "cat", "_lpu_dense_guard"),
        (sum_dtype_guard, "sum", "_lpu_bool_sum_guard"),
    ):
        wrapped = guard._wrap(name, original)
        assert wrapped is not original
        assert _patch_utils.is_patched(wrapped, marker)

        _patch_utils.undo_to(fresh_undo)
        assert not hasattr(wrapped, marker)

        retried = guard._wrap(name, original)
        assert _patch_utils.is_patched(retried, marker)
        _patch_utils.undo_to(fresh_undo)
        assert not hasattr(retried, marker)


def test_kernel_warmup_guard_marker_rolls_back_and_retries(monkeypatch, fresh_undo):
    original = _old
    kernel_warmup = _install_fake(
        monkeypatch,
        "vllm.model_executor.warmup.kernel_warmup",
        _warmup_ll_bf16_router_gemm=original,
        flashinfer_autotune=original,
        qwen_triton_warmup=original,
        qwen_vl_triton_warmup=original,
    )
    monkeypatch.setattr(kernel_warmup_guard, "_is_cuda_alike", lambda: False)

    assert kernel_warmup_guard.patch_kernel_warmup_guard() is True
    assert _patch_utils.is_patched(kernel_warmup, kernel_warmup_guard._PATCH_FLAG)
    assert kernel_warmup._warmup_ll_bf16_router_gemm is kernel_warmup_guard._noop
    assert kernel_warmup_guard.patch_kernel_warmup_guard() is False

    _patch_utils.undo_to(fresh_undo)
    assert kernel_warmup._warmup_ll_bf16_router_gemm is original
    assert not hasattr(kernel_warmup, kernel_warmup_guard._PATCH_FLAG)

    assert kernel_warmup_guard.patch_kernel_warmup_guard() is True
    assert _patch_utils.is_patched(kernel_warmup, kernel_warmup_guard._PATCH_FLAG)
    _patch_utils.undo_to(fresh_undo)
    assert kernel_warmup._warmup_ll_bf16_router_gemm is original
