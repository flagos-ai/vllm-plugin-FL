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
    gdn_prefill_evas,
    kv_cache_alloc,
    logit_bias,
    logprob,
    platform_compat,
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
