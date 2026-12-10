# SPDX-License-Identifier: Apache-2.0
"""Check V1 KV cache binding without importing accelerator dependencies."""

from __future__ import annotations

import ast
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def _load_initializer(**namespace):
    # Load the method without importing accelerator-specific runner dependencies.
    source = Path(__file__).resolve().parents[3] / "vllm_fl/worker/model_runner.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    runner_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ModelRunnerFL"
    )
    method = next(
        node
        for node in runner_class.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "initialize_kv_cache_tensors"
    )

    namespace_scope = {"nullcontext": nullcontext, **namespace}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"),
        namespace_scope,
    )
    return namespace_scope["initialize_kv_cache_tensors"]


@pytest.mark.parametrize("is_last_rank", [False, True], ids=["non-last", "last"])
def test_draft_attention_groups_are_only_added_on_last_pp_rank(is_last_rank):
    caches = {}
    bind_kv = Mock()
    map_cache = Mock(return_value={})
    initialize = _load_initializer(
        allocate_kv_cache=Mock(return_value=caches),
        bind_kv_cache=bind_kv,
        get_pp_group=lambda: SimpleNamespace(is_last_rank=is_last_rank),
        map_kv_caches_to_kernel_blocks=map_cache,
    )

    model_group, draft_group = object(), object()
    runner = SimpleNamespace(
        attn_groups=[[model_group]],
        speculative_config=object(),
        device="cpu",
        use_ascend_attention=False,
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: "LBNHC",
            cache_dtype="auto",
        ),
        shared_kv_cache_layers={},
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="test")),
        compilation_config=SimpleNamespace(static_forward_context={}),
        kv_caches=[],
    )
    if is_last_rank:
        runner.drafter = SimpleNamespace(draft_attn_groups=[draft_group])

    result = initialize(runner, SimpleNamespace(kv_cache_groups=[]), [128])
    assert result is caches
    expected_groups = [model_group, draft_group] if is_last_rank else [model_group]
    map_cache.assert_called_once_with(caches, expected_groups)
    bind_kv.assert_called_once()


def test_ascend_planar_binding_keeps_manager_and_kernel_aliases(monkeypatch):
    class AscendAttentionBackend:
        pass

    class CrossAttentionBackend(AscendAttentionBackend):
        pass

    class EncoderOnlyAttentionSpec:
        pass

    manager, kernel = object(), object()
    allocate_ascend = Mock(return_value=({"main": kernel}, {"main": manager}, []))
    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.dispatch.backends.vendor.ascend.impl.attention",
        SimpleNamespace(AscendAttentionBackend=AscendAttentionBackend),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_fl.kv_cache.ascend.hybrid",
        SimpleNamespace(allocate_ascend_kv_cache=allocate_ascend),
    )
    bind_cache = Mock()
    generic_allocate = Mock()
    generic_map = Mock()
    initialize = _load_initializer(
        allocate_kv_cache=generic_allocate,
        map_kv_caches_to_kernel_blocks=generic_map,
        bind_kv_cache=bind_cache,
        EncoderOnlyAttentionSpec=EncoderOnlyAttentionSpec,
        logger=Mock(),
    )
    layout = SimpleNamespace(name="LHBNC")
    cross = SimpleNamespace(backend=CrossAttentionBackend, kv_cache_spec=object())
    encoder = SimpleNamespace(backend=object, kv_cache_spec=EncoderOnlyAttentionSpec())
    runner = SimpleNamespace(
        attn_groups=[[cross], [encoder]],
        speculative_config=None,
        device="npu",
        use_ascend_attention=True,
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout),
        shared_kv_cache_layers={"shared": "main"},
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="whisper")),
        compilation_config=SimpleNamespace(static_forward_context={}),
        kv_caches=[],
    )
    config = SimpleNamespace(kv_cache_groups=[object(), object()])
    caches = initialize(runner, config, [128])
    allocate_ascend.assert_called_once_with(
        config, "npu", layout, [128], [cross], use_dense=False
    )
    assert caches == {"main": manager, "shared": manager}
    assert bind_cache.call_args.kwargs["layer_kv_caches"] == {
        "main": kernel,
        "shared": kernel,
    }
    generic_allocate.assert_not_called()
    generic_map.assert_not_called()
