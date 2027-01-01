# SPDX-License-Identifier: Apache-2.0
"""The fused Qwen wrapper follows the tensor-returning vLLM 0.32 API."""

import ast
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "mode", ["no_context", "bad_metadata", "float_qkv", "strided_qkv", "fused"]
)
def test_forward_returns_projection_with_two_argument_api(mode):
    source = (
        Path(__file__).resolve().parents[3]
        / "vllm_fl/dispatch/backends/vendor/iluvatar/patches/rope_cache.py"
    )
    function = next(
        n
        for n in ast.parse(source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_install_on_layer"
    )
    metadata_class = type("Metadata", (), {})
    metadata = metadata_class() if mode != "bad_metadata" else None
    if metadata is not None:
        metadata.causal = True
    calls = []
    hidden = torch.ones(2, 2, dtype=torch.bfloat16)
    positions = torch.arange(2)
    projected = torch.full((2, 2), 7, dtype=torch.bfloat16)
    fallback = torch.full((2, 2), 11, dtype=torch.bfloat16)
    cache = torch.zeros(1, 1, 16, 4, dtype=torch.bfloat16)
    slots = torch.arange(2)

    class Attention:
        layer_name = "layer"

        def __call__(self, query, key, value):
            calls.append(("attention", key, value))
            return hidden

    def original(actual_positions, actual_hidden):
        assert actual_positions is positions and actual_hidden is hidden
        calls.append(("original",))
        return fallback

    def fused(*args):
        calls.append(("fused",))
        return hidden, torch.zeros_like(hidden)

    qkv = torch.zeros(2, 8, dtype=torch.bfloat16)
    if mode == "float_qkv":
        qkv = qkv.float()
    if mode == "strided_qkv":
        qkv = torch.zeros(2, 16, dtype=torch.bfloat16)[:, ::2]
    layer = SimpleNamespace(
        forward=original,
        q_norm=SimpleNamespace(weight=torch.zeros(2), variance_epsilon=1e-6),
        k_norm=SimpleNamespace(weight=torch.zeros(2)),
        attn=Attention(),
        num_heads=1,
        num_kv_heads=1,
        head_dim=2,
        q_size=2,
        kv_size=2,
        qkv_proj=lambda x: (qkv, None),
        _project_qkv_gate=lambda q, p: (hidden, hidden, hidden, None),
        o_proj=lambda x: (projected, None),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.zeros(2, 2), rotary_dim=2),
    )
    namespace = {
        "torch": torch,
        "MethodType": MethodType,
        "Qwen3NextAttention": object,
        "TritonAttentionMetadata": metadata_class,
        "is_forward_context_available": lambda: mode != "no_context",
        "get_attention_context": lambda name: (metadata, None, cache, slots),
        "fused_qk_rmsnorm_rope_cache": fused,
        "logger": SimpleNamespace(info_once=lambda *args: None),
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    namespace["_install_on_layer"](layer)
    result = layer.forward(positions, hidden)
    assert result is (fallback if mode in ("no_context", "bad_metadata") else projected)
    assert any(call[0] == "original" for call in calls) == (
        mode in ("no_context", "bad_metadata")
    )
    assert any(call[0] == "fused" for call in calls) == (mode == "fused")
    if mode == "fused":
        assert calls[-1] == ("attention", None, None)
