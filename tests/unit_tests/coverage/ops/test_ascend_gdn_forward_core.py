# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the Ascend GDN reference forward core.

``impl/gdn.py`` imports vLLM's Qwen GDN layer and the dispatch ``CachedOp``.
The numerical operators are replaced with recorders and the upstream imports
with in-memory stand-ins so the decode/prefill slicing, the state layout
transpose and the cache binding branch can run without an NPU.
"""

import builtins
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _REPO_ROOT / "vllm_fl/dispatch/backends/vendor/ascend/impl/gdn.py"
_INJECTED = set()


class _BaseGdn:
    """Stand-in for ``QwenGatedDeltaNetAttention``."""

    def bind_kv_cache(self, kv_cache):
        self.super_bound.append(kv_cache)


def _fake_vllm_modules():
    forward_context = ModuleType("vllm.forward_context")
    forward_context.get_forward_context = lambda: None
    gdn_module = ModuleType("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")
    gdn_module.QwenGatedDeltaNetAttention = _BaseGdn
    mamba_utils = ModuleType("vllm.model_executor.layers.mamba.mamba_utils")
    mamba_utils.is_conv_state_dim_first = lambda: True
    return {
        "vllm.forward_context": forward_context,
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn": gdn_module,
        "vllm.model_executor.layers.mamba.mamba_utils": mamba_utils,
    }


_FAKE_MODULES = _fake_vllm_modules()
_REAL_IMPORT = builtins.__import__


def _source_import(name, globals=None, locals=None, fromlist=(), level=0):
    fake = _FAKE_MODULES.get(name)
    if fake is not None:
        return fake
    return _REAL_IMPORT(name, globals, locals, fromlist, level)


def _load():
    spec = importlib.util.spec_from_file_location("_ascend_gdn_under_test", _SOURCE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {
        **vars(builtins),
        "__import__": _source_import,
    }
    spec.loader.exec_module(module)
    return module


_LOADED = False


def _load_under_test():
    """Load the GDN source once, at test time (never at collection)."""
    global _LOADED, gdn, AscendQwenGatedDeltaNetAttention
    if _LOADED:
        return
    gdn = _load()
    AscendQwenGatedDeltaNetAttention = gdn.AscendQwenGatedDeltaNetAttention
    _LOADED = True


@pytest.fixture(autouse=True)
def _module_isolation(monkeypatch):
    """Restore injected modules and the module-scoped operator seams."""
    _load_under_test()
    gdn.get_forward_context = _FAKE_MODULES["vllm.forward_context"].get_forward_context
    yield
    for name in _INJECTED:
        sys.modules.pop(name, None)
    _INJECTED.clear()


def _install_module(monkeypatch, name, **attributes):
    module = ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    _INJECTED.add(name)
    monkeypatch.setitem(sys.modules, name, module)
    parent_name, _, child = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None:
        monkeypatch.setattr(parent, child, module, raising=False)
    return module


class _Recorder:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return f"{self.name}-result"


def _layer():
    layer = object.__new__(AscendQwenGatedDeltaNetAttention)
    layer.prefix = "gdn"
    layer.enable_packed_recurrent_decode = True
    layer.super_bound = []
    layer.conv1d = SimpleNamespace(
        weight=torch.arange(12, dtype=torch.float32).view(3, 2, 2),
        bias=torch.tensor([0.1, 0.2, 0.3]),
    )
    layer.activation = "silu"
    layer.A_log = torch.tensor([0.5, 0.6, 0.7])
    layer.dt_bias = torch.tensor([0.0, 0.1, 0.2])
    layer.tp_size = 2
    layer.num_k_heads = 8
    layer.num_v_heads = 12
    layer.head_k_dim = 64
    layer.head_v_dim = 128
    layer.kv_cache = (
        torch.arange(8, dtype=torch.float32).view(2, 4),
        torch.arange(32, dtype=torch.float32).view(8, 4),
    )
    return layer


def _metadata(**overrides):
    values = {
        "spec_sequence_masks": None,
        "non_spec_state_indices_tensor": torch.tensor([1, 2, 3, 4]),
        "num_decode_tokens": 0,
        "num_prefills": 1,
        "num_actual_tokens": 3,
        "non_spec_query_start_loc": torch.tensor([0, 1, 3]),
        "num_decodes": 0,
        "has_initial_state": torch.tensor([True, False]),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _install_forward_context(monkeypatch, metadata):
    monkeypatch.setattr(
        gdn,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"gdn": metadata}),
    )


def test_operator_kwargs_scales_heads_by_tp_and_flattens_conv_weight():
    layer = _layer()

    kwargs = layer._operator_kwargs()

    assert kwargs["conv_weights"].shape == (3, 4)
    assert kwargs["conv_weights"].data_ptr() == layer.conv1d.weight.data_ptr()
    assert kwargs["conv_bias"] is layer.conv1d.bias
    assert kwargs["activation"] == "silu"
    assert kwargs["A_log"] is layer.A_log
    assert kwargs["dt_bias"] is layer.dt_bias
    assert kwargs["num_key_heads"] == 4
    assert kwargs["num_value_heads"] == 6
    assert kwargs["head_k_dim"] == 64
    assert kwargs["head_v_dim"] == 128


def test_warmup_prefill_kernels_is_a_noop():
    assert _layer()._warmup_prefill_kernels(None, flag=True) is None


def test_forward_core_returns_early_without_metadata(monkeypatch):
    decode = _Recorder("decode")
    prefill = _Recorder("prefill")
    monkeypatch.setattr(gdn, "_gdn_decode", decode)
    monkeypatch.setattr(gdn, "_gdn_prefill", prefill)
    monkeypatch.setattr(
        gdn, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None)
    )

    assert _layer()._forward_core(None, None, None, None) is None
    assert decode.calls == []
    assert prefill.calls == []


def test_forward_core_rejects_speculative_masks(monkeypatch):
    _install_forward_context(monkeypatch, _metadata(spec_sequence_masks=torch.zeros(1)))
    monkeypatch.setattr(gdn, "_gdn_decode", _Recorder("decode"))
    monkeypatch.setattr(gdn, "_gdn_prefill", _Recorder("prefill"))

    with pytest.raises(NotImplementedError, match="speculative"):
        _layer()._forward_core(None, None, None, None)


def test_forward_core_decode_only_transposes_state_and_keeps_packed_beta(
    monkeypatch,
):
    decode = _Recorder("decode")
    prefill = _Recorder("prefill")
    monkeypatch.setattr(gdn, "_gdn_decode", decode)
    monkeypatch.setattr(gdn, "_gdn_prefill", prefill)
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: False)
    metadata = _metadata(num_prefills=0, num_actual_tokens=2)
    _install_forward_context(monkeypatch, metadata)
    layer = _layer()
    mixed_qkv = torch.arange(12, dtype=torch.float32).view(4, 3)
    a = torch.arange(4, dtype=torch.float32)
    b = torch.arange(4, dtype=torch.float32) + 1
    out = torch.full((4, 2), -1.0)

    layer._forward_core(mixed_qkv, b, a, out)

    assert prefill.calls == []
    assert len(decode.calls) == 1
    args, kwargs = decode.calls[0]
    assert args[0].shape == (2, 3)
    assert args[1].data_ptr() == a.data_ptr()
    assert args[2].data_ptr() == b.data_ptr()
    assert args[3].tolist() == [1, 2]
    assert args[4].shape == (4, 2)
    assert args[4].data_ptr() == layer.kv_cache[0].data_ptr()
    assert args[5] is layer.kv_cache[1]
    assert args[6].data_ptr() == out.data_ptr()
    assert kwargs["packed_beta"] is True
    assert kwargs["num_key_heads"] == 4


def test_forward_core_mixed_batch_runs_decode_then_skips_invalid_prefills(
    monkeypatch,
):
    decode = _Recorder("decode")
    prefill = _Recorder("prefill")
    monkeypatch.setattr(gdn, "_gdn_decode", decode)
    monkeypatch.setattr(gdn, "_gdn_prefill", prefill)
    monkeypatch.setattr(gdn, "is_conv_state_dim_first", lambda: True)
    metadata = _metadata(
        num_prefills=3,
        num_decode_tokens=1,
        num_actual_tokens=6,
        num_decodes=1,
        non_spec_query_start_loc=torch.tensor([0, 1, 4, 4, 6]),
        non_spec_state_indices_tensor=torch.tensor([0, 2, 0, 3]),
        has_initial_state=torch.tensor([True, False, True, False]),
    )
    _install_forward_context(monkeypatch, metadata)
    layer = _layer()
    mixed_qkv = torch.arange(18, dtype=torch.float32).view(6, 3)
    a = torch.arange(6, dtype=torch.float32)
    b = torch.arange(6, dtype=torch.float32) + 1
    out = torch.zeros(6, 2)

    layer._forward_core(mixed_qkv, b, a, out)

    assert len(decode.calls) == 1
    decode_args, decode_kwargs = decode.calls[0]
    assert decode_args[0].shape == (1, 3)
    assert decode_kwargs["packed_beta"] is False
    # Sequence 1 is valid; sequences 2 and 3 are skipped by slot/empty checks.
    assert len(prefill.calls) == 2
    first_args, first_kwargs = prefill.calls[0]
    assert first_args[0].tolist() == mixed_qkv[1:4].tolist()
    assert first_args[3].tolist() == [2]
    assert first_args[4].tolist() == [False]
    assert first_args[5] is layer.kv_cache[0]
    assert first_args[6].data_ptr() == layer.kv_cache[1][2].data_ptr()
    assert first_args[7].data_ptr() == out[1:4].data_ptr()
    second_args, _ = prefill.calls[1]
    assert second_args[0].tolist() == mixed_qkv[4:6].tolist()
    assert second_args[3].tolist() == [3]
    assert first_kwargs["num_value_heads"] == 6


def test_forward_core_prefill_only_does_not_launch_decode(monkeypatch):
    decode = _Recorder("decode")
    prefill = _Recorder("prefill")
    monkeypatch.setattr(gdn, "_gdn_decode", decode)
    monkeypatch.setattr(gdn, "_gdn_prefill", prefill)
    metadata = _metadata(
        num_decode_tokens=0,
        num_prefills=1,
        num_decodes=0,
        num_actual_tokens=3,
        non_spec_query_start_loc=torch.tensor([0, 3]),
        non_spec_state_indices_tensor=torch.tensor([5]),
        has_initial_state=torch.tensor([True]),
    )
    _install_forward_context(monkeypatch, metadata)
    layer = _layer()

    layer._forward_core(
        torch.zeros(3, 2), torch.zeros(3), torch.zeros(3), torch.zeros(3, 2)
    )

    assert decode.calls == []
    assert len(prefill.calls) == 1


def test_bind_kv_cache_falls_back_to_upstream_for_dense_off(monkeypatch):
    _install_module(
        monkeypatch,
        "vllm_fl.kv_cache.ascend.hybrid",
        uses_dense_hybrid_cache=lambda model_config: False,
        dense_mamba_views=lambda *args: pytest.fail("dense views must not be built"),
    )
    layer = _layer()
    layer.model_config = SimpleNamespace()
    cache = torch.zeros(4, 8)

    layer.bind_kv_cache(cache)

    assert layer.super_bound == [cache]


def test_bind_kv_cache_rebuilds_dense_mamba_views(monkeypatch):
    calls = []

    def dense_mamba_views(flat, state_shape, state_dtype, pages):
        calls.append((flat.data_ptr(), state_shape, state_dtype, pages))
        return (torch.zeros(2, 3), torch.ones(2, 3))

    _install_module(
        monkeypatch,
        "vllm_fl.kv_cache.ascend.hybrid",
        uses_dense_hybrid_cache=lambda model_config: True,
        dense_mamba_views=dense_mamba_views,
    )
    layer = _layer()
    layer.model_config = SimpleNamespace()
    layer.get_state_shape = lambda: (2, 3)
    layer.get_state_dtype = lambda: torch.float16
    cache = torch.zeros(5, 7)

    layer.bind_kv_cache(cache)

    assert layer.super_bound == []
    assert len(layer.kv_cache) == 2
    assert calls == [(cache.view(-1).data_ptr(), (2, 3), torch.float16, 5)]
