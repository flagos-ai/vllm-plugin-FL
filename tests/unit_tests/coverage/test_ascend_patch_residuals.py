# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the residual Ascend patch installations.

Three vendor sources need coverage that no existing CPU test provides:

* ``patch.py`` sub-patches that only ran as part of the full startup
  chain on NPU hosts: the vision position interpolation swap, the fused
  MoE entry-point bridge, the OOT op registrations and the top-k/top-p
  sampler import-failure warning.
* ``patches/triton_compat.py``, which pins ``NPUOptions`` metadata for
  vLLM's JIT monitor.
* ``patches/accelerator_compat.py``, whose version gate, accelerator
  type gate and bridge fallback rules are pinned directly against fake
  torch stacks.

The sources are loaded standalone (importing the vendor package would
pull the NPU stack); their function-level imports resolve from fake
modules injected into ``sys.modules``.
"""

import importlib.util
import io
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_REPO_ROOT = Path(__file__).parents[3]
_VENDOR = "vllm_fl.dispatch.backends.vendor.ascend"


def _load_source(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, _REPO_ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_LOADED = False


def _load_under_test():
    """Load the three patch sources once, at test time (never at collection)."""
    global _LOADED, ascend_patch, triton_compat, accelerator_compat
    if _LOADED:
        return
    ascend_patch = _load_source(
        f"{_VENDOR}.patch", "vllm_fl/dispatch/backends/vendor/ascend/patch.py"
    )
    triton_compat = _load_source(
        f"{_VENDOR}.patches.triton_compat",
        "vllm_fl/dispatch/backends/vendor/ascend/patches/triton_compat.py",
    )
    accelerator_compat = _load_source(
        f"{_VENDOR}.patches.accelerator_compat",
        "vllm_fl/dispatch/backends/vendor/ascend/patches/accelerator_compat.py",
    )
    _LOADED = True


@pytest.fixture(autouse=True)
def _under_test():
    _load_under_test()
    yield


def _fake_leaf(monkeypatch, name, **attributes):
    """Register a fake module for a ``from ... import ...`` statement."""
    module = ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    monkeypatch.setitem(sys.modules, name, module)
    parent_name, _, child = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    if parent is not None:
        monkeypatch.setattr(parent, child, module, raising=False)
    return module


def _fake_chain(monkeypatch, dotted, **leaf_attributes):
    """Install every ``sys.modules`` entry for ``dotted`` with linked parents.

    ``import a.b.c as m`` statements descend the module chain attribute
    by attribute, so each level is registered in ``sys.modules`` and
    exposed on its parent.
    """
    parts = dotted.split(".")
    parent = None
    for depth in range(1, len(parts) + 1):
        module = ModuleType(".".join(parts[:depth]))
        monkeypatch.setitem(sys.modules, module.__name__, module)
        if parent is not None:
            monkeypatch.setattr(parent, parts[depth - 1], module, raising=False)
        parent = module
    for attribute, value in leaf_attributes.items():
        setattr(parent, attribute, value)
    return parent


@contextmanager
def _captured_logs(logger):
    """Capture a logger's records on a temporary stream handler."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)


def test_vision_interpolation_patch_swaps_triton_launcher(monkeypatch):
    native_reference = object()
    qwen3_vl = SimpleNamespace(
        triton_pos_embed_interpolate="triton-launcher",
        pos_embed_interpolate_native=native_reference,
    )
    _fake_leaf(monkeypatch, "vllm.model_executor.models", qwen3_vl=qwen3_vl)

    ascend_patch.patch_vision_position_interpolation()

    assert qwen3_vl.triton_pos_embed_interpolate is native_reference
    # The swap is a plain reassignment, so repeating it keeps the value.
    ascend_patch.patch_vision_position_interpolation()
    assert qwen3_vl.triton_pos_embed_interpolate is native_reference


def test_fused_moe_patch_bridges_plugin_entry_point(monkeypatch):
    ascend_impl = object()
    fused_moe_lib = _fake_chain(
        monkeypatch, "vllm_fl.ops.fused_moe.fused_moe", fused_experts_impl="upstream"
    )
    _fake_leaf(monkeypatch, f"{_VENDOR}.impl.fused_moe", fused_experts_impl=ascend_impl)

    with _captured_logs(ascend_patch.logger) as stream:
        ascend_patch.patch_fused_moe()

    assert fused_moe_lib.fused_experts_impl is ascend_impl
    assert "Failed to patch" not in stream.getvalue()


def test_op_cls_patch_registers_vendor_ops(monkeypatch):
    registrations = []

    def fake_register_oot(**kwargs):
        registrations.append(kwargs)

    encoder_op = object()
    embedding_op = object()
    _fake_leaf(
        monkeypatch,
        "vllm.model_executor.custom_op",
        CustomOp=SimpleNamespace(register_oot=fake_register_oot),
    )
    _fake_leaf(
        monkeypatch,
        f"{_VENDOR}.impl.mm_encoder_attention",
        AscendMMEncoderAttention=encoder_op,
    )
    _fake_leaf(
        monkeypatch,
        f"{_VENDOR}.impl.vocab_parallel_embedding",
        AscendVocabParallelEmbedding=embedding_op,
    )

    with _captured_logs(ascend_patch.logger) as stream:
        ascend_patch.patch_op_cls()

    assert registrations == [
        {"_decorated_op_cls": embedding_op, "name": "VocabParallelEmbedding"},
        {"_decorated_op_cls": encoder_op, "name": "MMEncoderAttention"},
    ]
    assert "Failed to patch" not in stream.getvalue()


def test_topk_topp_sampler_disables_triton_kernel(monkeypatch):
    sampler_module = _fake_chain(
        monkeypatch, "vllm.v1.sample.ops.topk_topp_sampler", HAS_TRITON=True
    )

    with _captured_logs(ascend_patch.logger) as stream:
        ascend_patch.patch_topk_topp_sampler()

    assert sampler_module.HAS_TRITON is False
    assert "Failed to patch" not in stream.getvalue()


def test_topk_topp_sampler_warns_when_module_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops.topk_topp_sampler", None)

    with _captured_logs(ascend_patch.logger) as stream:
        ascend_patch.patch_topk_topp_sampler()

    assert "Failed to patch the top-k/top-p sampler" in stream.getvalue()


def test_triton_hooks_install_missing_launch_cooperative_grid(monkeypatch):
    class NPUOptions:
        pass

    _fake_chain(monkeypatch, "triton.backends.ascend.compiler", NPUOptions=NPUOptions)

    triton_compat.patch_triton_compile_hooks()

    assert NPUOptions.launch_cooperative_grid is False


def test_triton_hooks_preserve_existing_option_and_stay_idempotent(monkeypatch):
    class NPUOptions:
        launch_cooperative_grid = True

    _fake_chain(monkeypatch, "triton.backends.ascend.compiler", NPUOptions=NPUOptions)

    triton_compat.patch_triton_compile_hooks()
    # An owner-provided value is never overwritten.
    assert NPUOptions.launch_cooperative_grid is True

    del NPUOptions.launch_cooperative_grid
    triton_compat.patch_triton_compile_hooks()
    assert NPUOptions.launch_cooperative_grid is False
    # A second patch run leaves the installed value untouched.
    triton_compat.patch_triton_compile_hooks()
    assert NPUOptions.launch_cooperative_grid is False


@pytest.mark.parametrize("torch_version", ["2.9.7", "2.15.0+cpu", "3.0.0"])
def test_memory_bridge_skips_torch_versions_outside_210(monkeypatch, torch_version):
    def unexpected_probe():
        raise AssertionError("the version gate must not probe the accelerator")

    fake_torch = SimpleNamespace(
        __version__=torch_version,
        accelerator=SimpleNamespace(current_accelerator=unexpected_probe),
        npu=SimpleNamespace(),
    )
    monkeypatch.setattr(accelerator_compat, "torch", fake_torch)

    assert accelerator_compat.patch_accelerator_memory() is False


def test_memory_bridge_skips_non_npu_accelerator(monkeypatch):
    fake_torch = SimpleNamespace(
        __version__="2.10.0+cpu",
        accelerator=SimpleNamespace(
            current_accelerator=lambda: SimpleNamespace(type="cuda")
        ),
        npu=SimpleNamespace(),
    )
    monkeypatch.setattr(accelerator_compat, "torch", fake_torch)

    assert accelerator_compat.patch_accelerator_memory() is False


def test_bridge_calls_npu_directly_for_native_accelerator_originals():
    calls = []

    def native_original(*args, **kwargs):
        raise AssertionError("native originals must not be called")

    native_original.__module__ = "torch.accelerator"

    def npu_function(*args, **kwargs):
        calls.append((args, kwargs))
        return "npu-result"

    bridge = accelerator_compat._make_bridge(
        "empty_cache", native_original, npu_function
    )

    assert bridge(1, flag=2) == "npu-result"
    assert calls == [((1,), {"flag": 2})]


def test_bridge_falls_back_to_npu_only_for_empty_memory_stats():
    calls = []

    def empty_stats(*args, **kwargs):
        calls.append("original")
        return {}

    def npu_function(*args, **kwargs):
        calls.append("npu")
        return {"total": 5}

    stats_bridge = accelerator_compat._make_bridge(
        "memory_stats", empty_stats, npu_function
    )
    assert stats_bridge() == {"total": 5}
    assert calls == ["original", "npu"]

    # Non-empty native stats are served without the NPU fallback.
    calls.clear()

    def healthy_stats(*args, **kwargs):
        calls.append("original")
        return {"total": 7}

    healthy_bridge = accelerator_compat._make_bridge(
        "memory_stats", healthy_stats, npu_function
    )
    assert healthy_bridge() == {"total": 7}
    assert calls == ["original"]

    # Other APIs keep even falsy original results.
    calls.clear()
    other_bridge = accelerator_compat._make_bridge(
        "empty_cache", empty_stats, npu_function
    )
    assert other_bridge() == {}
    assert calls == ["original"]


def test_bridge_reraises_runtime_errors_without_allocator_hint():
    def npu_function(*args, **kwargs):
        raise AssertionError("unrelated failures must not reach torch.npu")

    def broken_original(*args, **kwargs):
        raise RuntimeError("unrelated kernel failure")

    bridge = accelerator_compat._make_bridge(
        "empty_cache", broken_original, npu_function
    )
    with pytest.raises(RuntimeError, match="unrelated kernel failure"):
        bridge()


def test_bridge_falls_back_on_allocator_and_assertion_failures():
    calls = []

    def npu_function(*args, **kwargs):
        calls.append("npu")
        return "npu-result"

    def allocator_original(*args, **kwargs):
        raise RuntimeError("DeviceAllocator is not initialized")

    def asserting_original(*args, **kwargs):
        raise AssertionError("allocator assertions disabled")

    allocator_bridge = accelerator_compat._make_bridge(
        "empty_cache", allocator_original, npu_function
    )
    assert allocator_bridge() == "npu-result"

    assertion_bridge = accelerator_compat._make_bridge(
        "empty_cache", asserting_original, npu_function
    )
    assert assertion_bridge() == "npu-result"
    assert calls == ["npu", "npu"]
