# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the residual MUSA compatibility patches.

``vllm_fl/dispatch/backends/vendor/musa/patch.py`` binds vLLM call sites to
MUSA-safe implementations. Most of those functions are pure rebinding logic
around fake vendor modules, so they are pinned here without torch_musa:
sampler routing, device-property/capability overrides, accelerator allocator
APIs, stream wrappers, the MoE top-k softmax bridge, the FlagTree alias, the
inductor ``make_launcher`` metadata fallback, and the FlagGems tuning guards.

Every fake module, torch attribute and patch-global is installed through
``monkeypatch`` or the autouse fixtures, so no state leaks between tests.
"""

import importlib.util
import logging
import os
import sys
from collections import namedtuple
from contextlib import contextmanager, suppress
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/musa/patch.py"

_LOADED = False


def _load_under_test():
    """Load ``musa/patch.py`` under test once, at test time."""
    global _LOADED, musa_patch
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location("musa_patch_under_test", _SOURCE)
    musa_patch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(musa_patch)
    _LOADED = True


_STUB_ROOTS = ("vllm", "vllm_fl", "torch_musa", "triton", "flag_gems", "flaggems_vllm")


@pytest.fixture(autouse=True)
def _restore_import_state():
    saved_modules = {
        name: mod
        for name, mod in sys.modules.items()
        if name.split(".")[0] in _STUB_ROOTS
    }
    yield
    for name in [
        name
        for name in list(sys.modules)
        if name.split(".")[0] in _STUB_ROOTS and name not in saved_modules
    ]:
        del sys.modules[name]
    for name, module in saved_modules.items():
        sys.modules[name] = module
    for name, module in list(sys.modules.items()):
        if "." not in name or name.split(".")[0] not in _STUB_ROOTS:
            continue
        parent_name, _, child = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None:
            with suppress(Exception):
                setattr(parent, child, module)


@pytest.fixture(autouse=True)
def _fresh_patch_state(monkeypatch):
    _load_under_test()
    monkeypatch.setattr(musa_patch, "_patches_applied", False)
    monkeypatch.setattr(musa_patch, "_moe_bias_warned", False)


@contextmanager
def _captured_logs(logger, level=logging.INFO):
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    previous_level = logger.level
    logger.setLevel(level)
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def _fake_chain(monkeypatch, dotted, **leaf_attributes):
    """Install ``dotted`` with a fresh leaf module and return it.

    Intermediate packages are reused when already imported (``torch`` and
    ``vllm_fl`` must not be replaced), while the leaf is always a new module
    so direct assignments inside the patch functions never touch the real
    dependency.
    """
    parts = dotted.split(".")
    parent = None
    for depth in range(1, len(parts) + 1):
        name = ".".join(parts[:depth])
        is_leaf = depth == len(parts)
        module = None if is_leaf else sys.modules.get(name)
        if module is None:
            module = ModuleType(name)
            module.__path__ = []
            monkeypatch.setitem(sys.modules, name, module)
        if parent is not None:
            monkeypatch.setattr(parent, parts[depth - 1], module, raising=False)
        parent = module
    for name, value in leaf_attributes.items():
        monkeypatch.setattr(parent, name, value, raising=False)
    return parent


def test_topk_topp_sampler_uses_pytorch_path(monkeypatch):
    pytorch_impl = lambda *args, **kwargs: "pytorch"
    sampler = _fake_chain(
        monkeypatch,
        "vllm.v1.sample.ops.topk_topp_sampler",
        apply_top_k_top_p="cuda-impl",
        apply_top_k_top_p_pytorch=pytorch_impl,
    )

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_topk_topp_sampler()

    assert sampler.apply_top_k_top_p is pytorch_impl
    assert "Patched apply_top_k_top_p" in stream.getvalue()


def test_topk_topp_sampler_import_failure_logs(monkeypatch):
    vllm = _fake_chain(monkeypatch, "vllm")
    vllm.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm.v1.sample.ops.topk_topp_sampler", None)

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_topk_topp_sampler()

    assert "Failed to patch apply_top_k_top_p for MUSA" in stream.getvalue()


def test_cuda_get_device_properties_patch_rebinds_three_sites(monkeypatch):
    props = SimpleNamespace(memory=123, name="musa")
    _fake_chain(
        monkeypatch,
        "torch_musa",
        get_device_properties=lambda device: props,
    )
    platform_utils = _fake_chain(monkeypatch, "vllm.utils.platform_utils")
    usage_lib = _fake_chain(
        monkeypatch, "vllm.usage.usage_lib", cuda_get_device_properties="old"
    )
    monkeypatch.setattr(torch.cuda, "_musa_device_props_patched", False, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (1, 2))

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_cuda_get_device_properties()

    assert torch.cuda.get_device_capability() == (8, 0)
    assert platform_utils.cuda_get_device_properties(
        0, ["memory", "missing"], False
    ) == (123, None)
    assert (
        usage_lib.cuda_get_device_properties
        is platform_utils.cuda_get_device_properties
    )
    assert torch.cuda._musa_device_props_patched is True
    assert "Patched platform_utils/usage_lib" in stream.getvalue()

    # The marker makes a retry a no-op.
    patched = platform_utils.cuda_get_device_properties
    musa_patch.patch_cuda_get_device_properties()
    assert platform_utils.cuda_get_device_properties is patched


def test_cuda_get_device_properties_failure_logs(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch_musa", raising=False)

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_cuda_get_device_properties()

    assert "Failed to patch cuda_get_device_properties for MUSA" in stream.getvalue()


def test_accelerator_missing_attrs_installs_all_bindings(monkeypatch):
    accelerator = SimpleNamespace()
    monkeypatch.setattr(torch, "accelerator", accelerator, raising=False)
    vendor_calls = []

    def _vendor(name):
        def _call(*args, **kwargs):
            vendor_calls.append((name, args, kwargs))
            return name

        return _call

    names = (
        "empty_cache",
        "memory_allocated",
        "max_memory_allocated",
        "memory_stats",
        "memory_reserved",
        "max_memory_reserved",
        "reset_peak_memory_stats",
        "mem_get_info",
        "synchronize",
        "device",
    )
    torch_musa = _fake_chain(
        monkeypatch,
        "torch_musa",
        **{name: _vendor(name) for name in names},
    )

    with _captured_logs(musa_patch.logger) as stream:
        result = musa_patch.patch_accelerator_missing_attrs()

    assert result is True
    assert accelerator._musa_attrs_patched is True
    assert accelerator.get_memory_info is torch_musa.mem_get_info
    assert accelerator.device_index is torch_musa.device
    accelerator.empty_cache()
    assert vendor_calls == [("empty_cache", (), {})]
    assert "Patched torch.accelerator allocator APIs" in stream.getvalue()

    # A second call short-circuits on the marker.
    assert musa_patch.patch_accelerator_missing_attrs() is True


def test_accelerator_missing_attrs_failure_returns_false(monkeypatch):
    accelerator = SimpleNamespace()
    monkeypatch.setattr(torch, "accelerator", accelerator, raising=False)
    _fake_chain(
        monkeypatch,
        "torch_musa",
        empty_cache=lambda: None,
        memory_allocated=lambda: None,
        max_memory_allocated=lambda: None,
        memory_stats=lambda: None,
        memory_reserved=lambda: None,
        max_memory_reserved=lambda: None,
        reset_peak_memory_stats=lambda: None,
        mem_get_info=lambda: None,
        synchronize=lambda: None,
        device="not-callable",
    )

    with _captured_logs(musa_patch.logger) as stream:
        result = musa_patch.patch_accelerator_missing_attrs()

    assert result is False
    assert not hasattr(accelerator, "empty_cache")
    assert "Failed to patch torch.accelerator attrs for MUSA" in stream.getvalue()


def test_cuda_stream_patch_wraps_context_set_and_current(monkeypatch):
    class MusaStream:
        def __init__(self, name="musa"):
            self.name = name

    musa_calls = []
    musa = SimpleNamespace(
        stream=lambda stream: ("musa-stream", stream),
        set_stream=lambda stream: musa_calls.append(("set", stream)),
        current_stream=lambda device=None: ("musa-current", device),
    )
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    torch_musa = _fake_chain(monkeypatch, "torch_musa", Stream=MusaStream)

    orig_stream = lambda stream: ("orig-stream", stream)
    orig_set = lambda stream: musa_calls.append(("orig-set", stream))
    orig_current = lambda device=None: ("orig-current", device)
    fake_cuda = ModuleType("torch.cuda")
    fake_cuda.stream = orig_stream
    fake_cuda.set_stream = orig_set
    fake_cuda.current_stream = orig_current
    monkeypatch.setitem(sys.modules, "torch.cuda", fake_cuda)
    monkeypatch.setattr(torch, "cuda", fake_cuda, raising=False)

    tls = SimpleNamespace(value="previous")
    torch_utils = _fake_chain(monkeypatch, "vllm.utils.torch_utils")
    torch_utils._current_stream_tls = tls
    shared_experts = _fake_chain(
        monkeypatch,
        "vllm.model_executor.layers.fused_moe.runner.shared_experts",
        aux_stream="original-aux",
    )

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_cuda_stream_for_musa()

    assert torch_utils.aux_stream() is None
    assert shared_experts.aux_stream is torch_utils.aux_stream
    assert "Patched aux_stream" in stream.getvalue()

    musa_stream = torch_musa.Stream()
    with fake_cuda.stream(None) as value:
        assert value is None
    assert fake_cuda.stream(musa_stream) == ("musa-stream", musa_stream)
    other = object()
    assert fake_cuda.stream(other) == ("orig-stream", other)

    fake_cuda.set_stream(musa_stream)
    assert tls.value is musa_stream
    assert musa_calls[-1] == ("set", musa_stream)
    fake_cuda.set_stream(other)
    assert musa_calls[-1] == ("orig-set", other)

    assert fake_cuda.current_stream("gcu") == ("musa-current", "gcu")
    musa.current_stream = _raise_runtime_error
    assert fake_cuda.current_stream("fallback") == ("orig-current", "fallback")
    assert fake_cuda._musa_stream_patched is True
    assert "Patched torch.cuda stream APIs for MUSA" in stream.getvalue()


def _raise_runtime_error(*args, **kwargs):
    raise RuntimeError("no musa stream")


def test_moe_topk_softmax_patches_leaf_and_routers(monkeypatch):
    call_op_calls = []

    def _call_op(name, *args):
        call_op_calls.append((name, args))

    dispatch = _fake_chain(monkeypatch, "vllm_fl.dispatch", call_op=_call_op)
    custom_ops = _fake_chain(monkeypatch, "vllm._custom_ops")
    custom_ops.topk_softmax = "cuda-topk"
    router_a = _fake_chain(
        monkeypatch,
        "vllm.model_executor.layers.fused_moe.router.fused_topk_router",
        vllm_topk_softmax="old-a",
    )
    router_b = _fake_chain(
        monkeypatch,
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
        vllm_topk_softmax="old-b",
    )

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_moe_topk_softmax_for_musa()

    patched = custom_ops.topk_softmax
    assert callable(patched)
    assert router_a.vllm_topk_softmax is patched
    assert router_b.vllm_topk_softmax is patched
    log_text = stream.getvalue()
    assert "Patched vllm_topk_softmax for MUSA" in log_text
    assert "vllm._custom_ops" in log_text
    assert dispatch is sys.modules["vllm_fl.dispatch"]

    weights = torch.zeros(2, 2)
    ids = torch.zeros(2, 2, dtype=torch.int32)
    indices = torch.zeros(2, 2, dtype=torch.int64)
    gating = torch.zeros(2, 4)
    result = patched(weights, ids, indices, gating, True, object(), object())

    assert result == (weights, ids)
    assert call_op_calls == [("topk_softmax", (weights, ids, indices, gating, True))]


def test_moe_topk_softmax_warns_once_for_bias(monkeypatch):
    _fake_chain(monkeypatch, "vllm_fl.dispatch", call_op=lambda *args: None)
    custom_ops = _fake_chain(monkeypatch, "vllm._custom_ops")
    _fake_chain(
        monkeypatch,
        "vllm.model_executor.layers.fused_moe.router.fused_topk_router",
    )
    _fake_chain(
        monkeypatch,
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
    )

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_moe_topk_softmax_for_musa()
        patched = custom_ops.topk_softmax
        patched(None, None, None, None, False, object(), None)
        patched(None, None, None, None, False, object(), None)

    assert stream.getvalue().count("ignores e_score_correction_bias") == 1


def test_moe_topk_softmax_without_any_call_site_warns(monkeypatch):
    _fake_chain(monkeypatch, "vllm_fl.dispatch", call_op=lambda *args: None)
    vllm = _fake_chain(monkeypatch, "vllm")
    vllm.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", None)
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.router.fused_topk_router",
        None,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router",
        None,
    )

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_moe_topk_softmax_for_musa()

    assert "no call site patched" in stream.getvalue()


def test_moe_topk_softmax_import_failure_logs(monkeypatch):
    _fake_chain(monkeypatch, "vllm_fl.dispatch")

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_moe_topk_softmax_for_musa()

    assert "cannot import dispatch call_op" in stream.getvalue()


def test_triton_mtgpu_alias_and_musa_testing_stub(monkeypatch):
    do_bench = lambda *args, **kwargs: "bench"
    _fake_chain(monkeypatch, "triton.testing", do_bench=do_bench)
    mthreads = ModuleType("triton.backends.mthreads")
    monkeypatch.setitem(sys.modules, "triton.backends.mthreads", mthreads)
    child = ModuleType("triton.backends.mthreads.driver")
    monkeypatch.setitem(sys.modules, "triton.backends.mthreads.driver", child)
    backends = _fake_chain(monkeypatch, "triton.backends")
    backends.mthreads = mthreads

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_triton_mtgpu_alias_for_musa()

    assert backends.mtgpu is mthreads
    assert sys.modules["triton.backends.mtgpu"] is mthreads
    assert sys.modules["triton.backends.mtgpu.driver"] is child
    stub = sys.modules["triton.backends.mtgpu.musa_testing"]
    assert stub.do_bench is do_bench
    assert getattr(mthreads, "musa_testing", None) is stub
    assert "Aliased triton.backends.mtgpu" in stream.getvalue()


def test_triton_mtgpu_alias_without_mthreads_skips_alias(monkeypatch):
    backends = _fake_chain(monkeypatch, "triton.backends")
    _fake_chain(monkeypatch, "triton.testing", do_bench=lambda: None)

    with _captured_logs(musa_patch.logger, logging.DEBUG) as stream:
        musa_patch.patch_triton_mtgpu_alias_for_musa()

    assert not hasattr(backends, "mtgpu")
    assert "triton.backends.mthreads not found" in stream.getvalue()


def test_inductor_make_launcher_adds_cluster_dims(monkeypatch):
    base_meta = namedtuple("KernelMetadata", ["num_warps", "num_stages"])
    calls = []

    class TritonCompileResult:
        def __init__(self, kernel):
            self.kernel = kernel

        def make_launcher(self):
            calls.append(self.kernel)
            return self.kernel.metadata.cluster_dims

    heuristics = _fake_chain(monkeypatch, "torch._inductor.runtime.triton_heuristics")
    heuristics.TritonCompileResult = TritonCompileResult
    kernel = SimpleNamespace(metadata=base_meta(4, 2))

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_inductor_triton_for_musa()

    assert TritonCompileResult(kernel).make_launcher() == (1, 1, 1)
    assert calls == [kernel]
    assert type(kernel.metadata)._fields == (
        "num_warps",
        "num_stages",
        "cluster_dims",
    )
    assert kernel.metadata.num_warps == 4
    assert kernel.metadata.num_stages == 2
    assert "cluster_dims fallback" in stream.getvalue()

    # A second install short-circuits on the marker.
    launcher = TritonCompileResult.make_launcher
    musa_patch.patch_inductor_triton_for_musa()
    assert TritonCompileResult.make_launcher is launcher


def test_inductor_make_launcher_keeps_existing_cluster_dims(monkeypatch):
    meta_cls = namedtuple("KernelMetadata", ["num_warps", "cluster_dims"])
    calls = []

    class TritonCompileResult:
        def __init__(self, kernel):
            self.kernel = kernel

        def make_launcher(self):
            calls.append(self.kernel)
            return self.kernel.metadata.cluster_dims

    heuristics = _fake_chain(monkeypatch, "torch._inductor.runtime.triton_heuristics")
    heuristics.TritonCompileResult = TritonCompileResult
    meta = meta_cls(4, (2, 2, 2))
    kernel = SimpleNamespace(metadata=meta)

    musa_patch.patch_inductor_triton_for_musa()

    assert TritonCompileResult(kernel).make_launcher() == (2, 2, 2)
    assert kernel.metadata is meta


class _FakeConfig:
    def __init__(self, pre_hook=None):
        self.pre_hook = pre_hook
        self.pre_hook_args = None

    def all_kwargs(self):
        return {"config_flag": "on"}

    def run_pre_hook(self, kwargs):
        self.pre_hook_args = kwargs


def _make_tuner(capturing):
    original_calls = []

    def _orig_run(self, *args, **kwargs):
        original_calls.append((args, kwargs))
        return "original"

    class LibTuner:
        run = _orig_run

        def __init__(self):
            self.arg_names = ["a", "b"]
            self.configs = []
            self.cache = {}
            self.fn = SimpleNamespace(run=self._run_fn)
            self.seen_tuned_metas = {"stale": True}
            self.nargs = None
            self.best_config = None
            self.fn_calls = []

        def _run_fn(self, *args, **kwargs):
            self.fn_calls.append((args, kwargs))
            return "launched"

        def get_key(self, key_args):
            return ("key", tuple(sorted(key_args.items())))

    musa = SimpleNamespace(is_current_stream_capturing=lambda: capturing)
    return LibTuner, original_calls, musa


def test_flag_gems_capture_safe_tuning_non_capturing_delegates(monkeypatch):
    LibTuner, original_calls, musa = _make_tuner(capturing=False)
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    _fake_chain(monkeypatch, "torch_musa")
    libentry = _fake_chain(monkeypatch, "flag_gems.utils.libentry")
    libentry.LibTuner = LibTuner

    musa_patch.patch_flag_gems_capture_safe_tuning()
    tuner = LibTuner()
    result = tuner.run(1, b=2)

    assert result == "original"
    assert original_calls == [((1,), {"b": 2})]


def test_flag_gems_capture_safe_tuning_uses_cached_config(monkeypatch):
    LibTuner, original_calls, musa = _make_tuner(capturing=True)
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    _fake_chain(monkeypatch, "torch_musa")
    libentry = _fake_chain(monkeypatch, "flag_gems.utils.libentry")
    libentry.LibTuner = LibTuner

    musa_patch.patch_flag_gems_capture_safe_tuning()
    tuner = LibTuner()
    config = _FakeConfig(pre_hook=lambda kwargs: config.run_pre_hook(kwargs))
    tuner.cache[tuner.get_key({"a": 1, "b": 2})] = config

    result = tuner.run(1, b=2)

    assert result == "launched"
    assert original_calls == []
    assert tuner.best_config is config
    assert tuner.nargs is None
    assert tuner.seen_tuned_metas == {}
    assert tuner.fn_calls == [((1,), {"b": 2, "config_flag": "on"})]
    assert config.pre_hook_args == {
        "a": 1,
        "b": 2,
        "config_flag": "on",
    }


def test_flag_gems_capture_safe_tuning_falls_back_to_static_config(monkeypatch):
    LibTuner, original_calls, musa = _make_tuner(capturing=True)
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    _fake_chain(monkeypatch, "torch_musa")
    libentry = _fake_chain(monkeypatch, "flag_gems.utils.libentry")
    libentry.LibTuner = LibTuner

    musa_patch.patch_flag_gems_capture_safe_tuning()
    tuner = LibTuner()
    config = _FakeConfig()
    tuner.configs = [config]

    assert tuner.run(1, b=2) == "launched"
    assert tuner.best_config is config
    assert original_calls == []


def test_flag_gems_capture_safe_tuning_refuses_without_any_config(monkeypatch):
    LibTuner, original_calls, musa = _make_tuner(capturing=True)
    monkeypatch.setattr(torch, "musa", musa, raising=False)
    _fake_chain(monkeypatch, "torch_musa")
    libentry = _fake_chain(monkeypatch, "flag_gems.utils.libentry")
    libentry.LibTuner = LibTuner

    musa_patch.patch_flag_gems_capture_safe_tuning()
    tuner = LibTuner()

    with pytest.raises(RuntimeError, match="refusing to benchmark"):
        tuner.run(1, b=2)

    assert tuner.nargs is None
    assert original_calls == []


@pytest.mark.parametrize(
    ("flagtune", "use_flagtune", "expected_calls", "expected_value"),
    [
        (None, None, 1, "0"),
        ("1", None, 0, None),
        (None, "0", 0, "0"),
    ],
)
def test_flag_gems_disable_flagtune_env_gate(
    monkeypatch, flagtune, use_flagtune, expected_calls, expected_value
):
    if flagtune is None:
        monkeypatch.delenv("VLLM_FL_MUSA_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("VLLM_FL_MUSA_FLAGTUNE", flagtune)
    if use_flagtune is None:
        monkeypatch.delenv("USE_FLAGTUNE", raising=False)
    else:
        monkeypatch.setenv("USE_FLAGTUNE", use_flagtune)

    with _captured_logs(musa_patch.logger) as stream:
        musa_patch.patch_flag_gems_disable_flagtune()

    if expected_value is None:
        assert "USE_FLAGTUNE" not in os.environ
    else:
        assert os.environ["USE_FLAGTUNE"] == expected_value
    assert stream.getvalue().count("Disabled FlagGems FlagTune") == expected_calls


def _recorder(calls, name):
    def _record():
        calls.append(name)

    return _record


def test_apply_musa_patches_sequence_and_retry_state(monkeypatch):
    calls = []
    names = [
        "patch_topk_topp_sampler",
        "patch_cuda_get_device_properties",
        "patch_cuda_stream_for_musa",
        "patch_inductor_triton_for_musa",
        "patch_moe_topk_softmax_for_musa",
        "patch_triton_mtgpu_alias_for_musa",
        "patch_device_config_for_musa",
        "patch_musa_vision_rotary_layout",
        "patch_flag_gems_capture_safe_tuning",
        "patch_flag_gems_disable_flagtune",
    ]
    for name in names:
        monkeypatch.setattr(musa_patch, name, _recorder(calls, name))

    result = {"value": False}
    monkeypatch.setattr(
        musa_patch,
        "patch_accelerator_missing_attrs",
        lambda: result["value"],
    )

    musa_patch.apply_musa_patches()
    assert calls == names
    # The optional allocator shim decides whether startup retries.
    assert musa_patch._patches_applied is False

    calls.clear()
    musa_patch.apply_musa_patches()
    assert calls == names

    result["value"] = True
    musa_patch.apply_musa_patches()
    assert musa_patch._patches_applied is True
    calls.clear()
    musa_patch.apply_musa_patches()
    assert calls == []
