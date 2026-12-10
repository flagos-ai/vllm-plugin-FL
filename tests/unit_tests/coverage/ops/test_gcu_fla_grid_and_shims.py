# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU FLA grid guard and ABI shims.

Four GCU modules are exercised here without Triton or GCU hardware:

* ``impl/chunk_delta_h.py`` chooses between the pristine upstream launcher
  and its own bounded-grid kernel, then packs ``N * H`` into a 2-D launch
  grid that stays under the GCU limits.
* ``impl/fla_grid.py`` rebinds the upstream ``chunk_fwd_o`` to the GCU one.
* ``impl/vocab_mask.py`` validates its ABI, dtype and compiler options and
  launches the mask kernel with the expected grid and block arguments.
* ``impl/logprob.py`` rebuilds ``compute_topk_scores`` with a host top-k
  helper and rebinds both import sites.

All modules are loaded from source; their ``vllm`` and Triton dependencies
are answered by fake module chains, restored by the autouse fixture.
"""

import builtins
import importlib.util
import logging
import sys
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_GCU = "vllm_fl/dispatch/backends/vendor/gcu"
_PACKAGE = "_gcu_fla_under_test"


def _install_chain(monkeypatch, dotted, **leaf_attributes):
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


_INDEX_CALLS = []


def _prepare_chunk_indices(cu_seqlens, chunk_size):
    _INDEX_CALLS.append(("indices", cu_seqlens, chunk_size))
    return torch.tensor([[0, 0], [1, 1]])


def _prepare_chunk_offsets(cu_seqlens, chunk_size):
    _INDEX_CALLS.append(("offsets", cu_seqlens, chunk_size))
    return torch.tensor([0, 1, 2])


class _FakeTriton:
    @staticmethod
    def cdiv(value, divisor):
        return -(-value // divisor)

    @staticmethod
    def jit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn

    @staticmethod
    def heuristics(*args, **kwargs):
        return lambda fn: fn

    @staticmethod
    def autotune(*args, **kwargs):
        return lambda fn: fn

    @staticmethod
    def Config(*args, **kwargs):
        return SimpleNamespace(kwargs)


def _install_chain_plain(dotted, **attributes):
    parts = dotted.split(".")
    parent = None
    for depth in range(1, len(parts) + 1):
        name = ".".join(parts[:depth])
        module = sys.modules.get(name)
        if module is None:
            module = ModuleType(name)
            sys.modules[name] = module
        if parent is not None:
            setattr(parent, parts[depth - 1], module)
        parent = module
    for name, value in attributes.items():
        setattr(parent, name, value)
    return parent


def _install_common_plain():
    triton = _FakeTriton()
    _install_chain_plain(
        "vllm.triton_utils",
        triton=triton,
        tl=SimpleNamespace(constexpr=object(), float32="float32", int32="int32"),
    )
    _install_chain_plain(
        "vllm.third_party.flash_linear_attention.ops.index",
        prepare_chunk_indices=_prepare_chunk_indices,
        prepare_chunk_offsets=_prepare_chunk_offsets,
    )
    _install_chain_plain(
        "vllm.third_party.flash_linear_attention.ops.op",
        exp=lambda x: x,
        exp2=lambda x: x,
    )
    _install_chain_plain(
        "vllm.third_party.flash_linear_attention.ops.utils",
        FLA_CHUNK_SIZE=64,
        use_cuda_graph=False,
    )


_RELATIVE_STUBS = {}


def _stub_relative_import(name, globals=None, locals=None, fromlist=(), level=0):
    stub = _RELATIVE_STUBS.get((name, level))
    if stub is not None:
        return stub
    return builtins.__import__(name, globals, locals, fromlist, level)


def _load_source(module_name, relative_path, package=None):
    spec = importlib.util.spec_from_file_location(
        module_name, _REPOSITORY_ROOT / relative_path
    )
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {
        **vars(builtins),
        "__import__": _stub_relative_import,
    }
    if package is not None:
        module.__package__ = package
    spec.loader.exec_module(module)
    return module


_install_common_plain()
_BASELINE_MODULES = dict(sys.modules)

chunk_delta_h = _load_source(
    f"{_PACKAGE}.chunk_delta_h",
    f"{_GCU}/impl/chunk_delta_h.py",
    package=_PACKAGE,
)
fla_grid = _load_source(
    f"{_PACKAGE}.fla_grid",
    f"{_GCU}/impl/fla_grid.py",
    package=_PACKAGE,
)
vocab_mask = _load_source(
    f"{_PACKAGE}.vocab_mask",
    f"{_GCU}/impl/vocab_mask.py",
    package=_PACKAGE,
)
logprob = _load_source(
    f"{_PACKAGE}.logprob",
    f"{_GCU}/impl/logprob.py",
    package=_PACKAGE,
)


@pytest.fixture(autouse=True)
def _restore_import_state():
    saved = dict(sys.modules)
    yield
    for name in [name for name in sys.modules if name not in saved and "." in name]:
        del sys.modules[name]
    for name, module in saved.items():
        sys.modules[name] = module
    for name, module in list(sys.modules.items()):
        if "." not in name:
            continue
        parent_name, _, child = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None:
            with suppress(Exception):
                setattr(parent, child, module)


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    _INDEX_CALLS.clear()
    _RELATIVE_STUBS.clear()
    monkeypatch.setattr(chunk_delta_h, "_patched", False)
    monkeypatch.setattr(chunk_delta_h, "_upstream_launcher", None)
    _clear_kernel_cache()
    yield
    _clear_kernel_cache()


def _clear_kernel_cache():
    cache_clear = getattr(vocab_mask._get_kernel, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()


@contextmanager
def _captured_logs(logger, level=logging.INFO):
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    previous = logger.level
    logger.setLevel(level)
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


class _KernelRecorder:
    def __init__(self):
        self.grid = None
        self.calls = []

    def __getitem__(self, grid):
        self.grid = grid

        def _launch(*args, **kwargs):
            self.calls.append((args, kwargs))

        return _launch


@pytest.mark.parametrize(
    ("value", "nh_total", "bv", "expected"),
    [
        (128, 100, 64, (200, 1)),
        (100, 10, 32, (40, 1)),
        (64, 100_000, 64, (65535, 2)),
        (64, 20_000_000, 64, (65535, 255)),
    ],
)
def test_gcu_grid_respects_axis_limits(value, nh_total, bv, expected):
    assert chunk_delta_h._gcu_grid(value, nh_total, {"BV": bv}) == expected


def _make_inputs(batch=1, tokens=8, heads=1, hg=1, k=16, v=32):
    k_tensor = torch.randn(batch, tokens, hg, k)
    w_tensor = torch.randn(batch, tokens, heads, k)
    u_tensor = torch.randn(batch, tokens, heads, v)
    return k_tensor, w_tensor, u_tensor


def test_launcher_uses_bounded_kernel_and_shapes(monkeypatch):
    recorder = _KernelRecorder()
    monkeypatch.setattr(
        chunk_delta_h,
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_gcu",
        recorder,
    )
    k_tensor, w_tensor, u_tensor = _make_inputs()

    h, v_new, final_state = chunk_delta_h.chunk_gated_delta_rule_fwd_h_gcu(
        k_tensor,
        w_tensor,
        u_tensor,
        output_final_state=True,
        chunk_size=4,
    )

    assert h.shape == (1, 2, 1, 32, 16)
    assert v_new is not None and v_new.shape == u_tensor.shape
    assert final_state.shape == (1, 1, 32, 16)
    assert final_state.dtype == torch.float32
    assert recorder.grid({"BV": 64}) == (1, 1)

    _, kwargs = recorder.calls[0]
    assert kwargs["T"] == 8
    assert kwargs["H"] == 1
    assert kwargs["Hg"] == 1
    assert kwargs["K"] == 16
    assert kwargs["V"] == 32
    assert kwargs["BT"] == 4
    assert kwargs["USE_EXP2"] is False
    assert kwargs["NH_TOTAL"] == 1
    assert kwargs["cu_seqlens"] is None
    assert kwargs["chunk_offsets"] is None
    assert kwargs["h0"] is None
    assert kwargs["ht"] is final_state


def test_launcher_skips_v_new_when_not_saved(monkeypatch):
    recorder = _KernelRecorder()
    monkeypatch.setattr(
        chunk_delta_h,
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_gcu",
        recorder,
    )
    k_tensor, w_tensor, u_tensor = _make_inputs()

    _, v_new, final_state = chunk_delta_h.chunk_gated_delta_rule_fwd_h_gcu(
        k_tensor,
        w_tensor,
        u_tensor,
        save_new_value=False,
    )

    assert v_new is None
    assert final_state is None
    assert recorder.calls[0][1]["v_new"] is None


def test_launcher_delegates_to_upstream_when_conditions_hold(monkeypatch):
    upstream_calls = []

    def _upstream(k, w, u, **kwargs):
        upstream_calls.append((k, w, u, kwargs))
        return "upstream-result"

    monkeypatch.setattr(chunk_delta_h, "_upstream_launcher", _upstream)
    recorder = _KernelRecorder()
    monkeypatch.setattr(
        chunk_delta_h,
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_gcu",
        recorder,
    )
    k_tensor, w_tensor, u_tensor = _make_inputs()

    result = chunk_delta_h.chunk_gated_delta_rule_fwd_h_gcu(
        k_tensor,
        w_tensor,
        u_tensor,
        g=torch.zeros(1, 8, 1),
        output_final_state=True,
        chunk_size=16,
        save_new_value=False,
    )

    assert result == "upstream-result"
    assert recorder.calls == []
    _, _, _, kwargs = upstream_calls[0]
    assert kwargs["g"] is not None
    assert kwargs["output_final_state"] is True
    assert kwargs["chunk_size"] == 16
    assert kwargs["save_new_value"] is False


@pytest.mark.parametrize(
    ("override", "index_calls"),
    [
        ({"use_exp2": True}, []),
        ({"chunk_indices": torch.zeros(2, 2, dtype=torch.int32)}, []),
        (
            {
                "cu_seqlens": torch.tensor([0, 4, 8]),
                "chunk_offsets": torch.tensor([0, 1, 2]),
            },
            ["indices"],
        ),
    ],
)
def test_launcher_bypasses_upstream_fast_path(monkeypatch, override, index_calls):
    monkeypatch.setattr(chunk_delta_h, "_upstream_launcher", lambda *a, **k: "x")
    recorder = _KernelRecorder()
    monkeypatch.setattr(
        chunk_delta_h,
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_gcu",
        recorder,
    )
    k_tensor, w_tensor, u_tensor = _make_inputs()
    kwargs = {"chunk_indices": None, "chunk_offsets": None, "cu_seqlens": None}
    kwargs.update(override)

    chunk_delta_h.chunk_gated_delta_rule_fwd_h_gcu(
        k_tensor, w_tensor, u_tensor, **kwargs
    )

    assert len(recorder.calls) == 1
    assert [call[0] for call in _INDEX_CALLS] == index_calls


def test_launcher_uses_explicit_chunk_indices_and_converts_offsets(monkeypatch):
    recorder = _KernelRecorder()
    monkeypatch.setattr(
        chunk_delta_h,
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_gcu",
        recorder,
    )
    k_tensor, w_tensor, u_tensor = _make_inputs()
    cu_seqlens = torch.tensor([0, 4, 8])
    chunk_indices = torch.zeros(2, 2, dtype=torch.int32)
    chunk_offsets = torch.tensor([0, 1, 2], dtype=torch.int64)

    h, _, _ = chunk_delta_h.chunk_gated_delta_rule_fwd_h_gcu(
        k_tensor,
        w_tensor,
        u_tensor,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )

    assert h.shape[1] == 2
    assert _INDEX_CALLS == []
    assert recorder.calls[0][1]["chunk_offsets"].dtype == torch.int32


def test_launcher_rejects_head_dim_above_256(monkeypatch):
    recorder = _KernelRecorder()
    monkeypatch.setattr(
        chunk_delta_h,
        "chunk_gated_delta_rule_fwd_kernel_h_blockdim64_gcu",
        recorder,
    )
    k_tensor, w_tensor, u_tensor = _make_inputs(k=512)

    with pytest.raises(AssertionError, match="larger than 256"):
        chunk_delta_h.chunk_gated_delta_rule_fwd_h_gcu(k_tensor, w_tensor, u_tensor)
    assert recorder.calls == []


def test_apply_chunk_delta_h_patch_rebinds_three_modules(monkeypatch):
    sentinel = object()
    chunk_mod = _install_chain(
        monkeypatch,
        "vllm.third_party.flash_linear_attention.ops.chunk",
        chunk_gated_delta_rule_fwd_h="chunk-original",
    )
    delta_mod = _install_chain(
        monkeypatch,
        "vllm.third_party.flash_linear_attention.ops.chunk_delta_h",
        chunk_gated_delta_rule_fwd_h=sentinel,
    )
    kda_mod = _install_chain(
        monkeypatch,
        "vllm.third_party.flash_linear_attention.ops.kda",
        chunk_gated_delta_rule_fwd_h="kda-original",
    )
    monkeypatch.setattr(
        torch,
        "gcu",
        SimpleNamespace(is_available=lambda: True),
        raising=False,
    )

    with _captured_logs(chunk_delta_h.logger) as stream:
        chunk_delta_h.apply_chunk_delta_h_gcu_patch()

    assert chunk_delta_h._upstream_launcher is sentinel
    assert (
        chunk_delta_h.chunk_gated_delta_rule_fwd_h_gcu
        is delta_mod.chunk_gated_delta_rule_fwd_h
    )
    assert chunk_mod.chunk_gated_delta_rule_fwd_h is (
        chunk_delta_h.chunk_gated_delta_rule_fwd_h_gcu
    )
    assert kda_mod.chunk_gated_delta_rule_fwd_h is (
        chunk_delta_h.chunk_gated_delta_rule_fwd_h_gcu
    )
    assert chunk_delta_h._patched is True
    assert "Patched chunk_gated_delta_rule_fwd_h for GCU" in stream.getvalue()

    chunk_delta_h.apply_chunk_delta_h_gcu_patch()
    assert chunk_delta_h._upstream_launcher is sentinel


def test_apply_chunk_delta_h_patch_skips_without_gcu(monkeypatch):
    monkeypatch.setattr(
        torch,
        "gcu",
        SimpleNamespace(is_available=lambda: False),
        raising=False,
    )
    _install_chain(
        monkeypatch,
        "vllm.third_party.flash_linear_attention.ops.chunk_delta_h",
    )

    chunk_delta_h.apply_chunk_delta_h_gcu_patch()

    assert chunk_delta_h._patched is False
    assert chunk_delta_h._upstream_launcher is None


def test_apply_chunk_delta_h_patch_warns_on_import_failure(monkeypatch):
    monkeypatch.setattr(
        torch,
        "gcu",
        SimpleNamespace(is_available=lambda: True),
        raising=False,
    )

    with _captured_logs(chunk_delta_h.logger) as stream:
        chunk_delta_h.apply_chunk_delta_h_gcu_patch()

    assert "Failed to patch chunk_gated_delta_rule_fwd_h for GCU" in (stream.getvalue())
    assert chunk_delta_h._patched is False


def test_gcu_flat_grid_bounds_and_rejects(monkeypatch):
    assert fla_grid.gcu_flat_grid(1) == (1, 1)
    assert fla_grid.gcu_flat_grid(65535) == (65535, 1)
    assert fla_grid.gcu_flat_grid(130000) == (65535, 2)
    with pytest.raises(ValueError, match="at least one program"):
        fla_grid.gcu_flat_grid(0)
    with pytest.raises(ValueError, match="exceeds GCU grid capacity"):
        fla_grid.gcu_flat_grid(65535 * 256)


def test_apply_fla_grid_patch_rebinds_chunk_fwd_o(monkeypatch):
    sentinel = object()
    _RELATIVE_STUBS[("chunk_o_gcu", 1)] = SimpleNamespace(chunk_fwd_o=sentinel)
    chunk_mod = _install_chain(
        monkeypatch,
        "vllm.third_party.flash_linear_attention.ops.chunk",
        chunk_fwd_o="chunk-original",
    )
    chunk_o_mod = _install_chain(
        monkeypatch,
        "vllm.third_party.flash_linear_attention.ops.chunk_o",
        chunk_fwd_o="chunk-o-original",
    )

    fla_grid.apply_fla_grid_gcu_patch()

    assert chunk_mod.chunk_fwd_o is sentinel
    assert chunk_o_mod.chunk_fwd_o is sentinel


class _MaskKernel:
    def __init__(self):
        self.grid = None
        self.calls = []

    def __getitem__(self, grid):
        self.grid = grid

        def _launch(*args, **kwargs):
            self.calls.append((args, kwargs))

        return _launch


def test_vocab_mask_launch_contract(monkeypatch):
    kernel = _MaskKernel()
    monkeypatch.setattr(vocab_mask, "_get_kernel", lambda: kernel)
    ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)

    output, mask = vocab_mask.get_masked_input_and_mask(ids, 0, 4, 0, 4, 8)

    assert output.dtype == torch.int64
    assert output.shape == ids.shape
    assert mask.dtype == torch.bool
    assert kernel.grid == ((4 + 255) // 256,)
    args, kwargs = kernel.calls[0]
    assert args == (ids, output, mask, 4, 0, 4, 0, 4, 8)
    assert kwargs == {"BLOCK": 256, "enable_i64": True}


def test_vocab_mask_empty_input_skips_launch(monkeypatch):
    kernel = _MaskKernel()
    monkeypatch.setattr(vocab_mask, "_get_kernel", lambda: kernel)
    ids = torch.empty(0, dtype=torch.int64)

    output, mask = vocab_mask.get_masked_input_and_mask(ids, 0, 0, 0, 0, 0)

    assert output.numel() == 0
    assert mask.numel() == 0
    assert kernel.calls == []


@pytest.mark.parametrize(
    "ids",
    [
        torch.zeros(2, 2, dtype=torch.float32),
        torch.zeros(2, 2, dtype=torch.int64).t(),
    ],
)
def test_vocab_mask_rejects_dtype_and_layout(monkeypatch, ids):
    monkeypatch.setattr(vocab_mask, "_get_kernel", lambda: _MaskKernel())

    with pytest.raises(ValueError, match="contiguous int32 or int64"):
        vocab_mask.get_masked_input_and_mask(ids, 0, 0, 0, 0, 0)


def _matching_mask_signature(
    input_,
    org_vocab_start_index,
    org_vocab_end_index,
    num_org_vocab_padding,
    added_vocab_start_index,
    added_vocab_end_index,
):
    return None


def test_install_vocab_mask_accepts_matching_abi():
    embedding = SimpleNamespace(get_masked_input_and_mask=_matching_mask_signature)

    vocab_mask._install_vocab_mask(embedding)

    assert embedding.get_masked_input_and_mask is (vocab_mask.get_masked_input_and_mask)


def test_install_vocab_mask_unwraps_torchdynamo_original():
    def _wrapper(*args, **kwargs):
        return None

    _wrapper._torchdynamo_orig_callable = _matching_mask_signature
    embedding = SimpleNamespace(get_masked_input_and_mask=_wrapper)

    vocab_mask._install_vocab_mask(embedding)

    assert embedding.get_masked_input_and_mask is (vocab_mask.get_masked_input_and_mask)


def test_install_vocab_mask_rejects_unknown_abi():
    def _wrong(input_, start, end):
        return None

    embedding = SimpleNamespace(get_masked_input_and_mask=_wrong)

    with pytest.raises(RuntimeError, match="Unknown vLLM vocabulary mask ABI"):
        vocab_mask._install_vocab_mask(embedding)


def test_apply_vocab_mask_patch_validates_kernel_on_enflame(monkeypatch):
    kernel_calls = []
    monkeypatch.setattr(
        vocab_mask, "_get_kernel", lambda: kernel_calls.append("kernel")
    )
    _install_chain(
        monkeypatch,
        "vllm.platforms",
        current_platform=SimpleNamespace(vendor_name="enflame"),
    )
    embedding = _install_chain(
        monkeypatch,
        "vllm.model_executor.layers.vocab_parallel_embedding",
        get_masked_input_and_mask=_matching_mask_signature,
    )

    vocab_mask.apply_vocab_mask_gcu_patch()

    assert kernel_calls == ["kernel"]
    assert embedding.get_masked_input_and_mask is (vocab_mask.get_masked_input_and_mask)


def test_apply_vocab_mask_patch_skips_other_vendors(monkeypatch):
    kernel_calls = []
    monkeypatch.setattr(
        vocab_mask, "_get_kernel", lambda: kernel_calls.append("kernel")
    )
    _install_chain(
        monkeypatch,
        "vllm.platforms",
        current_platform=SimpleNamespace(vendor_name="ascend"),
    )

    vocab_mask.apply_vocab_mask_gcu_patch()

    assert kernel_calls == []


def test_get_kernel_uses_flagtree_options(monkeypatch):
    @dataclass
    class GCUOptions:
        enable_i64: bool = True

    kernel = object()

    def _mask_kernel():
        return kernel

    _RELATIVE_STUBS[("vocab_mask_kernel", 1)] = SimpleNamespace(
        _mask_kernel=_mask_kernel
    )
    _install_chain(
        monkeypatch,
        "triton.backends.enflame.compiler",
        GCUOptions=GCUOptions,
    )

    assert vocab_mask._get_kernel() is _mask_kernel


def test_get_kernel_requires_enable_i64(monkeypatch):
    @dataclass
    class GCUOptions:
        other: bool = True

    _install_chain(
        monkeypatch,
        "triton.backends.enflame.compiler",
        GCUOptions=GCUOptions,
    )

    with pytest.raises(RuntimeError, match="requires compiler enable_i64"):
        vocab_mask._get_kernel()


def test_get_kernel_falls_back_to_triton_gcu(monkeypatch):
    @dataclass
    class GCUOptions:
        enable_i64: bool = True

    kernel = object()
    _RELATIVE_STUBS[("vocab_mask_kernel", 1)] = SimpleNamespace(
        _mask_kernel=lambda: kernel
    )
    _install_chain(
        monkeypatch,
        "triton_gcu.triton.compiler",
        GCUOptions=GCUOptions,
    )

    resolved = vocab_mask._get_kernel()
    assert resolved() is kernel


def test_logprob_torch_delegates_other_attributes():
    helper = logprob._LogprobTorch()

    assert helper.zeros is torch.zeros
    assert helper.arange is torch.arange


def test_logprob_topk_uses_torch_on_non_gcu():
    helper = logprob._LogprobTorch()
    values = torch.tensor([1.0, 3.0, 2.0])

    result = helper.topk(values, 2)

    expected = torch.topk(values, 2)
    assert torch.equal(result.values, expected.values)
    assert torch.equal(result.indices, expected.indices)


class _GcuDevice(str):
    @property
    def type(self):
        return "gcu"


class _GcuTensor:
    def __init__(self, data):
        self._data = data
        self.device = _GcuDevice("cpu")

    def detach(self):
        return self

    def cpu(self):
        return self._data


def test_logprob_topk_moves_indices_back_to_input_device():
    helper = logprob._LogprobTorch()
    host = torch.tensor([[1.0, 3.0, 2.0]])

    result = helper.topk(_GcuTensor(host), 2)

    assert result.values.device.type == "cpu"
    assert result.indices.device.type == "cpu"
    assert result.indices.tolist() == [[1, 2]]
    assert result.values.tolist() == [[3.0, 2.0]]


def test_apply_logprob_patch_rebuilds_and_rebinds(monkeypatch):
    def compute_topk_scores(logits, k=2):
        return "original"

    logprob_mod = _install_chain(
        monkeypatch,
        "vllm.v1.worker.gpu.sample.logprob",
        compute_topk_scores=compute_topk_scores,
    )
    sampler_mod = _install_chain(
        monkeypatch,
        "vllm.v1.worker.gpu.sample.sampler",
        compute_topk_scores=compute_topk_scores,
    )

    assert logprob.apply_logprob_gcu_patch() is True
    patched = logprob_mod.compute_topk_scores
    assert patched is not compute_topk_scores
    assert patched._vllm_fl_gcu_logprob is True
    assert patched.__defaults__ == (2,)
    assert isinstance(patched.__globals__["torch"], logprob._LogprobTorch)
    assert sampler_mod.compute_topk_scores is patched

    assert logprob.apply_logprob_gcu_patch() is False
    assert logprob_mod.compute_topk_scores is patched
