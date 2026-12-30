# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the Ascend FLA/Triton infrastructure seams.

The real files import ``vllm.triton_utils``, ``triton``, ``einops`` and a
FlagGems Ascend kernel. Those runtimes are absent on a CPU runner, so every
source file is loaded with a private ``__import__`` that answers the imports
from in-memory stand-ins. The kernel launches are captured by a fake JIT
wrapper instead of being compiled.
"""

import ast
import builtins
import contextlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_IMPL = _REPO_ROOT / "vllm_fl/dispatch/backends/vendor/ascend/impl"
_FLA = _IMPL / "fla"


class _Kernel:
    """JIT stand-in that records the grid and launch keywords."""

    def __init__(self, fn=None):
        self.fn = fn
        self.launches = []

    def __call__(self, *args, **kwargs):
        self.launches.append((args, kwargs))

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.launches.append((grid, kwargs))

        return launch


class _Triton:
    @staticmethod
    def jit(fn=None):
        if fn is None:
            return lambda inner: _Kernel(inner)
        return _Kernel(fn)

    @staticmethod
    def cdiv(a, b):
        return -(-a // b)

    @staticmethod
    def next_power_of_2(value):
        return 1 << (value - 1).bit_length()


_TRITON = _Triton()
_TL = SimpleNamespace(constexpr=object())
_REAL_IMPORT = builtins.__import__
_ACTIVE_MAP = {}


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    stub = _ACTIVE_MAP.get((name, level))
    if stub is not None:
        return stub
    return _REAL_IMPORT(name, globals, locals, fromlist, level)


def _load(path, module_name, mapping):
    previous = dict(_ACTIVE_MAP)
    _ACTIVE_MAP.clear()
    _ACTIVE_MAP.update(mapping)
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {**vars(builtins), "__import__": _import}
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[module_name]
        _ACTIVE_MAP.clear()
        _ACTIVE_MAP.update(previous)
    return module


_L2NORM_STUB = ModuleType("l2norm")
_L2NORM_STUB.l2norm_fwd = lambda value: value
_UTILS_STUB = ModuleType("utils")
_UTILS_STUB.input_guard = lambda fn: fn
_EINOPS = ModuleType("einops")
_EINOPS.rearrange = lambda tensor, pattern, **kwargs: tensor
_FLAG_GEMS = ModuleType("flag_gems.runtime.backend._ascend.fla")
_FLAG_GEMS.chunk_gated_delta_rule_fwd = lambda **kwargs: kwargs
_CHUNK_STUB = ModuleType("chunk")
_CHUNK_STUB.chunk_gated_delta_rule = lambda **kwargs: kwargs

_LOADED = False


def _load_under_test():
    """Load the sources under test once, at test time (never at collection).

    The ``tl`` stand-in must expose ``constexpr``: the Ascend FLA kernels
    annotate launch arguments with ``tl.constexpr``, which eager-annotation
    Pythons (<3.14) evaluate while the module under test is executed.
    """
    global _LOADED, triton_utils, l2norm, chunk, compat, fla_utils
    if _LOADED:
        return
    vllm_triton_utils = ModuleType("vllm.triton_utils")
    vllm_triton_utils.HAS_TRITON = True
    vllm_triton_utils.triton = _TRITON
    vllm_triton_utils.tl = _TL
    triton_utils = _load(
        _IMPL / "triton_utils.py",
        "_ascend_triton_utils_under_test",
        {("vllm.triton_utils", 0): vllm_triton_utils},
    )
    l2norm = _load(
        _FLA / "l2norm.py",
        "_ascend_l2norm_under_test",
        {
            ("vllm.triton_utils", 0): vllm_triton_utils,
            ("triton_utils", 2): triton_utils,
        },
    )
    chunk = _load(
        _FLA / "chunk.py",
        "_ascend_chunk_under_test",
        {
            ("einops", 0): _EINOPS,
            ("l2norm", 1): _L2NORM_STUB,
            ("utils", 1): _UTILS_STUB,
            ("flag_gems.runtime.backend._ascend.fla", 0): _FLAG_GEMS,
        },
    )
    compat = _load(
        _FLA / "compat.py",
        "_ascend_fla_compat_under_test",
        {("chunk", 1): _CHUNK_STUB},
    )
    fla_utils = _load(
        _FLA / "utils.py",
        "_ascend_fla_utils_under_test",
        {("vllm.triton_utils", 0): vllm_triton_utils},
    )
    _LOADED = True


@pytest.fixture(autouse=True)
def _reset_triton_globals(monkeypatch):
    _load_under_test()
    monkeypatch.setattr(triton_utils, "_NUM_AICORE", -1)
    monkeypatch.setattr(triton_utils, "_NUM_VECTORCORE", -1)
    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    monkeypatch.setattr(l2norm, "get_vectorcore_num", lambda: 4)
    yield
    sys.modules.pop("_ascend_triton_utils_under_test", None)
    sys.modules.pop("_ascend_l2norm_under_test", None)
    sys.modules.pop("_ascend_chunk_under_test", None)
    sys.modules.pop("_ascend_fla_compat_under_test", None)
    sys.modules.pop("_ascend_fla_utils_under_test", None)


def _device_properties(values, calls=None):
    def get_device_properties(device):
        if calls is not None:
            calls.append(device)
        return values

    return SimpleNamespace(
        runtime=SimpleNamespace(
            driver=SimpleNamespace(
                active=SimpleNamespace(
                    utils=SimpleNamespace(get_device_properties=get_device_properties)
                )
            )
        )
    )


def test_init_device_properties_reads_core_counts(monkeypatch):
    calls = []
    monkeypatch.setattr(
        triton_utils,
        "triton",
        _device_properties({"num_aicore": 24, "num_vectorcore": 48}, calls),
    )
    monkeypatch.setattr(
        triton_utils,
        "torch",
        SimpleNamespace(npu=SimpleNamespace(current_device=lambda: 3)),
    )

    triton_utils.init_device_properties_triton()

    assert triton_utils._NUM_AICORE == 24
    assert triton_utils._NUM_VECTORCORE == 48
    assert calls == [3]


def test_init_device_properties_asserts_on_missing_keys(monkeypatch):
    monkeypatch.setattr(triton_utils, "triton", _device_properties({}))
    monkeypatch.setattr(
        triton_utils,
        "torch",
        SimpleNamespace(npu=SimpleNamespace(current_device=lambda: 0)),
    )

    with pytest.raises(AssertionError, match="Failed to detect device"):
        triton_utils.init_device_properties_triton()


def test_init_device_properties_is_idempotent(monkeypatch):
    monkeypatch.setattr(triton_utils, "_NUM_AICORE", 8)
    monkeypatch.setattr(triton_utils, "_NUM_VECTORCORE", 16)
    monkeypatch.setattr(
        triton_utils,
        "triton",
        _device_properties({}, None),
    )

    def unavailable(*args, **kwargs):
        raise AssertionError("device properties must not be probed twice")

    monkeypatch.setattr(
        triton_utils.triton.runtime.driver.active.utils,
        "get_device_properties",
        unavailable,
    )
    triton_utils.init_device_properties_triton()

    assert (triton_utils._NUM_AICORE, triton_utils._NUM_VECTORCORE) == (8, 16)


def test_init_device_properties_skips_without_triton(monkeypatch):
    monkeypatch.setattr(triton_utils, "HAS_TRITON", False)
    monkeypatch.setattr(
        triton_utils,
        "triton",
        _device_properties({}, None),
    )

    triton_utils.init_device_properties_triton()

    assert triton_utils._NUM_AICORE == -1
    assert triton_utils._NUM_VECTORCORE == -1


def test_core_count_getters_require_initialization():
    with pytest.raises(AssertionError, match="not initialized"):
        triton_utils.get_aicore_num()
    with pytest.raises(AssertionError, match="not initialized"):
        triton_utils.get_vectorcore_num()


def test_core_count_getters_return_initialized_values(monkeypatch):
    monkeypatch.setattr(triton_utils, "_NUM_AICORE", 24)
    monkeypatch.setattr(triton_utils, "_NUM_VECTORCORE", 48)

    assert triton_utils.get_aicore_num() == 24
    assert triton_utils.get_vectorcore_num() == 48


def test_l2norm_rejects_features_above_64kb():
    value = torch.zeros(2, 20000, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="64KB"):
        l2norm.l2norm_fwd(value)


def test_l2norm_allocates_requested_output_dtype_and_launches_grid():
    l2norm.l2norm_fwd_kernel2_loop = _Kernel()
    value = torch.randn(6, 8, dtype=torch.float32)

    result = l2norm.l2norm_fwd(value, eps=1e-5, output_dtype=torch.float16)

    assert result.dtype == torch.float16
    assert result.shape == value.shape
    grid, kwargs = l2norm.l2norm_fwd_kernel2_loop.launches[0]
    assert grid == (4,)
    assert kwargs["M"] == 6
    assert kwargs["N"] == 8
    assert kwargs["MBLOCK"] == 69
    assert kwargs["NUM_CHUNKS"] == 1
    assert kwargs["eps"] == 1e-5


def test_l2norm_preserves_original_multidimensional_shape():
    l2norm.l2norm_fwd_kernel2_loop = _Kernel()
    value = torch.randn(2, 3, 4)

    result = l2norm.l2norm_fwd(value)

    assert result.shape == (2, 3, 4)
    assert result.dtype == value.dtype
    _, kwargs = l2norm.l2norm_fwd_kernel2_loop.launches[0]
    assert kwargs["M"] == 6


def _chunk_inputs(dtype=torch.bfloat16, scale=None):
    q = torch.randn(1, 4, 2, 8, dtype=dtype)
    k = torch.randn(1, 4, 2, 8, dtype=dtype)
    v = torch.randn(1, 4, 2, 8, dtype=dtype)
    g = torch.randn(1, 4, 2)
    beta = torch.randn(1, 4, 2)
    return q, k, v, g, beta, scale


def test_chunk_gated_delta_rule_rejects_mixed_dtypes():
    q, k, v, g, beta, scale = _chunk_inputs()
    k = k.float()

    with pytest.raises(AssertionError):
        chunk.chunk_gated_delta_rule(q, k, v, g, beta, scale)


def test_chunk_gated_delta_rule_rejects_float32():
    q, k, v, g, beta, scale = _chunk_inputs(dtype=torch.float32)

    with pytest.raises(AssertionError, match="does not support float32"):
        chunk.chunk_gated_delta_rule(q, k, v, g, beta, scale)


def test_chunk_gated_delta_rule_requires_three_dim_beta():
    q, k, v, g, _, scale = _chunk_inputs()
    beta = torch.randn(1, 4, 2, 1)

    with pytest.raises(AssertionError, match="beta must be"):
        chunk.chunk_gated_delta_rule(q, k, v, g, beta, scale)


def test_chunk_gated_delta_rule_rejects_head_first():
    q, k, v, g, beta, scale = _chunk_inputs()

    # The source raises ``DeprecationWarning(msg, stacklevel=2)``; the warning
    # class does not accept keyword arguments, so the exception is a TypeError.
    with pytest.raises(TypeError, match="keyword arguments"):
        chunk.chunk_gated_delta_rule(q, k, v, g, beta, scale, head_first=True)


def test_chunk_gated_delta_rule_validates_cu_seqlens_batch():
    q, k, v, g, beta, scale = _chunk_inputs()
    q = q.repeat(2, 1, 1, 1)
    k = k.repeat(2, 1, 1, 1)
    v = v.repeat(2, 1, 1, 1)
    g = g.repeat(2, 1, 1)
    beta = beta.repeat(2, 1, 1)
    cu_seqlens = torch.tensor([0, 4], dtype=torch.int32)

    with pytest.raises(ValueError, match="batch size is expected to be 1"):
        chunk.chunk_gated_delta_rule(q, k, v, g, beta, scale, cu_seqlens=cu_seqlens)


def test_chunk_gated_delta_rule_validates_initial_state_count():
    q, k, v, g, beta, scale = _chunk_inputs()
    cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.int32)
    initial_state = torch.randn(1, 2, 8, 8)

    with pytest.raises(ValueError, match="number of initial states"):
        chunk.chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
        )


def test_chunk_gated_delta_rule_defaults_scale_and_warns_on_layout(monkeypatch):
    recorded = []

    def apply(*args):
        recorded.append(args)
        return "output", "final-state"

    monkeypatch.setattr(chunk.ChunkGatedDeltaRuleFunction, "apply", apply)
    # seq_len < num_heads triggers the layout warning.
    q = torch.randn(1, 2, 4, 8, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 4, 8, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 4, 8, dtype=torch.bfloat16)
    g = torch.randn(1, 2, 4)
    beta = torch.randn(1, 2, 4)

    with pytest.warns(UserWarning, match="potential format mismatch"):
        output, state = chunk.chunk_gated_delta_rule(q, k, v, g, beta)

    assert (output, state) == ("output", "final-state")
    assert recorded[0][5] == 8**-0.5


def test_chunk_gated_delta_rule_function_l2normalizes_and_casts(monkeypatch):
    calls = []
    monkeypatch.setattr(chunk, "l2norm_fwd", lambda value: calls.append(value) or value)
    monkeypatch.setattr(
        chunk,
        "chunk_gated_delta_rule_fwd",
        lambda **kwargs: (
            kwargs["g"],
            kwargs["q"].float(),
            "A",
            "final",
            "w",
            "h",
            "v-new",
        ),
    )
    q, k, v, g, beta, scale = _chunk_inputs()
    ctx = SimpleNamespace()

    output, final_state = chunk.ChunkGatedDeltaRuleFunction.forward(
        ctx, q, k, v, g, beta, scale, None, False, None, True
    )

    assert len(calls) == 2
    assert output.dtype == q.dtype
    assert final_state == "final"
    assert ctx.scale == scale
    assert ctx.use_qk_l2norm_in_kernel is True


def test_compat_transposes_state_round_trip():
    captured = {}

    def bridge(**kwargs):
        captured.update(kwargs)
        return torch.zeros(1, 4, 2, 8), torch.ones(2, 8, 8)

    _CHUNK_STUB.chunk_gated_delta_rule = bridge
    initial_state = torch.randn(2, 8, 8)
    q, k, v, g, beta, _ = _chunk_inputs()
    # compat imports the bridge function object at module load.
    compat.ascend_chunk_gated_delta_rule = bridge

    output, final_state = compat.chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        initial_state=initial_state,
        chunk_indices=torch.zeros(0, 2),
        chunk_offsets=torch.zeros(0),
    )

    assert captured["initial_state"].shape == (2, 8, 8)
    torch.testing.assert_close(
        captured["initial_state"], initial_state.transpose(-1, -2).contiguous()
    )
    assert "chunk_indices" not in captured
    assert "chunk_offsets" not in captured
    assert output.shape == (1, 4, 2, 8)
    assert final_state.shape == (2, 8, 8)
    torch.testing.assert_close(final_state, torch.ones(2, 8, 8).transpose(-1, -2))


def test_compat_keeps_none_state_and_output_buffer_contract():
    captured = {}

    def bridge(**kwargs):
        captured.update(kwargs)
        return torch.arange(8, dtype=torch.float32).view(1, 2, 2, 2), None

    compat.ascend_chunk_gated_delta_rule = bridge
    q, k, v, g, beta, _ = _chunk_inputs()
    buffer = torch.full((16,), -1.0)

    output, final_state = compat.chunk_gated_delta_rule(
        q, k, v, g, beta, core_attn_out=buffer
    )

    assert captured["initial_state"] is None
    assert final_state is None
    assert output.data_ptr() == buffer.data_ptr()
    torch.testing.assert_close(buffer[:8], torch.arange(8, dtype=torch.float32))
    assert torch.all(buffer[8:] == -1)


def test_fla_package_exports_only_the_bridged_chunk_rule():
    tree = ast.parse((_FLA / "__init__.py").read_text(encoding="utf-8"))
    imports = {
        node.names[0].asname: node.names[0].name
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
    }
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)]

    assert imports == {"chunk_gated_delta_rule_npu": "chunk_gated_delta_rule"}
    assert ast.literal_eval(assignments[-1].value) == ["chunk_gated_delta_rule_npu"]


def test_fla_input_guard_makes_all_tensor_inputs_contiguous(monkeypatch):
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(device=lambda index: contextlib.nullcontext()),
        raising=False,
    )
    received = []

    @fla_utils.input_guard
    def operation(*args, **kwargs):
        received.append((args, kwargs))
        return "guarded"

    base = torch.arange(24, dtype=torch.float32).view(6, 4)
    columns = base.t()
    assert not columns.is_contiguous()

    result = operation(columns, extra=columns)

    assert result == "guarded"
    args, kwargs = received[0]
    assert args[0].is_contiguous()
    assert kwargs["extra"].is_contiguous()
    torch.testing.assert_close(args[0], columns)


def test_fla_input_guard_handles_tensorless_calls(monkeypatch):
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(device=lambda index: contextlib.nullcontext()),
        raising=False,
    )
    received = []

    @fla_utils.input_guard
    def operation(value, flag=True):
        received.append((value, flag))
        return "plain"

    assert operation(3, flag=False) == "plain"
    assert received == [(3, False)]
