# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the residual Ascend operator implementations.

The remaining Ascend ops gaps are all pure logic once the vendor stack is
replaced by fakes:

* ``impl/gdn.py`` maps upstream GDN metadata to dispatched decode/prefill
  operators.
* ``impl/fused_moe.py`` and ``impl/grouped_moe.py`` hold the routing,
  activation and expert guards plus the torch reference paths.
* ``impl/triton_utils.py`` caches the AI/vector core counts.
* ``impl/fla/l2norm.py``, ``impl/fla/compat.py`` and ``impl/fla/chunk.py``
  cover the launch arithmetic, the state-layout bridge and the guards.

Sources are loaded standalone against fake ``vllm``/``torch_npu``/Triton
modules; the original ``sys.modules`` snapshot is restored immediately after
loading and again after every test.
"""

import builtins
import importlib.util
import logging
import sys
from contextlib import contextmanager, suppress
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_ASCEND = "vllm_fl/dispatch/backends/vendor/ascend"
_PACKAGE = "_ascend_ops_under_test"

_GDN_CALLS = []
_KV_CALLS = []
_COMPAT_CALLS = []
_L2NORM_CALLS = []
_PREPARE_CALLS = []
_MOE_CALLS = []
_FASTPATH_CALLS = []

_RELATIVE_STUBS = {}


def _stub_relative_import(name, globals=None, locals=None, fromlist=(), level=0):
    stub = _RELATIVE_STUBS.get((name, level))
    if stub is not None:
        return stub
    return builtins.__import__(name, globals, locals, fromlist, level)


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


_STUB_ROOTS = (
    "vllm",
    "vllm_fl",
    "torch_npu",
    "triton",
    "flag_gems",
    "flaggems_vllm",
    "einops",
    _PACKAGE,
)


def _restore_modules(snapshot):
    for name in [
        name
        for name in list(sys.modules)
        if name.split(".")[0] in _STUB_ROOTS and name not in snapshot
    ]:
        del sys.modules[name]
    for name, module in snapshot.items():
        if name.split(".")[0] in _STUB_ROOTS:
            sys.modules[name] = module
    for name, module in list(sys.modules.items()):
        if "." not in name or name.split(".")[0] not in _STUB_ROOTS:
            continue
        parent_name, _, child = name.rpartition(".")
        parent = sys.modules.get(parent_name)
        if parent is not None:
            with suppress(Exception):
                setattr(parent, child, module)


class _FakeTriton:
    @staticmethod
    def jit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn

    @staticmethod
    def cdiv(value, divisor):
        return -(-value // divisor)

    @staticmethod
    def next_power_of_2(value):
        result = 1
        while result < value:
            result <<= 1
        return result


class _CachedOp:
    def __init__(self, name):
        self.name = name

    def __call__(self, *args, **kwargs):
        _GDN_CALLS.append((self.name, args, kwargs))


class _BaseGDN:
    def bind_kv_cache(self, kv_cache):
        _KV_CALLS.append(("super", kv_cache))

    def get_state_shape(self):
        return self.state_shape

    def get_state_dtype(self):
        return torch.float16


class _Holder:
    def __init__(self):
        self.calls = []
        self.result = None

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def _torch_npu_stub():
    def _init_routing(routed_input, native_ids, **kwargs):
        _MOE_CALLS.append(("init_routing", routed_input, native_ids, kwargs))
        tokens, topk = native_ids.shape
        routed = routed_input.repeat_interleave(topk, dim=0)
        row_indices = torch.arange(tokens * topk)
        expert_tokens = torch.zeros(kwargs["expert_num"], dtype=torch.int32)
        return routed, row_indices, expert_tokens, None

    def _grouped_matmul(x, weight, **kwargs):
        _MOE_CALLS.append(("grouped_matmul", kwargs))
        return [x[0].new_zeros((x[0].shape[0], weight[0].shape[1]))]

    def _swiglu(gate_up, **kwargs):
        _MOE_CALLS.append(("swiglu",))
        return gate_up[..., : gate_up.shape[-1] // 2]

    def _unpermute(permuted_tokens, sorted_indices, probs):
        _MOE_CALLS.append(("unpermute",))
        return torch.ones(2, 3)

    return SimpleNamespace(
        npu_moe_init_routing_v2=_init_routing,
        npu_grouped_matmul=_grouped_matmul,
        npu_swiglu=_swiglu,
        npu_moe_token_unpermute=_unpermute,
    )


_ORIGINAL_MODULES = dict(sys.modules)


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


def _install_base_stubs():
    for root in ("vllm", "vllm_fl", "torch_npu", "einops", "flag_gems"):
        module = ModuleType(root)
        module.__path__ = []
        sys.modules[root] = module
    _install_chain_plain(
        "vllm.triton_utils",
        HAS_TRITON=False,
        triton=_FakeTriton(),
        tl=SimpleNamespace(constexpr=object()),
    )
    _install_chain_plain("vllm.forward_context", get_forward_context=lambda: None)
    _install_chain_plain(
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
        QwenGatedDeltaNetAttention=_BaseGDN,
    )
    _install_chain_plain(
        "vllm.model_executor.layers.mamba.mamba_utils",
        is_conv_state_dim_first=lambda: True,
    )
    _install_chain_plain("vllm_fl.dispatch", CachedOp=_CachedOp)
    _install_chain_plain("torch_npu", **_torch_npu_stub().__dict__)
    _install_chain_plain("einops", rearrange=lambda x, *args, **kwargs: x)
    _install_chain_plain(
        "flag_gems.runtime.backend._ascend.fla",
        chunk_gated_delta_rule_fwd=lambda **kwargs: None,
    )


def _load_source(module_name, relative_path):
    spec = importlib.util.spec_from_file_location(
        module_name, _REPOSITORY_ROOT / relative_path
    )
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {
        **vars(builtins),
        "__import__": _stub_relative_import,
    }
    spec.loader.exec_module(module)
    return module


_L2NORM_HOLDER = _Holder()
_COMPAT_HOLDER = _Holder()
_RELATIVE_STUBS[("triton_utils", 2)] = SimpleNamespace(get_vectorcore_num=lambda: 8)
_RELATIVE_STUBS[("l2norm", 1)] = SimpleNamespace(l2norm_fwd=_L2NORM_HOLDER)
_RELATIVE_STUBS[("utils", 1)] = SimpleNamespace(input_guard=lambda fn: fn)
_RELATIVE_STUBS[("chunk", 1)] = SimpleNamespace(chunk_gated_delta_rule=_COMPAT_HOLDER)

_install_base_stubs()

ascend_triton_utils = _load_source(
    f"{_PACKAGE}.triton_utils", f"{_ASCEND}/impl/triton_utils.py"
)
ascend_l2norm = _load_source(f"{_PACKAGE}.l2norm", f"{_ASCEND}/impl/fla/l2norm.py")
ascend_compat = _load_source(f"{_PACKAGE}.compat", f"{_ASCEND}/impl/fla/compat.py")
ascend_chunk = _load_source(f"{_PACKAGE}.chunk", f"{_ASCEND}/impl/fla/chunk.py")
ascend_fused_moe = _load_source(f"{_PACKAGE}.fused_moe", f"{_ASCEND}/impl/fused_moe.py")
ascend_grouped_moe = _load_source(
    f"{_PACKAGE}.grouped_moe", f"{_ASCEND}/impl/grouped_moe.py"
)
ascend_gdn = _load_source(f"{_PACKAGE}.gdn", f"{_ASCEND}/impl/gdn.py")

_restore_modules(_ORIGINAL_MODULES)
_RELATIVE_STUBS.clear()


@pytest.fixture(autouse=True)
def _restore_import_state():
    saved = dict(sys.modules)
    yield
    _restore_modules(saved)


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    monkeypatch.setattr(ascend_triton_utils, "_NUM_AICORE", -1)
    monkeypatch.setattr(ascend_triton_utils, "_NUM_VECTORCORE", -1)
    for recorder in (
        _GDN_CALLS,
        _KV_CALLS,
        _COMPAT_CALLS,
        _L2NORM_CALLS,
        _PREPARE_CALLS,
        _MOE_CALLS,
        _FASTPATH_CALLS,
    ):
        recorder.clear()
    _RELATIVE_STUBS.clear()
    yield
    _RELATIVE_STUBS.clear()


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


def _fake_npu_attrs(**overrides):
    attrs = dict(_torch_npu_stub().__dict__)
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def test_triton_utils_initializes_and_caches_core_counts(monkeypatch):
    monkeypatch.setattr(ascend_triton_utils, "_NUM_AICORE", -1)
    monkeypatch.setattr(ascend_triton_utils, "_NUM_VECTORCORE", -1)
    monkeypatch.setattr(ascend_triton_utils, "HAS_TRITON", True)
    calls = []

    def _get_device_properties(device):
        calls.append(device)
        return {"num_aicore": 24, "num_vectorcore": 48}

    triton = SimpleNamespace(
        runtime=SimpleNamespace(
            driver=SimpleNamespace(
                active=SimpleNamespace(
                    utils=SimpleNamespace(get_device_properties=_get_device_properties)
                )
            )
        )
    )
    monkeypatch.setattr(ascend_triton_utils, "triton", triton)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_device=lambda: 3),
        raising=False,
    )

    ascend_triton_utils.init_device_properties_triton()

    assert calls == [3]
    assert ascend_triton_utils.get_aicore_num() == 24
    assert ascend_triton_utils.get_vectorcore_num() == 48

    ascend_triton_utils.init_device_properties_triton()
    assert calls == [3]


def test_triton_utils_asserts_on_missing_properties(monkeypatch):
    monkeypatch.setattr(ascend_triton_utils, "_NUM_AICORE", -1)
    monkeypatch.setattr(ascend_triton_utils, "_NUM_VECTORCORE", -1)
    monkeypatch.setattr(ascend_triton_utils, "HAS_TRITON", True)
    triton = SimpleNamespace(
        runtime=SimpleNamespace(
            driver=SimpleNamespace(
                active=SimpleNamespace(
                    utils=SimpleNamespace(
                        get_device_properties=lambda device: {"num_aicore": 1}
                    )
                )
            )
        )
    )
    monkeypatch.setattr(ascend_triton_utils, "triton", triton)
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False
    )

    with pytest.raises(AssertionError, match="Failed to detect device properties"):
        ascend_triton_utils.init_device_properties_triton()


@pytest.mark.parametrize(
    ("name", "attribute"),
    [("get_aicore_num", "_NUM_AICORE"), ("get_vectorcore_num", "_NUM_VECTORCORE")],
)
def test_triton_utils_require_initialization(monkeypatch, name, attribute):
    monkeypatch.setattr(ascend_triton_utils, attribute, -1)

    with pytest.raises(AssertionError, match="not initialized"):
        getattr(ascend_triton_utils, name)()


class _LaunchRecorder:
    def __init__(self):
        self.grid = None
        self.calls = []

    def __getitem__(self, grid):
        self.grid = grid

        def _launch(*args, **kwargs):
            self.calls.append((args, kwargs))

        return _launch


def test_l2norm_launch_uses_vectorcore_grid(monkeypatch):
    recorder = _LaunchRecorder()
    monkeypatch.setattr(ascend_l2norm, "l2norm_fwd_kernel2_loop", recorder)
    monkeypatch.setattr(ascend_l2norm, "get_vectorcore_num", lambda: 8)
    x = torch.randn(4, 3, 16)

    y = ascend_l2norm.l2norm_fwd(x)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert recorder.grid == (8,)
    _, kwargs = recorder.calls[0]
    assert kwargs["X"].shape == (12, 16)
    assert kwargs["Y"].shape == (12, 16)
    assert kwargs["M"] == 12
    assert kwargs["N"] == 16
    assert kwargs["MBLOCK"] == 69
    assert kwargs["NUM_CHUNKS"] == 1


def test_l2norm_supports_output_dtype(monkeypatch):
    recorder = _LaunchRecorder()
    monkeypatch.setattr(ascend_l2norm, "l2norm_fwd_kernel2_loop", recorder)
    monkeypatch.setattr(ascend_l2norm, "get_vectorcore_num", lambda: 4)
    x = torch.randn(2, 8, dtype=torch.float32)

    y = ascend_l2norm.l2norm_fwd(x, output_dtype=torch.float64)

    assert y.dtype == torch.float64
    assert y.shape == x.shape


def test_l2norm_rejects_oversized_feature_dim(monkeypatch):
    monkeypatch.setattr(ascend_l2norm, "get_vectorcore_num", lambda: 4)
    x = torch.randn(2, 70000)

    with pytest.raises(RuntimeError, match="feature dim"):
        ascend_l2norm.l2norm_fwd(x)


def test_fla_compat_transposes_state_both_ways(monkeypatch):
    output = torch.arange(24.0).reshape(2, 3, 4)
    final_state = torch.arange(120.0).reshape(2, 3, 4, 5)  # [N, H, V, K]
    _CompatHolder = SimpleNamespace(result=(output, final_state), calls=[])

    def _backend(**kwargs):
        _CompatHolder.calls.append(kwargs)
        return _CompatHolder.result

    monkeypatch.setattr(ascend_compat, "ascend_chunk_gated_delta_rule", _backend)
    initial_state = torch.randn(2, 3, 4, 5)  # [N, H, K, V]

    out, state = ascend_compat.chunk_gated_delta_rule(
        torch.randn(1, 6, 3, 5),
        torch.randn(1, 6, 3, 5),
        torch.randn(1, 6, 3, 4),
        torch.randn(1, 6, 3),
        torch.randn(1, 6, 3),
        initial_state=initial_state,
        output_final_state=True,
    )

    passed = _CompatHolder.calls[0]
    assert passed["initial_state"].shape == (2, 3, 5, 4)
    assert passed["initial_state"].is_contiguous()
    assert out is output
    assert state.shape == (2, 3, 5, 4)
    assert state.is_contiguous()


def test_fla_compat_rewrites_output_buffer(monkeypatch):
    output = torch.arange(12.0).reshape(1, 6, 2)
    _CompatHolder = SimpleNamespace(result=(output, None), calls=[])

    def _backend(**kwargs):
        _CompatHolder.calls.append(kwargs)
        return _CompatHolder.result

    monkeypatch.setattr(ascend_compat, "ascend_chunk_gated_delta_rule", _backend)
    buffer = torch.full((32,), -1.0)

    out, state = ascend_compat.chunk_gated_delta_rule(
        torch.randn(1, 6, 2, 4),
        torch.randn(1, 6, 2, 4),
        torch.randn(1, 6, 2, 2),
        torch.randn(1, 6, 2),
        torch.randn(1, 6, 2),
        core_attn_out=buffer,
    )

    assert state is None
    assert torch.equal(out, output)
    assert torch.equal(buffer[: out.numel()], output.view(-1))


def _make_gdn_instance():
    instance = object.__new__(ascend_gdn.AscendQwenGatedDeltaNetAttention)
    instance.prefix = "layer0"
    instance.enable_packed_recurrent_decode = True
    instance.conv1d = SimpleNamespace(weight=torch.zeros(4, 1, 3), bias=torch.zeros(4))
    instance.activation = "silu"
    instance.A_log = torch.zeros(4)
    instance.dt_bias = torch.zeros(4)
    instance.num_k_heads = 8
    instance.num_v_heads = 16
    instance.tp_size = 2
    instance.head_k_dim = 4
    instance.head_v_dim = 5
    instance.state_shape = (2, 3)
    return instance


def _metadata(**overrides):
    defaults = dict(
        spec_sequence_masks=None,
        non_spec_state_indices_tensor=torch.arange(6, dtype=torch.int32),
        num_decode_tokens=0,
        num_prefills=0,
        num_actual_tokens=6,
        non_spec_query_start_loc=torch.tensor([0, 2, 4, 6]),
        num_decodes=1,
        has_initial_state=torch.ones(3, dtype=torch.bool),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _install_gdn_context(monkeypatch, meta):
    monkeypatch.setattr(
        ascend_gdn,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=None if meta is None else {"layer0": meta}
        ),
    )


def test_gdn_operator_kwargs_scales_heads_by_tp(monkeypatch):
    instance = _make_gdn_instance()

    kwargs = ascend_gdn.AscendQwenGatedDeltaNetAttention._operator_kwargs(instance)

    assert kwargs["conv_weights"].shape == (4, 3)
    assert kwargs["num_key_heads"] == 4
    assert kwargs["num_value_heads"] == 8
    assert kwargs["head_k_dim"] == 4
    assert kwargs["head_v_dim"] == 5


def test_gdn_warmup_is_a_noop():
    instance = _make_gdn_instance()
    assert (
        ascend_gdn.AscendQwenGatedDeltaNetAttention._warmup_prefill_kernels(
            instance, 1, 2, three=3
        )
        is None
    )


def test_gdn_bind_kv_cache_uses_super_for_non_dense(monkeypatch):
    instance = _make_gdn_instance()
    config = SimpleNamespace(name="non-dense")
    instance.model_config = config
    _install_chain(
        monkeypatch,
        "vllm_fl.kv_cache.ascend.hybrid",
        uses_dense_hybrid_cache=lambda model_config: False,
        dense_mamba_views=lambda *args: None,
    )

    ascend_gdn.AscendQwenGatedDeltaNetAttention.bind_kv_cache(instance, torch.zeros(4))

    assert _KV_CALLS and _KV_CALLS[0][0] == "super"
    assert torch.equal(_KV_CALLS[0][1], torch.zeros(4))


def test_gdn_bind_kv_cache_builds_dense_views(monkeypatch):
    instance = _make_gdn_instance()
    instance.model_config = object()
    calls = []
    _install_chain(
        monkeypatch,
        "vllm_fl.kv_cache.ascend.hybrid",
        uses_dense_hybrid_cache=lambda model_config: True,
        dense_mamba_views=lambda *args: calls.append(args) or ("view-a", "view-b"),
    )

    ascend_gdn.AscendQwenGatedDeltaNetAttention.bind_kv_cache(
        instance, torch.zeros(2, 3)
    )

    assert instance.kv_cache == ("view-a", "view-b")
    assert calls[0][1:] == ((2, 3), torch.float16, 2)


def test_gdn_forward_core_returns_without_metadata(monkeypatch):
    instance = _make_gdn_instance()
    _install_gdn_context(monkeypatch, None)
    monkeypatch.setattr(ascend_gdn, "_gdn_decode", _CachedOp("gdn_decode"))

    assert (
        ascend_gdn.AscendQwenGatedDeltaNetAttention._forward_core(
            instance,
            torch.zeros(2, 4),
            torch.zeros(2, 1),
            torch.zeros(2, 1),
            torch.zeros(2, 5),
        )
        is None
    )
    assert _GDN_CALLS == []


def test_gdn_forward_core_rejects_speculative_masks(monkeypatch):
    instance = _make_gdn_instance()
    _install_gdn_context(monkeypatch, _metadata(spec_sequence_masks=torch.ones(1)))

    with pytest.raises(NotImplementedError, match="speculative decoding"):
        ascend_gdn.AscendQwenGatedDeltaNetAttention._forward_core(
            instance,
            torch.zeros(2, 4),
            torch.zeros(2, 1),
            torch.zeros(2, 1),
            torch.zeros(2, 5),
        )


def test_gdn_forward_core_decode_only_transposes_conv_state(monkeypatch):
    instance = _make_gdn_instance()
    conv_state = torch.zeros(7, 3)
    ssm_state = torch.zeros(8, 2)
    instance.kv_cache = (conv_state, ssm_state)
    _install_gdn_context(
        monkeypatch,
        _metadata(num_prefills=0, num_decode_tokens=2, num_actual_tokens=2),
    )
    monkeypatch.setattr(ascend_gdn, "is_conv_state_dim_first", lambda: False)
    decode = _CachedOp("gdn_decode")
    monkeypatch.setattr(ascend_gdn, "_gdn_decode", decode)

    ascend_gdn.AscendQwenGatedDeltaNetAttention._forward_core(
        instance,
        torch.zeros(6, 4),
        torch.zeros(6, 1),
        torch.zeros(6, 1),
        torch.zeros(6, 5),
    )

    name, args, kwargs = _GDN_CALLS[0]
    assert name == "gdn_decode"
    assert args[4].shape == (3, 7)
    assert kwargs["packed_beta"] is True
    assert args[0].shape == (2, 4)


def test_gdn_forward_core_mixed_batch_skips_empty_prefills(monkeypatch):
    instance = _make_gdn_instance()
    instance.kv_cache = (torch.zeros(2, 3), torch.zeros(10, 2))
    _install_gdn_context(
        monkeypatch,
        _metadata(
            num_prefills=1,
            num_decode_tokens=2,
            num_decodes=1,
            non_spec_state_indices_tensor=torch.tensor([5, -1, 7], dtype=torch.int32),
            non_spec_query_start_loc=torch.tensor([0, 2, 4, 6]),
            has_initial_state=torch.tensor([True, False, True]),
        ),
    )
    monkeypatch.setattr(ascend_gdn, "is_conv_state_dim_first", lambda: True)
    decode = _CachedOp("gdn_decode")
    prefill = _CachedOp("gdn_prefill")
    monkeypatch.setattr(ascend_gdn, "_gdn_decode", decode)
    monkeypatch.setattr(ascend_gdn, "_gdn_prefill", prefill)

    ascend_gdn.AscendQwenGatedDeltaNetAttention._forward_core(
        instance,
        torch.zeros(6, 4),
        torch.zeros(6, 1),
        torch.zeros(6, 1),
        torch.zeros(6, 5),
    )

    names = [call[0] for call in _GDN_CALLS]
    assert names == ["gdn_decode", "gdn_prefill"]
    _, decode_args, decode_kwargs = _GDN_CALLS[0]
    assert decode_args[0].shape == (2, 4)
    assert decode_kwargs["packed_beta"] is False
    _, prefill_args, _ = _GDN_CALLS[1]
    assert prefill_args[0].shape == (2, 4)
    assert torch.equal(prefill_args[3], torch.tensor([7], dtype=torch.int32))


def test_fused_topk_softmax_matches_reference_and_renormalizes():
    gating = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])

    weights, ids, token_indices = ascend_fused_moe.fused_topk(
        gating,
        2,
        True,
        torch.int64,
        "softmax",
        None,
    )

    expected = torch.softmax(gating, dim=-1).topk(2, dim=-1)
    assert torch.allclose(
        weights, expected.values / expected.values.sum(-1, keepdim=True)
    )
    assert torch.equal(ids, expected.indices.to(torch.int64))
    assert ids.dtype == torch.int64
    assert torch.equal(
        token_indices,
        torch.tensor([[0, 2], [1, 3]], dtype=torch.int32),
    )


def test_fused_topk_sigmoid_and_padding_mask():
    gating = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])

    weights, ids, _ = ascend_fused_moe.fused_topk(
        gating,
        2,
        False,
        None,
        "sigmoid",
        torch.tensor([1, 0], dtype=torch.bool),
    )

    assert ids.dtype == torch.int32
    assert torch.equal(ids[0], torch.tensor([-1, -1], dtype=torch.int32))
    assert torch.equal(weights[0], torch.zeros(2))
    assert ids[1].min() >= 0


def test_fused_topk_rejects_unknown_scoring():
    with pytest.raises(ValueError, match="Unsupported scoring function"):
        ascend_fused_moe.fused_topk(torch.zeros(1, 3), 1, False, None, "nope", None)


def test_topk_softmax_writes_into_provided_tensors():
    topk_weights = torch.zeros(2, 2)
    topk_ids = torch.zeros(2, 2, dtype=torch.int32)
    token_indices = torch.zeros(2, 2, dtype=torch.int64)
    gating = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 0.0]])

    out_weights, out_ids = ascend_fused_moe.topk_softmax(
        topk_weights, topk_ids, token_indices, gating, True
    )

    assert out_weights is topk_weights
    assert out_ids is topk_ids
    assert torch.allclose(topk_weights.sum(-1), torch.ones(2))
    assert torch.equal(
        topk_ids,
        torch.softmax(gating, dim=-1).topk(2, dim=-1).indices.to(torch.int32),
    )


def test_prepare_native_routes_masks_invalid_and_nan_rows():
    hidden = torch.tensor([[float("nan"), float("nan")], [1.0, 2.0]])
    topk_ids = torch.tensor([[-1, -2], [1, 5]], dtype=torch.int32)
    weights = torch.tensor([[0.4, 0.6], [0.7, 0.3]])

    new_hidden, new_ids, new_weights = ascend_fused_moe._prepare_native_routes(
        hidden, topk_ids, weights, 4
    )

    assert torch.equal(new_hidden[0], torch.zeros(2))
    assert torch.equal(new_hidden[1], hidden[1])
    assert new_ids.dtype == torch.int32
    assert torch.equal(new_ids, torch.tensor([[0, 0], [1, 0]], dtype=torch.int32))
    assert torch.allclose(new_weights, torch.tensor([[0.0, 0.0], [0.7, 0.0]]))


@pytest.mark.parametrize(
    "overrides",
    [
        {"expert_map": torch.tensor([0, 1])},
        {"global_num_experts": 8},
        {"apply_router_weight_on_input": True},
        {"activation": "swiglu"},
    ],
)
def test_torch_fused_experts_impl_guards(overrides):
    kwargs = dict(
        hidden_states=torch.zeros(2, 3),
        w1=torch.zeros(2, 4, 3),
        w2=torch.zeros(2, 3, 2),
        topk_weights=torch.zeros(2, 1),
        topk_ids=torch.zeros(2, 1, dtype=torch.int32),
    )
    kwargs.update(overrides)

    with pytest.raises(NotImplementedError):
        ascend_fused_moe._torch_fused_experts_impl(**kwargs)


def test_torch_fused_experts_impl_empty_tokens(monkeypatch):
    monkeypatch.setattr(ascend_fused_moe, "torch_npu", _fake_npu_attrs())
    hidden = torch.zeros(0, 3)

    result = ascend_fused_moe._torch_fused_experts_impl(
        hidden,
        torch.zeros(2, 4, 3),
        torch.zeros(2, 3, 2),
        torch.zeros(0, 2),
        torch.zeros(0, 2, dtype=torch.int32),
    )
    assert result.shape == (0, 3)
    assert result is not hidden

    inplace = ascend_fused_moe._torch_fused_experts_impl(
        hidden,
        torch.zeros(2, 4, 3),
        torch.zeros(2, 3, 2),
        torch.zeros(0, 2),
        torch.zeros(0, 2, dtype=torch.int32),
        inplace=True,
    )
    assert inplace is hidden


@pytest.mark.parametrize("activation", ["silu", "gelu", "silu_no_mul"])
def test_torch_fused_experts_impl_runs_activation_path(monkeypatch, activation):
    npu = _fake_npu_attrs()
    monkeypatch.setattr(ascend_fused_moe, "torch_npu", npu)
    monkeypatch.setattr(
        ascend_fused_moe,
        "_prepare_native_routes",
        lambda hidden, ids, weights, num_experts: (hidden, ids, weights),
    )
    hidden = torch.zeros(2, 3)
    result = ascend_fused_moe._torch_fused_experts_impl(
        hidden,
        torch.zeros(2, 4, 3),
        torch.zeros(2, 3, 2),
        torch.ones(2, 2),
        torch.zeros(2, 2, dtype=torch.int32),
        activation=activation,
    )

    assert result.shape == (2, 3)
    names = [call[0] for call in _MOE_CALLS]
    assert "grouped_matmul" in names
    if activation == "silu":
        assert "swiglu" in names
    else:
        assert "swiglu" not in names


def test_torch_fused_experts_impl_inplace_copies_result(monkeypatch):
    monkeypatch.setattr(ascend_fused_moe, "torch_npu", _fake_npu_attrs())
    monkeypatch.setattr(
        ascend_fused_moe,
        "_prepare_native_routes",
        lambda hidden, ids, weights, num_experts: (hidden, ids, weights),
    )
    hidden = torch.zeros(2, 3)

    result = ascend_fused_moe._torch_fused_experts_impl(
        hidden,
        torch.zeros(2, 4, 3),
        torch.zeros(2, 3, 2),
        torch.ones(2, 2),
        torch.zeros(2, 2, dtype=torch.int32),
        inplace=True,
    )

    assert result is hidden
    assert torch.equal(hidden, torch.ones(2, 3))


def test_fused_experts_impl_rejects_quantization_and_biases():
    kwargs = dict(
        hidden_states=torch.zeros(2, 3),
        w1=torch.zeros(2, 4, 3),
        w2=torch.zeros(2, 3, 2),
        topk_weights=torch.zeros(2, 1),
        topk_ids=torch.zeros(2, 1, dtype=torch.int32),
    )

    with pytest.raises(NotImplementedError, match="unquantized"):
        ascend_fused_moe.fused_experts_impl(**kwargs, use_fp8_w8a8=True)
    with pytest.raises(NotImplementedError, match="unquantized"):
        ascend_fused_moe.fused_experts_impl(**kwargs, w1_bias=torch.zeros(2))


def test_fused_experts_impl_shape_asserts():
    kwargs = dict(
        hidden_states=torch.zeros(2, 3),
        w1=torch.zeros(2, 4, 3),
        w2=torch.zeros(2, 3, 2),
        topk_weights=torch.zeros(2, 1),
        topk_ids=torch.zeros(2, 1, dtype=torch.int32),
    )
    broken = dict(kwargs, hidden_states=torch.zeros(2, 5))

    with pytest.raises(AssertionError, match="Hidden size mismatch"):
        ascend_fused_moe.fused_experts_impl(**broken)
    with pytest.raises(AssertionError, match="topk shape mismatch"):
        ascend_fused_moe.fused_experts_impl(
            **dict(kwargs, topk_weights=torch.zeros(2, 2))
        )


def test_grouped_experts_fast_path_delegates(monkeypatch):
    recorder = SimpleNamespace(calls=[])

    def _fake_impl(*args, **kwargs):
        recorder.calls.append((args, kwargs))
        return "fast"

    _RELATIVE_STUBS[("fused_moe", 1)] = SimpleNamespace(
        _torch_fused_experts_impl=_fake_impl
    )

    result = ascend_grouped_moe.grouped_experts(
        torch.zeros(2, 3),
        torch.zeros(2, 4, 3),
        torch.zeros(2, 3, 2),
        torch.ones(2, 2),
        torch.zeros(2, 2, dtype=torch.int32),
        activation="silu",
        expert_map=None,
        apply_router_weight_on_input=False,
    )

    assert result == "fast"
    assert recorder.calls[0][1]["activation"] == "silu"


@pytest.mark.parametrize(
    ("activation", "clamp_limit", "message"),
    [
        ("bad", None, "activation"),
        ("gelu", 1.0, "clamp requires silu"),
    ],
)
def test_grouped_experts_guards(activation, clamp_limit, message):
    with pytest.raises(NotImplementedError, match=message):
        ascend_grouped_moe.grouped_experts(
            torch.zeros(2, 3),
            torch.zeros(2, 4, 3),
            torch.zeros(2, 3, 2),
            torch.ones(2, 2),
            torch.zeros(2, 2, dtype=torch.int32),
            activation=activation,
            expert_map=None,
            apply_router_weight_on_input=False,
            clamp_limit=clamp_limit,
        )


def test_grouped_experts_empty_tokens():
    result = ascend_grouped_moe.grouped_experts(
        torch.zeros(0, 3),
        torch.zeros(2, 4, 3),
        torch.zeros(2, 3, 2),
        torch.zeros(0, 2),
        torch.zeros(0, 2, dtype=torch.int32),
        activation="silu",
        expert_map=None,
        apply_router_weight_on_input=False,
    )

    assert result.shape == (0, 3)


def test_grouped_experts_all_nonlocal_routes_return_zeros():
    result = ascend_grouped_moe.grouped_experts(
        torch.ones(2, 3),
        torch.zeros(2, 4, 3),
        torch.zeros(2, 3, 2),
        torch.ones(2, 2),
        torch.zeros(2, 2, dtype=torch.int32),
        activation="silu",
        expert_map=torch.tensor([-1, -1]),
        apply_router_weight_on_input=False,
    )

    assert result.shape == (2, 3)
    assert torch.equal(result, torch.zeros(2, 3))


def _chunk_inputs(dtype=torch.bfloat16, batch=1, tokens=8):
    q = torch.zeros(batch, tokens, 4, 16, dtype=dtype)
    k = torch.zeros(batch, tokens, 4, 16, dtype=dtype)
    v = torch.zeros(batch, tokens, 4, 16, dtype=dtype)
    g = torch.zeros(batch, tokens, 4, dtype=dtype)
    beta = torch.zeros(batch, tokens, 4, dtype=dtype)
    return q, k, v, g, beta


def test_chunk_rejects_float32_and_bad_beta_shape():
    q, k, v, g, beta = _chunk_inputs(dtype=torch.float32)
    with pytest.raises(AssertionError):
        ascend_chunk.chunk_gated_delta_rule(q, k, v, g, beta)

    q, k, v, g, beta = _chunk_inputs()
    with pytest.raises(AssertionError, match="beta must be of shape"):
        ascend_chunk.chunk_gated_delta_rule(q, k, v, g, beta[..., 0])


def test_chunk_rejects_head_first():
    q, k, v, g, beta = _chunk_inputs()
    # The vendor code constructs DeprecationWarning with ``stacklevel``;
    # recent CPython rejects that keyword, so accept either failure shape
    # while still pinning the head-first rejection branch.
    with pytest.raises((DeprecationWarning, TypeError)):
        ascend_chunk.chunk_gated_delta_rule(q, k, v, g, beta, head_first=True)


def test_chunk_validates_cu_seqlens_batch_and_state_count():
    q, k, v, g, beta = _chunk_inputs(batch=2)
    cu_seqlens = torch.tensor([0, 4, 8, 12, 16])

    with pytest.raises(ValueError, match="batch size is expected to be 1"):
        ascend_chunk.chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu_seqlens)

    q, k, v, g, beta = _chunk_inputs(batch=1)
    with pytest.raises(ValueError, match="number of initial states"):
        ascend_chunk.chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            cu_seqlens=torch.tensor([0, 8]),
            initial_state=torch.zeros(2, 4, 16, 16),
        )


def test_chunk_defaults_scale_and_forwards_to_apply(monkeypatch):
    q, k, v, g, beta = _chunk_inputs()
    captured = {}

    def _apply(*args):
        captured["args"] = args
        return "out", "state"

    monkeypatch.setattr(ascend_chunk.ChunkGatedDeltaRuleFunction, "apply", _apply)

    out, state = ascend_chunk.chunk_gated_delta_rule(q, k, v, g, beta)

    assert (out, state) == ("out", "state")
    assert captured["args"][5] == pytest.approx(16**-0.5)
    assert captured["args"][6] is None
    assert captured["args"][7] is False
    assert captured["args"][8] is None


def test_chunk_warns_when_heads_exceed_sequence_length(monkeypatch):
    q, k, v, g, beta = _chunk_inputs(tokens=2)
    monkeypatch.setattr(
        ascend_chunk.ChunkGatedDeltaRuleFunction,
        "apply",
        lambda *args: ("out", None),
    )
    # Heads (4) exceed the sequence length (2), which triggers the warning.
    with pytest.warns(UserWarning, match="format mismatch"):
        out, _ = ascend_chunk.chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state=None,
        )
    assert out == "out"
