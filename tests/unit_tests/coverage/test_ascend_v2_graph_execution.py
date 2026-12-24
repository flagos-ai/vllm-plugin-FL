# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU execution branches of the Ascend V2 graph manager.

The existing ``test_ascend_v2_graph`` covers the capture/replay skeleton with
a stubbed upstream manager. This file drives the branches those tests leave
untouched: persistent output storage for every pipeline rank, the piecewise
rejection, duplicate-graph detection, descriptor truncation and the optional
capture-memory sampler. The source is sliced with ``ast`` and executed against
tiny stand-ins for the upstream vLLM manager and NPU runtime.
"""

import ast
import logging
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = (
    _REPO_ROOT / "vllm_fl/dispatch/backends/vendor/ascend/worker/ascend_v2_graph.py"
)


class _Mode(Enum):
    NONE = 0
    FULL = 1
    FULL_DECODE_ONLY = 2
    PIECEWISE = 3

    def has_piecewise_cudagraphs(self):
        return self == self.PIECEWISE


@dataclass(frozen=True)
class _CacheDescriptor:
    num_tokens: int
    num_reqs: int = 1
    cg_mode: _Mode = _Mode.FULL
    num_active_loras: int = 0
    num_ubatches: int = 1
    max_query_len: int | None = None
    uniform_token_count: int = 1


@dataclass(frozen=True)
class _BatchDescriptor:
    num_tokens: int
    has_lora: bool = False
    num_active_loras: int = 0


class _IntermediateTensors:
    def __init__(self, tensors):
        self.tensors = tensors

    def __getitem__(self, index):
        return self.tensors[index]

    @classmethod
    def empty_like(cls, other):
        return cls(
            {name: torch.empty_like(value) for name, value in other.tensors.items()}
        )


class _UpstreamManager:
    def __init__(self, config, device, mode, *args, **kwargs):
        self.vllm_config = config
        self.device = device
        self.cudagraph_mode = mode
        self.max_num_reqs = 4
        self.is_first_pp_rank = self.is_last_pp_rank = True
        self.dp_size = 1
        self.use_breakable_cg = False
        self.graphs = {}
        self.pool = (7, 8)
        self._capture_descs = {_Mode.FULL: config.descriptors}
        self._max_full_descs_to_capture = None
        self._capture_mem_samples = None
        self._graphs_captured = False
        self.hidden_states = None
        self.aux_hidden_states = []
        self.intermediate_tensors = None

    def run_fullgraph(self, descriptor):
        self.graphs[descriptor].replay()
        return self.hidden_states[: descriptor.num_tokens]

    def release_graphs(self):
        self.graphs.clear()
        self._graphs_captured = False


class _Stream:
    def __init__(self, device=None):
        self.waited = []

    def wait_stream(self, stream):
        self.waited.append(stream)


class _NpuSpy:
    def __init__(self, memory=None):
        self.current = _Stream()
        self.memory = list(memory or [])
        self.mem_calls = 0
        self.graph_contexts = []

    def Stream(self, device=None):
        return _Stream()

    def NPUGraph(self):
        return SimpleNamespace(replay=lambda: None)

    def current_stream(self, device=None):
        return self.current

    @contextmanager
    def stream(self, stream):
        previous = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = previous

    @contextmanager
    def graph(self, graph, pool=None, stream=None):
        self.graph_contexts.append((graph, pool, stream))
        yield

    def synchronize(self, device=None):
        return None

    def mem_get_info(self, device=None):
        self.mem_calls += 1
        if not self.memory:
            raise AssertionError("memory sampling was not requested")
        return self.memory.pop(0), 1000


class _Runtime:
    def __init__(self):
        self.capture_keys = []
        self.cleared = False

    def bind_attention_groups(self, groups):
        self.groups = groups

    @contextmanager
    def capture_scope(self, context):
        self.capture_keys.append(context.batch_descriptor)
        yield

    @contextmanager
    def replay_scope(self, context):
        yield

    def clear_decoder_graphs(self):
        self.cleared = True


_STATE = SimpleNamespace(
    context=None,
    serial=0,
    prepared=[],
    compiled=False,
    offloader=SimpleNamespace(
        sync_prev_onload=lambda: None,
        join_after_forward=lambda: None,
    ),
)


def _reset_state():
    _STATE.context = None
    _STATE.serial = 0
    _STATE.prepared = []
    _STATE.compiled = False


@contextmanager
def _set_forward_context(metadata, config, **kwargs):
    previous = _STATE.context
    _STATE.context = SimpleNamespace(attn_metadata=metadata, **kwargs)
    try:
        yield
    finally:
        _STATE.context = previous


def _prepare_inputs(*args, **kwargs):
    _STATE.serial += 1
    metadata = {"serial": _STATE.serial}
    _STATE.prepared.append(metadata)
    return metadata, {}


def _build_namespace():
    source = _SOURCE
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name
        in {
            "install_graph_metadata_bridge",
            "_validate_uniform_decode_batch",
            "AscendModelGraphManager",
        }
    ]
    namespace = {
        "torch": torch,
        "nn": torch.nn,
        "Callable": Callable,
        "Any": Any,
        "SimpleNamespace": SimpleNamespace,
        "wraps": wraps,
        "VllmConfig": object,
        "CUDAGraphMode": _Mode,
        "BatchDescriptor": _BatchDescriptor,
        "BatchExecutionDescriptor": _CacheDescriptor,
        "CreateForwardFn": object,
        "InputBuffers": object,
        "InputBatch": object,
        "ModelState": object,
        "BlockTables": object,
        "KVCacheConfig": object,
        "AttentionGroup": object,
        "IntermediateTensors": _IntermediateTensors,
        "ModelCudaGraphManager": _UpstreamManager,
        "GraphRuntimeController": lambda **kwargs: _Runtime(),
        "set_current_vllm_config": lambda config: nullcontext(),
        "set_forward_context": _set_forward_context,
        "get_forward_context": lambda: _STATE.context,
        "capture_pool": lambda pool, config: nullcontext(pool),
        "prepare_inputs_to_capture": _prepare_inputs,
        "has_compiled_submodule": lambda model: _STATE.compiled,
        "is_global_first_rank": lambda: False,
        "get_offloader": lambda: _STATE.offloader,
        "compilation_counter": SimpleNamespace(num_cudagraph_captured=0),
        "logger": logging.getLogger(__name__),
    }
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return SimpleNamespace(**namespace)


_LOADED = False


def _load_under_test():
    """Execute the AST-sliced graph manager once, at test time."""
    global _LOADED, graph_module, AscendModelGraphManager
    if _LOADED:
        return
    graph_module = _build_namespace()
    AscendModelGraphManager = graph_module.AscendModelGraphManager
    _LOADED = True


@pytest.fixture(autouse=True)
def _isolate_state(monkeypatch, request):
    _load_under_test()
    _reset_state()
    graph_module.compilation_counter.num_cudagraph_captured = 0
    npu = _NpuSpy()
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    request.node.npu = npu
    yield
    _reset_state()


def _config(descriptors=None):
    if descriptors is None:
        descriptors = [_CacheDescriptor(4, 4), _CacheDescriptor(2, 2)]
    return SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(use_ubatching=False),
        descriptors=descriptors,
    )


def _manager(descriptors=None, mode=_Mode.FULL_DECODE_ONLY):
    return AscendModelGraphManager(
        _config(descriptors), SimpleNamespace(type="npu"), mode
    )


class _HiddenModel:
    def __call__(self, **inputs):
        tokens = inputs["input_ids"].shape[0]
        return torch.full((tokens, 3), float(tokens))


class _AuxModel:
    def __call__(self, **inputs):
        tokens = inputs["input_ids"].shape[0]
        hidden = torch.full((tokens, 3), float(tokens))
        return hidden, [
            torch.full((tokens, 2), 1.0),
            torch.full((tokens, 2), 2.0),
        ]


class _IntermediateModel:
    def __call__(self, **inputs):
        tokens = inputs["input_ids"].shape[0]
        return _IntermediateTensors({"hidden": torch.full((tokens, 3), float(tokens))})


def _buffers(max_tokens=4):
    return SimpleNamespace(
        input_ids=torch.zeros(max_tokens, dtype=torch.int64),
        positions=torch.zeros(max_tokens, dtype=torch.int64),
        is_padding=torch.zeros(max_tokens, dtype=torch.bool),
    )


def _capture(manager, model, *, use_aux=False):
    manager.capture(
        model,
        SimpleNamespace(prepare_dummy_inputs=lambda *args: {}),
        _buffers(),
        None,
        None,
        [],
        None,
        use_aux_hidden_state_outputs=use_aux,
    )


def test_last_rank_keeps_persistent_hidden_states(request):
    manager = _manager()
    _capture(manager, _HiddenModel())

    assert manager.hidden_states.shape == (4, 3)
    assert manager.hidden_states[:2].tolist() == [[2.0, 2.0, 2.0]] * 2
    assert manager.capture_count == 2
    assert len(manager.runtime.capture_keys) == 2
    assert manager.aux_hidden_states == []


def test_last_rank_stores_aux_hidden_states(request):
    manager = _manager()
    _capture(manager, _AuxModel(), use_aux=True)

    assert manager.hidden_states.shape == (4, 3)
    assert [tensor.shape for tensor in manager.aux_hidden_states] == [(4, 2), (4, 2)]
    assert torch.all(manager.aux_hidden_states[0][:2] == 1.0)
    assert torch.all(manager.aux_hidden_states[1][:2] == 2.0)


def test_non_last_rank_stores_intermediate_tensors(request):
    manager = _manager()
    manager.is_last_pp_rank = False
    _capture(manager, _IntermediateModel())

    assert manager.hidden_states is None
    assert set(manager.intermediate_tensors.tensors) == {"hidden"}
    assert manager.intermediate_tensors.tensors["hidden"].shape == (4, 3)
    assert torch.all(manager.intermediate_tensors.tensors["hidden"][:2] == 2.0)


def test_piecewise_mode_is_rejected_without_compilation(monkeypatch):
    manager = object.__new__(AscendModelGraphManager)
    manager.runtime = _Runtime()
    manager._capture_has_lora = False
    manager.use_aux_hidden_state_outputs = False
    manager.use_breakable_cg = False
    manager.cudagraph_mode = _Mode.PIECEWISE
    monkeypatch.setattr(_STATE, "compiled", False)

    with pytest.raises(RuntimeError, match="piecewise CUDA graphs"):
        manager.capture(
            object(),
            SimpleNamespace(),
            _buffers(),
            None,
            None,
            [],
            None,
        )


def test_duplicate_descriptor_is_rejected(request):
    manager = _manager()
    _capture(manager, _HiddenModel())

    with pytest.raises(RuntimeError, match="already captured"):
        _capture(manager, _HiddenModel())


def test_full_descriptor_truncation_limits_capture(request):
    manager = _manager()
    manager._max_full_descs_to_capture = 1

    _capture(manager, _HiddenModel())

    assert len(manager.graphs) == 1
    assert manager.capture_count == 1
    assert graph_module.compilation_counter.num_cudagraph_captured == 1


def test_capture_without_sampling_never_reads_memory(request):
    manager = _manager()
    manager._capture_mem_samples = None

    _capture(manager, _HiddenModel())

    assert request.node.npu.mem_calls == 0
    assert len(manager.graphs) == 2


def test_capture_returns_early_without_descriptors(request):
    manager = _manager(descriptors=[])

    _capture(manager, _HiddenModel())

    assert manager.graphs == {}
    assert manager._graphs_captured is True
    assert manager.capture_count == 0


def test_capture_memory_samples_are_recorded_per_descriptor(request):
    manager = _manager()
    request.node.npu.memory = [100, 90, 80, 70]
    manager._capture_mem_samples = []

    _capture(manager, _HiddenModel())

    assert manager._capture_mem_samples == [10, 10]
    assert request.node.npu.mem_calls == 4
