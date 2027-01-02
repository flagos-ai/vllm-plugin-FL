# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for remaining vllm_fl.compilation branches.

The sibling files cover the GraphWrapper lifecycle, dispatch and the
metax/gcu storage rebuilds against the real ``vllm_fl.compilation.graph``
import (which needs an installed vllm). This file closes the gaps that
remain even where vllm is installed, by loading each production module
under a private name through ``spec_from_file_location`` with the external
vllm boundary stubbed per test via ``monkeypatch``:

* ``graph.py`` — the ``Graph`` factory's unsupported-device raise and its
  npu class selection through a fabricated ``torch.npu``; the NPU weak-ref
  success path through a callable ``torch_npu._C._weak_ref_tensor``
  primitive; the txda capture leg (eager warmup after
  ``install_capture_safe_ops``, ``capture_guard_context`` and the
  ``capture_error_mode='relaxed'`` graph kwargs); the offloader
  ``sync_prev_onload``/``join_after_forward`` hooks during capture and
  replay; the Sunrise (ptpu) debug log on replay.
* ``graph_params.py`` — ``prepare_capture`` size validation (non-int,
  bool, non-positive) and the module-level clear/singleton helpers.
* ``graph_runtime.py`` — the integer ``BatchDescriptor.num_tokens`` guard,
  the unbound-attention replay error, every ``bind_attention_groups``
  rejection/dedup branch and the wrapper-less ``clear_decoder_graphs``.

Only the exact module names the production modules import are stubbed:
with the full dotted name already in ``sys.modules`` the import system
never walks the parent packages, so no fabricated package graph is
needed. All stubs live inside the test functions and are removed by
``monkeypatch`` (plus the shared conftest's restore machinery).
"""

import importlib.util
import sys
from contextlib import contextmanager
from enum import IntEnum
from itertools import count
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

_COMPILATION_DIR = Path(__file__).resolve().parents[4] / "vllm_fl" / "compilation"
_LOAD_IDS = count()


class _Mode(IntEnum):
    """CUDAGraphMode double: only identity/inequality semantics matter."""

    NONE = 0
    PIECEWISE = 1
    FULL = 2


class _BatchDescriptor:
    """Hashable BatchDescriptor double keyed on (num_tokens, num_reqs)."""

    def __init__(self, num_tokens=8, num_reqs=8):
        self.num_tokens = num_tokens
        self.num_reqs = num_reqs

    def __eq__(self, other):
        return isinstance(other, _BatchDescriptor) and (
            self.num_tokens,
            self.num_reqs,
        ) == (other.num_tokens, other.num_reqs)

    def __hash__(self):
        return hash(("_BatchDescriptor", self.num_tokens, self.num_reqs))


def _leaf(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _load_module(monkeypatch, filename):
    """Load a compilation module under a fresh private name (no stubs).

    The module is registered under its private name while the body executes
    (and removed again by monkeypatch): dataclasses resolves string
    annotations — graph_params.py uses ``from __future__ import
    annotations`` — through ``sys.modules[cls.__module__]``.
    """
    name = f"_fl_compilation_extra_{next(_LOAD_IDS)}"
    spec = importlib.util.spec_from_file_location(name, _COMPILATION_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# graph.py
# ---------------------------------------------------------------------------


class _FakeGraph:
    """Recording stand-in for a native graph object."""

    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


class _GraphCtx:
    """Recorder for current_platform.torch_device_fn.graph(...) contexts."""

    def __init__(self, records, graph, pool, stream, kwargs):
        self.records = records
        self.graph = graph
        self.pool = pool
        self.stream = stream
        self.kwargs = kwargs
        records.append(self)
        self.entered = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        return False


def _load_graph(monkeypatch, *, device_type="cuda", torch_devices=None):
    """Install the vllm stub graph and load graph.py under a private name.

    Returns ``(module, spy)`` where ``spy`` collects the graph contexts the
    wrapper entered plus the compilation counter.
    """
    graph_records = []
    pool = object()

    def graph_factory(graph, pool=None, stream=None, **kwargs):
        return _GraphCtx(graph_records, graph, pool, stream, kwargs)

    platform = SimpleNamespace(
        device_type=device_type,
        vendor_name="nvidia",
        torch_device_fn=SimpleNamespace(
            graph=graph_factory,
            current_stream=lambda: "native-stream",
            synchronize=lambda: None,
            Stream=lambda: "update-stream",
        ),
        get_global_graph_pool=lambda: pool,
        graph_pool_handle=lambda: "handle-pool",
    )
    counter = SimpleNamespace(num_cudagraph_captured=0)
    stubs = {
        "vllm": _leaf("vllm"),
        "vllm.envs": _leaf("vllm.envs", VLLM_LOGGING_LEVEL="INFO"),
        "vllm.compilation": _leaf("vllm.compilation"),
        "vllm.compilation.counter": _leaf(
            "vllm.compilation.counter", compilation_counter=counter
        ),
        "vllm.compilation.monitor": _leaf(
            "vllm.compilation.monitor",
            validate_cudagraph_capturing_enabled=lambda: None,
        ),
        "vllm.compilation.cuda_graph": _leaf(
            "vllm.compilation.cuda_graph", CUDAGraphStat=type("CUDAGraphStat", (), {})
        ),
        "vllm.config": _leaf("vllm.config", CUDAGraphMode=_Mode, VllmConfig=object),
        "vllm.distributed": _leaf("vllm.distributed"),
        "vllm.distributed.device_communicators": _leaf(
            "vllm.distributed.device_communicators"
        ),
        "vllm.distributed.device_communicators.pynccl_allocator": _leaf(
            "vllm.distributed.device_communicators.pynccl_allocator",
            set_graph_pool_id=lambda pool_id: None,
        ),
        "vllm.forward_context": _leaf(
            "vllm.forward_context",
            BatchDescriptor=_BatchDescriptor,
            get_forward_context=lambda: None,
            is_forward_context_available=lambda: False,
        ),
        "vllm.logger": _leaf(
            "vllm.logger",
            init_logger=lambda name: SimpleNamespace(
                debug=lambda *args, **kwargs: None,
                info=lambda *args, **kwargs: None,
            ),
        ),
        "vllm.platforms": _leaf("vllm.platforms", current_platform=platform),
        "vllm.utils": _leaf("vllm.utils"),
        "vllm.utils.torch_utils": _leaf(
            "vllm.utils.torch_utils",
            current_stream=lambda: "vllm-stream",
            weak_ref_tensors=lambda value: value,
        ),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    for attr, value in (torch_devices or {}).items():
        # Stock torch has no torch.npu/torch.txda/torch.ptpu attributes; on
        # vendor runtimes they exist and are only borrowed for the load.
        monkeypatch.setattr(torch, attr, value, raising=False)
    spec = importlib.util.spec_from_file_location(
        f"_fl_graph_extra_{next(_LOAD_IDS)}", _COMPILATION_DIR / "graph.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    spy = SimpleNamespace(
        platform=platform, counter=counter, graph_records=graph_records, pool=pool
    )
    return module, spy


def _forward_context(monkeypatch, module, runtime_mode=_Mode.PIECEWISE, num_tokens=8):
    """Point the loaded module's context probes at a controlled context."""
    context = SimpleNamespace(
        batch_descriptor=_BatchDescriptor(num_tokens=num_tokens),
        cudagraph_runtime_mode=runtime_mode,
    )
    monkeypatch.setattr(module, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(module, "get_forward_context", lambda: context)
    return context


def _capture_and_replay(module, wrapper, argument=None):
    """Drive one capture then one replay through the wrapper."""
    first = wrapper(argument if argument is not None else torch.zeros(2))
    second = wrapper(argument if argument is not None else torch.zeros(2))
    return first, second


class TestGraphClassSelection:
    """Module-level Graph factory branches (real module body, not AST)."""

    def test_unsupported_device_type_rejected(self, monkeypatch):
        """A device outside the six supported families refuses to load."""
        with pytest.raises(NotImplementedError, match="not support graph"):
            _load_graph(monkeypatch, device_type="cpu")

    def test_cuda_device_type_selects_torch_cuda_graph(self, monkeypatch):
        module, _ = _load_graph(monkeypatch, device_type="cuda")
        assert module.Graph.graph is torch.cuda.CUDAGraph
        assert module.GraphWrapper._graph_type is torch.cuda.CUDAGraph

    def test_npu_device_type_selects_torch_npu_graph(self, monkeypatch):
        npu_graph = type("FakeNPUGraph", (), {})
        module, _ = _load_graph(
            monkeypatch,
            device_type="npu",
            torch_devices={"npu": SimpleNamespace(NPUGraph=npu_graph)},
        )
        assert module.Graph.graph is npu_graph
        assert module.GraphWrapper._graph_type is npu_graph


class TestNpuWeakRefPrimitive:
    """The _weak_ref_npu_tensor success path through torch_npu._C."""

    def _loaded(self, monkeypatch, primitive):
        module, _ = _load_graph(
            monkeypatch,
            device_type="npu",
            torch_devices={
                "npu": SimpleNamespace(NPUGraph=type("FakeNPUGraph", (), {}))
            },
        )
        monkeypatch.setitem(
            sys.modules,
            "torch_npu",
            SimpleNamespace(_C=SimpleNamespace(_weak_ref_tensor=primitive)),
        )
        return module

    @staticmethod
    def _npu_tensor():
        """A double that passes torch.Tensor isinstance and the npu gate."""
        tensor = MagicMock(spec=torch.Tensor)
        tensor.device = SimpleNamespace(type="npu")
        return tensor

    def test_callable_primitive_is_used(self, monkeypatch):
        seen = []

        def primitive(value):
            seen.append(value)
            return "npu-weak-sentinel"

        module = self._loaded(monkeypatch, primitive)
        tensor = self._npu_tensor()
        assert module._weak_ref_npu_tensor(tensor) == "npu-weak-sentinel"
        assert seen == [tensor]

    def test_containers_recurse_through_primitive(self, monkeypatch):
        module = self._loaded(monkeypatch, lambda value: "npu-weak-sentinel")
        first, second = self._npu_tensor(), self._npu_tensor()
        out = module._weak_ref_npu_tensors({"k": [first, (second,)]})
        assert out == {"k": ["npu-weak-sentinel", ("npu-weak-sentinel",)]}


class TestTxdaCaptureLeg:
    """The txda-only warmup/guard/relaxed-mode branches of _capture_graph."""

    def test_txda_capture_warms_up_and_relaxes_error_mode(self, monkeypatch):
        install_calls = []
        guard_events = []
        runnable_calls = []

        @contextmanager
        def capture_guard_context():
            guard_events.append("enter")
            try:
                yield
            finally:
                guard_events.append("exit")

        extra_stubs = {
            "vllm_fl.dispatch.backends.vendor.txda.patches.capture_safe_ops": _leaf(
                "vllm_fl.dispatch.backends.vendor.txda.patches.capture_safe_ops",
                install_capture_safe_ops=lambda: install_calls.append("installed"),
            ),
            "vllm_fl.dispatch.backends.vendor.txda.patch": _leaf(
                "vllm_fl.dispatch.backends.vendor.txda.patch",
                capture_guard_context=capture_guard_context,
            ),
        }
        module, spy = _load_graph(
            monkeypatch,
            device_type="txda",
            torch_devices={"txda": SimpleNamespace(TXDAGraph=_FakeGraph)},
        )
        for name, stub in extra_stubs.items():
            monkeypatch.setitem(sys.modules, name, stub)

        def runnable(*args, **kwargs):
            runnable_calls.append((args, kwargs))
            return "txda-output"

        wrapper = module.GraphWrapper(
            runnable, SimpleNamespace(compilation_config=SimpleNamespace()), _Mode.FULL
        )
        _forward_context(monkeypatch, module, runtime_mode=_Mode.FULL)
        _capture_and_replay(module, wrapper)

        # The capture-safe rewrites are installed before the eager warmup.
        assert install_calls == ["installed"]
        # Warmup + capture: the runnable runs exactly twice, the guard wraps
        # the capture exactly once and the graph context carries the relaxed
        # error mode.
        assert len(runnable_calls) == 2
        assert guard_events == ["enter", "exit"]
        assert len(spy.graph_records) == 1
        assert spy.graph_records[0].kwargs == {"capture_error_mode": "relaxed"}
        assert spy.graph_records[0].pool is spy.pool
        assert spy.counter.num_cudagraph_captured == 1
        entry = next(iter(wrapper.concrete_graph_entries.values()))
        assert entry.graph.replays == 1


class TestOffloaderHooks:
    """The offloader sync/join hooks during capture and replay."""

    def test_offloader_syncs_around_capture_and_replay(self, monkeypatch):
        sync_calls = []
        join_calls = []
        offloader = SimpleNamespace(
            sync_prev_onload=lambda: sync_calls.append("sync"),
            join_after_forward=lambda: join_calls.append("join"),
        )
        module, spy = _load_graph(monkeypatch, device_type="cuda")
        # CPU-only torch ships torch.cuda.CUDAGraph as a non-instantiable
        # dummy base; borrow the recording fake like the sibling file does.
        monkeypatch.setattr(module.GraphWrapper, "_graph_type", _FakeGraph)
        monkeypatch.setitem(
            sys.modules,
            "vllm.model_executor.offloader.base",
            _leaf(
                "vllm.model_executor.offloader.base",
                get_offloader=lambda: offloader,
            ),
        )

        def runnable(*args, **kwargs):
            return "offloader-output"

        wrapper = module.GraphWrapper(
            runnable, SimpleNamespace(compilation_config=SimpleNamespace()), _Mode.FULL
        )
        _forward_context(monkeypatch, module, runtime_mode=_Mode.FULL)
        _capture_and_replay(module, wrapper)
        # sync_prev_onload runs once before the capture and once before the
        # replay; join_after_forward runs inside the capture body.
        assert sync_calls == ["sync", "sync"]
        assert join_calls == ["join"]
        assert spy.counter.num_cudagraph_captured == 1


class TestPtpuDebugReplayLog:
    """The Sunrise (ptpu) debug log emitted after a replay."""

    def test_ptpu_debug_replay_logs_completion(self, monkeypatch):
        module, _ = _load_graph(
            monkeypatch,
            device_type="ptpu",
            torch_devices={"ptpu": SimpleNamespace(PTPUGraph=_FakeGraph)},
        )
        debug_records = []
        monkeypatch.setattr(
            module,
            "logger",
            SimpleNamespace(debug=lambda *args, **kw: debug_records.append(args)),
        )

        def runnable(*args, **kwargs):
            return "ptpu-output"

        wrapper = module.GraphWrapper(
            runnable, SimpleNamespace(compilation_config=SimpleNamespace()), _Mode.FULL
        )
        wrapper.is_debugging_mode = True
        _forward_context(monkeypatch, module, runtime_mode=_Mode.FULL)
        # Debug mode validates replay input addresses: reuse one tensor.
        _capture_and_replay(module, wrapper, torch.zeros(2))
        sunrise = [
            record
            for record in debug_records
            if "Sunrise graph replay completed" in str(record[0])
        ]
        assert len(sunrise) == 1
        assert sunrise[0][1] == "FULL"


# ---------------------------------------------------------------------------
# graph_params.py
# ---------------------------------------------------------------------------


class TestGraphParamsPrepareCaptureValidation:
    """prepare_capture size validation branches."""

    def _params_module(self, monkeypatch):
        return _load_module(monkeypatch, "graph_params.py")

    @pytest.mark.parametrize("num_tokens", [0, -3])
    def test_non_positive_sizes_rejected(self, monkeypatch, num_tokens):
        module = self._params_module(monkeypatch)
        with pytest.raises(ValueError, match="Graph capture size must be positive"):
            module.prepare_graph_params(SimpleNamespace(num_tokens=num_tokens))

    def test_non_int_size_rejected(self, monkeypatch):
        module = self._params_module(monkeypatch)
        with pytest.raises(ValueError, match="Graph capture size must be positive"):
            module.prepare_graph_params(SimpleNamespace(num_tokens="8"))

    def test_bool_size_rejected(self, monkeypatch):
        module = self._params_module(monkeypatch)
        with pytest.raises(ValueError, match="Graph capture size must be positive"):
            module.prepare_graph_params(SimpleNamespace(num_tokens=True))


class TestGraphParamsClearAndSingleton:
    """Module-level clear/get helpers around the singleton registry."""

    def test_clear_empties_every_registry(self, monkeypatch):
        module = _load_module(monkeypatch, "graph_params.py")
        descriptor = _BatchDescriptor(num_tokens=8)
        params = module.prepare_graph_params(descriptor)
        params.events[descriptor].append("event")
        params.handles[descriptor].append("handle")
        params.attn_params[descriptor].append("task")
        params.workspaces[descriptor] = object()
        module.clear_graph_params()
        registry = module.get_graph_params()
        assert registry.events == {}
        assert registry.workspaces == {}
        assert registry.handles == {}
        assert registry.attn_params == {}

    def test_get_graph_params_returns_the_singleton(self, monkeypatch):
        module = _load_module(monkeypatch, "graph_params.py")
        registry = module.get_graph_params()
        assert module.get_graph_params() is registry
        prepared = module.prepare_graph_params(_BatchDescriptor(num_tokens=4))
        assert prepared is registry
        assert registry.attn_params == {_BatchDescriptor(num_tokens=4): []}


# ---------------------------------------------------------------------------
# graph_runtime.py
# ---------------------------------------------------------------------------


def _load_graph_runtime(monkeypatch, calls):
    """Load graph_runtime.py with its external boundaries stubbed."""
    platform = SimpleNamespace(
        device_type="npu",
        torch_device_fn=SimpleNamespace(
            current_stream=lambda: SimpleNamespace(
                synchronize=lambda: calls.append("synchronize")
            ),
            Stream=lambda: "update-stream",
        ),
    )

    def _prepare_graph_params(descriptor):
        calls.append(("prepare", descriptor))
        return SimpleNamespace(
            events={},
            workspaces={},
            handles={},
            attn_params={},
        )

    stubs = {
        "vllm.platforms": _leaf("vllm.platforms", current_platform=platform),
        "vllm_fl.compilation.graph_params": _leaf(
            "vllm_fl.compilation.graph_params",
            prepare_graph_params=_prepare_graph_params,
            weak_ref_workspace=lambda descriptor, fn: calls.append(
                ("weak-ref", descriptor, fn)
            ),
            clear_graph_params=lambda: calls.append("clear"),
        ),
        "vllm_fl.compilation.graph": _leaf(
            "vllm_fl.compilation.graph", weak_ref_tensors=lambda value: value
        ),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location(
        f"_fl_runtime_extra_{next(_LOAD_IDS)}", _COMPILATION_DIR / "graph_runtime.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestGraphRuntimeDescriptorGuard:
    """The integer BatchDescriptor.num_tokens guard."""

    @pytest.mark.parametrize("num_tokens", ["8", 4.5, True])
    def test_non_integer_num_tokens_rejected(self, monkeypatch, num_tokens):
        module = _load_graph_runtime(monkeypatch, [])
        controller = module.GraphRuntimeController(vllm_config="config")
        context = SimpleNamespace(
            batch_descriptor=SimpleNamespace(num_tokens=num_tokens), capturing=False
        )
        with (
            pytest.raises(RuntimeError, match="integer BatchDescriptor.num_tokens"),
            controller.capture_scope(context),
        ):
            pass
        assert context.capturing is False
        assert controller._active is False


class TestGraphRuntimeUnboundAttention:
    """Replay without bound attention implementations."""

    def test_replay_without_attention_impls_rejected(self, monkeypatch):
        calls = []
        module = _load_graph_runtime(monkeypatch, calls)
        controller = module.GraphRuntimeController(vllm_config="config")
        context = SimpleNamespace(
            batch_descriptor=SimpleNamespace(num_tokens=8), capturing=False
        )
        with (
            pytest.raises(RuntimeError, match="must be bound before FULL replay"),
            controller.replay_scope(context),
        ):
            pass
        assert controller._active is False
        # The replay stream fence ran before the update attempted.
        assert calls == ["synchronize"]


class TestBindAttentionGroups:
    """bind_attention_groups rejection and dedup branches."""

    def _runtime(self, monkeypatch):
        calls = []
        module = _load_graph_runtime(monkeypatch, calls)
        # The base class must expose get_impl_cls like the real interface;
        # the "inherits without overriding" branch compares against it.
        base = type(
            "AttentionBackend", (), {"get_impl_cls": staticmethod(lambda: None)}
        )
        monkeypatch.setitem(
            sys.modules,
            "vllm.v1.attention.backend",
            _leaf("vllm.v1.attention.backend", AttentionBackend=base),
        )
        return module, base

    def test_backend_without_get_impl_cls_skipped(self, monkeypatch):
        module, _base = self._runtime(monkeypatch)
        controller = module.GraphRuntimeController(vllm_config="config")
        controller.bind_attention_groups([[SimpleNamespace(backend=object())]])
        assert controller.attention_impls == ()

    def test_inherited_get_impl_cls_skipped(self, monkeypatch):
        module, base = self._runtime(monkeypatch)
        controller = module.GraphRuntimeController(vllm_config="config")
        controller.bind_attention_groups([[SimpleNamespace(backend=base)]])
        assert controller.attention_impls == ()

    def test_failing_factory_rejected(self, monkeypatch):
        module, _base = self._runtime(monkeypatch)

        def broken_factory():
            raise TypeError("vendor constructor broke")

        backend = type("Backend", (), {"get_impl_cls": staticmethod(broken_factory)})
        controller = module.GraphRuntimeController(vllm_config="config")
        with pytest.raises(
            RuntimeError, match="Failed to resolve Ascend graph backend"
        ):
            controller.bind_attention_groups([[SimpleNamespace(backend=backend)]])

    def test_impl_without_update_graph_params_rejected(self, monkeypatch):
        module, _base = self._runtime(monkeypatch)
        impl = type("Impl", (), {})  # no update_graph_params
        backend = type("Backend", (), {"get_impl_cls": staticmethod(lambda: impl)})
        controller = module.GraphRuntimeController(vllm_config="config")
        with pytest.raises(RuntimeError, match="lacks update_graph_params"):
            controller.bind_attention_groups([[SimpleNamespace(backend=backend)]])

    def test_same_impl_from_two_backends_deduplicated(self, monkeypatch):
        module, _base = self._runtime(monkeypatch)
        impl = type(
            "Impl", (), {"update_graph_params": staticmethod(lambda *args: None)}
        )
        first = type("First", (), {"get_impl_cls": staticmethod(lambda: impl)})
        second = type("Second", (), {"get_impl_cls": staticmethod(lambda: impl)})
        controller = module.GraphRuntimeController(vllm_config="config")
        controller.bind_attention_groups(
            [
                [SimpleNamespace(backend=first)],
                [SimpleNamespace(backend=second)],
            ]
        )
        assert controller.attention_impls == (impl,)


class TestClearDecoderGraphsWithoutWrapper:
    """clear_decoder_graphs with no wrapper type registered."""

    def test_clear_without_wrapper_only_clears_params(self, monkeypatch):
        calls = []
        module = _load_graph_runtime(monkeypatch, calls)
        controller = module.GraphRuntimeController(vllm_config="config")
        controller.clear_decoder_graphs()
        # No wrapper_type: only the task registry is cleared.
        assert calls == ["clear"]
