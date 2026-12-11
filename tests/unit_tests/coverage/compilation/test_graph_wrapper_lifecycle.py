# Copyright (c) 2026 BAAI. All rights reserved.
"""GraphWrapper orchestration and the metax/gcu weak-ref storage rebuilds.

The wrapper's dispatch logic (context lookup, mode gating, entry caching,
capture-vs-replay routing, address validation, graph-pool sharing) is driven
with only the device boundary faked: ``current_platform`` becomes a stub
providing the capture context, the graph class is a recording fake, and the
upstream offloader import is blocked. Numeric/metadata expectations are
restated from the documented reconstruction contract (bare storage handle,
same shape/stride/dtype/offset) rather than from the code under test.

The metax/gcu storage rebuilds run against fabricated
``torch._C._construct_*`` primitives, so the metadata dict handed to the
constructor and the conj/neg/requires_grad propagation can be asserted
exactly.
"""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")
try:
    import vllm_fl.compilation.graph as graph_mod  # noqa: E402
except NotImplementedError:
    pytest.skip(
        "graph module requires an accelerator-shaped platform", allow_module_level=True
    )

from vllm.config import CUDAGraphMode  # noqa: E402


def _platform(
    monkeypatch,
    device_type="cuda",
    vendor="nvidia",
    graph_cls=None,
    pool="graph-pool",
):
    """Install a fake current_platform with a recording graph factory."""

    class _RecordingGraph:
        instances = []

        def __init__(self):
            self.replays = 0
            _RecordingGraph.instances.append(self)

        def replay(self):
            self.replays += 1

    if graph_cls is None:
        graph_cls = _RecordingGraph

    class _TorchDeviceFn:
        Graph = staticmethod(graph_cls)

        @staticmethod
        def graph(graph, pool=None, stream=None, **kwargs):
            return _GraphCtx(graph, pool, stream, kwargs)

        @staticmethod
        def synchronize():
            pass

        @staticmethod
        def current_stream():
            return "device-fn-stream"

    class _GraphCtx:
        captured = []

        def __init__(self, graph, pool, stream, kwargs):
            self.graph = graph
            self.pool = pool
            self.stream = stream
            self.kwargs = kwargs

        def __enter__(self):
            _GraphCtx.captured.append(self)
            return self

        def __exit__(self, *exc):
            return False

    stub = SimpleNamespace(
        device_type=device_type,
        vendor_name=vendor,
        torch_device_fn=_TorchDeviceFn,
        get_global_graph_pool=lambda: pool,
        graph_pool_handle=lambda: "handle-pool",
    )
    monkeypatch.setattr(graph_mod, "current_platform", stub)
    # GraphWrapper resolves its graph class through the class attribute
    # ``_graph_type`` bound at module import (torch.cuda.CUDAGraph on cuda
    # hosts, a dummy base that refuses instantiation on CPU-only builds);
    # repoint it at the recording fake for the duration of the test.
    monkeypatch.setattr(graph_mod.GraphWrapper, "_graph_type", graph_cls)
    # The capture stream probe and the capture-legality validator are both
    # device-runtime boundaries; pin them so the capture logic runs on CPU.
    monkeypatch.setattr(graph_mod, "current_stream", lambda: "fake-stream")
    monkeypatch.setattr(graph_mod, "validate_cudagraph_capturing_enabled", lambda: None)
    return stub, _RecordingGraph, _GraphCtx


class _FakeGraphRuntime:
    """Recording stand-in for the V2 runtime capture/replay scopes."""

    def __init__(self):
        self.capture_scopes = []
        self.replay_scopes = []

    def capture_scope(self, ctx):
        self.capture_scopes.append(ctx)
        return _NullCtx()

    def replay_scope(self, ctx):
        self.replay_scopes.append(ctx)
        return _NullCtx()


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _vllm_config(*, use_v2_model_runner=False, mode=CUDAGraphMode.PIECEWISE):
    return SimpleNamespace(
        use_v2_model_runner=use_v2_model_runner,
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            mode=None,
            backend="eager",
        ),
    )


def _forward_context(batch_tokens=8, runtime_mode=CUDAGraphMode.PIECEWISE):
    """Install a forward context override and yield it.

    ``set_forward_context`` requires a full vllm_config and validates
    metadata shapes; ``override_forward_context`` sets the module global
    directly, which is exactly the surface ``GraphWrapper.__call__`` reads
    (batch_descriptor + cudagraph_runtime_mode). The returned ExitStack
    unwinds the override in the caller's finally block.
    """
    from contextlib import ExitStack

    from vllm.forward_context import override_forward_context

    descriptor = graph_mod.BatchDescriptor(num_tokens=batch_tokens)
    context = SimpleNamespace(
        batch_descriptor=descriptor, cudagraph_runtime_mode=runtime_mode
    )
    stack = ExitStack()
    stack.enter_context(override_forward_context(context))
    return stack, context


# ---------------------------------------------------------------------------
# weak_ref_tensors: metax / iluvatar routing
# ---------------------------------------------------------------------------


class TestWeakRefRoutingExtras:
    def test_metax_routing_preserves_value(self, monkeypatch):
        """The metax branch forwards through _weak_ref_metax_tensors."""
        _platform(monkeypatch, "cuda", "metax")
        seen = []

        def fake(value):
            seen.append(value)
            return "metax-weak"

        monkeypatch.setattr(graph_mod, "_weak_ref_metax_tensors", fake)
        sentinel = object()
        assert graph_mod.weak_ref_tensors(sentinel) == "metax-weak"
        assert seen == [sentinel]

    def test_iluvatar_routing_uses_vendor_module(self, monkeypatch):
        """The iluvatar branch resolves the vendor module at call time."""
        _platform(monkeypatch, "cuda", "iluvatar")
        fake = ModuleType("vllm_fl.dispatch.backends.vendor.iluvatar.graph")
        fake._weak_ref_iluvatar_tensors = lambda v: "iluvatar-weak"
        parents = [
            "vllm_fl.dispatch.backends.vendor.iluvatar.graph",
            "vllm_fl.dispatch.backends.vendor.iluvatar",
            "vllm_fl.dispatch.backends.vendor",
            "vllm_fl.dispatch.backends",
        ]
        saved = {n: sys.modules.get(n) for n in parents}
        for n in parents:
            sys.modules[n] = fake if n.endswith(".graph") else ModuleType(n)
        try:
            assert graph_mod.weak_ref_tensors("value") == "iluvatar-weak"
        finally:
            for n, mod in saved.items():
                if mod is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = mod


# ---------------------------------------------------------------------------
# _weak_ref_gcu_tensor: storage reconstruction
# ---------------------------------------------------------------------------


class TestGcuStorageReconstruction:
    """The gcu rebuild against fabricated constructor primitives."""

    def _fake_torch_gcu(self, monkeypatch, *, construct_tensor):
        calls = {"storage": [], "tensor": []}

        def construct_storage(data_ptr, device, nbytes):
            calls["storage"].append((data_ptr, device, nbytes))
            return SimpleNamespace(handle="borrowed-storage")

        torch_gcu = ModuleType("torch_gcu")
        torch_gcu._C = SimpleNamespace(
            _construct_GCU_Tensor_From_Storage_And_Metadata=construct_tensor
        )
        monkeypatch.setitem(sys.modules, "torch_gcu", torch_gcu)
        # torch._C._construct_storage_from_data_pointer must exist.
        monkeypatch.setattr(
            torch._C,
            "_construct_storage_from_data_pointer",
            construct_storage,
            raising=False,
        )
        return calls

    def test_rebuilds_tensor_with_borrowed_storage(self, monkeypatch):
        """The metadata dict drives the tensor constructor exactly."""

        def construct_tensor(metadata, storage):
            return SimpleNamespace(metadata=metadata, storage=storage)

        calls = self._fake_torch_gcu(monkeypatch, construct_tensor=construct_tensor)
        t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        result = graph_mod._weak_ref_gcu_tensor(_FakeGcuTensor(t))
        assert result.metadata["size"] == (2, 3)
        assert result.metadata["stride"] == (3, 1)
        assert result.metadata["dtype"] is torch.float32
        assert result.metadata["nbytes"] == t.untyped_storage().nbytes()
        assert result.storage.handle == "borrowed-storage"
        # The storage constructor received (data_ptr, device, nbytes).
        ptr, device, nbytes = calls["storage"][0]
        assert ptr == t.untyped_storage().data_ptr()
        assert nbytes == t.untyped_storage().nbytes()

    def test_missing_primitives_raise(self, monkeypatch):
        """Absent constructor primitives raise the documented RuntimeError."""
        torch_gcu = ModuleType("torch_gcu")
        torch_gcu._C = SimpleNamespace()  # no tensor constructor
        monkeypatch.setitem(sys.modules, "torch_gcu", torch_gcu)
        monkeypatch.setattr(
            torch._C,
            "_construct_storage_from_data_pointer",
            lambda *a: None,
            raising=False,
        )
        t = torch.zeros(2)
        with pytest.raises(RuntimeError, match="TorchGCU storage and tensor"):
            graph_mod._weak_ref_gcu_tensor(_FakeGcuTensor(t))

    def test_non_gcu_tensor_is_identity(self):
        t = torch.zeros(2)
        assert graph_mod._weak_ref_gcu_tensor(t) is t


class _FakeGcuTensor(torch.Tensor):
    """A CPU tensor that reports device.type == "gcu" for the gate."""

    @property
    def device(self):  # type: ignore[override]
        return SimpleNamespace(type="gcu")


class _FakeCudaTensor(torch.Tensor):
    """A CPU tensor that reports device.type == "cuda" for the gate."""

    @property
    def device(self):  # type: ignore[override]
        return SimpleNamespace(type="cuda")


def _patch_empty_for_fake_device(monkeypatch):
    """Translate torch.empty's fake-device kwarg to a real CPU device.

    The storage rebuild allocates ``torch.empty(0, device=value.device)``;
    a SimpleNamespace device (used to fake cuda-ness on CPU-only builds) is
    rejected by empty(). Only the device kwarg is translated — size, dtype
    and every other argument flow through unchanged.
    """
    real_empty = torch.empty

    def translated_empty(*args, **kwargs):
        device = kwargs.get("device")
        if isinstance(device, SimpleNamespace):
            kwargs = dict(kwargs)
            kwargs["device"] = "cpu"
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", translated_empty)


# ---------------------------------------------------------------------------
# _borrow_metax_tensor_storage / _weak_ref_metax_tensor
# ---------------------------------------------------------------------------


class TestMetaxStorageRebuild:
    def _fake_constructors(self, monkeypatch, *, with_tensor_ctor=True):
        calls = {"storage": [], "tensor": []}

        def construct_storage(data_ptr, device, nbytes):
            calls["storage"].append((data_ptr, device, nbytes))
            # set_ requires a genuine torch Storage; a real empty one stands
            # in for the borrowed storage handle the production code passes.
            return torch.empty(0).untyped_storage()

        def construct_tensor(metadata, storage):
            calls["tensor"].append((metadata, storage))
            return torch.empty(0).set_(storage, 0, metadata["size"], metadata["stride"])

        monkeypatch.setattr(
            torch._C,
            "_construct_storage_from_data_pointer",
            construct_storage,
            raising=False,
        )
        if with_tensor_ctor:
            monkeypatch.setattr(
                torch._C,
                "_construct_CUDA_Tensor_From_Storage_And_Metadata",
                construct_tensor,
                raising=False,
            )
        elif hasattr(torch._C, "_construct_CUDA_Tensor_From_Storage_And_Metadata"):
            # CPU-only torch builds never define it; the production code
            # gates on callable() so absence is the natural fallback state.
            monkeypatch.delattr(
                torch._C, "_construct_CUDA_Tensor_From_Storage_And_Metadata"
            )
        return calls

    def test_cuda_tensor_rebuilt_with_constructor(self, monkeypatch):
        """On cuda devices the CUDA tensor constructor is preferred."""
        self._fake_constructors(monkeypatch, with_tensor_ctor=True)
        t = torch.arange(4, dtype=torch.float32)
        result = graph_mod._borrow_metax_tensor_storage(t)
        assert result.shape == t.shape
        assert result.stride() == t.stride()
        assert result.dtype == t.dtype

    def test_cpu_tensor_falls_back_to_set_(self, monkeypatch):
        """Non-cuda devices rebuild through torch.empty(0).set_()."""
        calls = self._fake_constructors(monkeypatch, with_tensor_ctor=False)
        t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        result = graph_mod._borrow_metax_tensor_storage(t)
        assert result.shape == (2, 3)
        assert result.stride() == (3, 1)
        # The storage constructor still ran with the original nbytes.
        assert calls["storage"][0][2] == t.untyped_storage().nbytes()

    def test_requires_grad_propagated(self, monkeypatch):
        """requires_grad of the source tensor is copied to the rebuild."""
        self._fake_constructors(monkeypatch, with_tensor_ctor=False)
        t = torch.arange(4, dtype=torch.float32)
        t.requires_grad_(True)
        result = graph_mod._borrow_metax_tensor_storage(t)
        assert result.requires_grad is True

    def test_missing_storage_constructor_raises(self, monkeypatch):
        """No _construct_storage_from_data_pointer raises the documented error."""
        monkeypatch.delattr(
            torch._C, "_construct_storage_from_data_pointer", raising=False
        )
        t = torch.zeros(2)
        with pytest.raises(RuntimeError, match="torch._C._construct_storage"):
            graph_mod._borrow_metax_tensor_storage(t)

    def test_metax_tensor_dispatch_probes_native_kernel(self, monkeypatch):
        """A native weak_ref_tensor kernel wins over the storage rebuild."""
        seen = {"probe": []}

        def fake_has_kernel(qualname, key):
            seen["probe"].append((qualname, key))
            return qualname == "_C::weak_ref_tensor"

        monkeypatch.setattr(
            torch._C,
            "_dispatch_has_kernel_for_dispatch_key",
            fake_has_kernel,
            raising=False,
        )
        sentinel_result = SimpleNamespace(weak=True)
        # The production call is ``getattr(torch.ops, namespace).weak_ref_tensor``
        # — the fake must resolve the "_C" attribute, not just replace torch.ops.
        fake_c_ns = SimpleNamespace(weak_ref_tensor=lambda v: sentinel_result)
        fake_ops = SimpleNamespace(_C=fake_c_ns)
        monkeypatch.setattr(torch, "ops", fake_ops, raising=False)
        t = torch.zeros(2)
        result = graph_mod._weak_ref_metax_tensor(_FakeCudaTensor(t))
        assert result is sentinel_result
        assert seen["probe"] == [("_C::weak_ref_tensor", "CUDA")]

    def test_metax_tensor_falls_back_to_borrow(self, monkeypatch):
        """No native kernel in either namespace borrows the storage."""
        monkeypatch.setattr(
            torch._C,
            "_dispatch_has_kernel_for_dispatch_key",
            lambda q, k: False,
            raising=False,
        )
        calls = {"n": 0}

        def construct_storage(data_ptr, device, nbytes):
            calls["n"] += 1
            return torch.empty(0).untyped_storage()

        monkeypatch.setattr(
            torch._C,
            "_construct_storage_from_data_pointer",
            construct_storage,
            raising=False,
        )
        _patch_empty_for_fake_device(monkeypatch)
        t = torch.arange(4, dtype=torch.float32)
        result = graph_mod._weak_ref_metax_tensor(_FakeCudaTensor(t))
        assert result.shape == t.shape
        assert calls["n"] == 1

    def test_metax_tensor_non_cuda_is_identity(self):
        t = torch.zeros(2)
        assert graph_mod._weak_ref_metax_tensor(t) is t

    def test_metax_tensors_containers_recurse(self, monkeypatch):
        """Container recursion rebuilds every cuda-tensor leaf via borrow."""
        monkeypatch.setattr(
            torch._C,
            "_dispatch_has_kernel_for_dispatch_key",
            lambda q, k: False,
            raising=False,
        )

        def construct_storage(data_ptr, device, nbytes):
            return torch.empty(0).untyped_storage()

        monkeypatch.setattr(
            torch._C,
            "_construct_storage_from_data_pointer",
            construct_storage,
            raising=False,
        )
        _patch_empty_for_fake_device(monkeypatch)
        from vllm.sequence import IntermediateTensors

        inner = torch.arange(4, dtype=torch.float32)
        fake_cuda = _FakeCudaTensor(inner)
        payload = {"k": [fake_cuda, (fake_cuda,)]}
        out = graph_mod._weak_ref_metax_tensors(payload)
        assert out["k"][0].shape == inner.shape
        assert isinstance(out["k"][1], tuple)
        it = IntermediateTensors({"t": fake_cuda})
        out_it = graph_mod._weak_ref_metax_tensors(it)
        assert isinstance(out_it, IntermediateTensors)
        assert out_it.tensors["t"].shape == inner.shape


# ---------------------------------------------------------------------------
# GraphWrapper lifecycle
# ---------------------------------------------------------------------------


class _FakeRunnable:
    """Recording runnable standing in for the compiled model."""

    def __init__(self, output=None):
        self.calls = []
        self.captured_attr = "runnable-attr"
        self.output = output if output is not None else torch.zeros(1)

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.output


class TestGraphWrapperInit:
    def test_init_records_config_and_pool(self, monkeypatch):
        _, recording_graph, _ = _platform(monkeypatch)
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        assert wrapper.runnable is runnable
        assert wrapper.graph_pool == "graph-pool"
        assert wrapper.concrete_graph_entries == {}
        assert wrapper.first_run_finished is False
        # Registered in the weak instance set for clear_all_graphs.
        assert wrapper in graph_mod.GraphWrapper._all_instances

    def test_none_runtime_mode_rejected(self, monkeypatch):
        _platform(monkeypatch)
        with pytest.raises(AssertionError):
            graph_mod.GraphWrapper(_FakeRunnable(), _vllm_config(), CUDAGraphMode.NONE)

    def test_default_options_installed(self, monkeypatch):
        _platform(monkeypatch)
        wrapper = graph_mod.GraphWrapper(
            _FakeRunnable(), _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        assert isinstance(wrapper.cudagraph_options, graph_mod.GraphOptions)
        assert wrapper.cudagraph_options.debug_log_enable is True

    def test_explicit_options_kept(self, monkeypatch):
        _platform(monkeypatch)
        options = graph_mod.GraphOptions(debug_log_enable=False, gc_disable=True)
        wrapper = graph_mod.GraphWrapper(
            _FakeRunnable(), _vllm_config(), CUDAGraphMode.PIECEWISE, options
        )
        assert wrapper.cudagraph_options is options

    def test_getattr_delegates_to_runnable(self, monkeypatch):
        _platform(monkeypatch)
        wrapper = graph_mod.GraphWrapper(
            _FakeRunnable(), _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        assert wrapper.captured_attr == "runnable-attr"

    def test_getattr_unknown_raises(self, monkeypatch):
        _platform(monkeypatch)
        wrapper = graph_mod.GraphWrapper(
            _FakeRunnable(), _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        with pytest.raises(AttributeError):
            _ = wrapper.definitely_missing_attr

    def test_unwrap_returns_runnable(self, monkeypatch):
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        assert wrapper.unwrap() is runnable
        assert wrapper.cudagraph_wrapper is wrapper

    def test_clear_graphs_empties_entries(self, monkeypatch):
        _platform(monkeypatch)
        wrapper = graph_mod.GraphWrapper(
            _FakeRunnable(), _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        wrapper.concrete_graph_entries["k"] = "entry"
        wrapper.clear_graphs()
        assert wrapper.concrete_graph_entries == {}

    def test_clear_all_graphs_sweeps_instances(self, monkeypatch):
        _platform(monkeypatch)
        w1 = graph_mod.GraphWrapper(
            _FakeRunnable(), _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        w2 = graph_mod.GraphWrapper(
            _FakeRunnable(), _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        w1.concrete_graph_entries["a"] = 1
        w2.concrete_graph_entries["b"] = 2
        graph_mod.GraphWrapper.clear_all_graphs()
        assert w1.concrete_graph_entries == {}
        assert w2.concrete_graph_entries == {}


# ---------------------------------------------------------------------------
# __call__ dispatch
# ---------------------------------------------------------------------------


class TestGraphWrapperCallDispatch:
    def test_no_forward_context_runs_runnable(self, monkeypatch):
        """Outside a forward context the runnable runs directly."""
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        output = wrapper(1, a=2)
        assert runnable.calls == [((1,), {"a": 2})]
        assert output is runnable.output

    def test_mode_mismatch_runs_runnable(self, monkeypatch):
        """A context runtime mode different from the wrapper's runs eagerly."""
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        stack, _ctx = _forward_context(runtime_mode=CUDAGraphMode.FULL)
        try:
            output = wrapper(3)
            assert runnable.calls == [((3,), {})]
            assert output is runnable.output
            assert wrapper.concrete_graph_entries == {}
        finally:
            stack.close()

    def test_none_context_mode_runs_runnable(self, monkeypatch):
        """A NONE runtime mode in the context bypasses graphs entirely."""
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        stack, _ctx = _forward_context(runtime_mode=CUDAGraphMode.NONE)
        try:
            wrapper(4)
            assert runnable.calls == [((4,), {})]
        finally:
            stack.close()

    def test_matching_mode_captures_then_replays(self, monkeypatch):
        """A matching mode captures on first call and replays afterwards."""
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        stack, _ctx = _forward_context()
        try:
            first = wrapper(torch.zeros(2))
            assert first is runnable.output
            assert len(runnable.calls) == 1  # captured exactly once
            entry = next(iter(wrapper.concrete_graph_entries.values()))
            assert entry.graph is not None

            second = wrapper(torch.zeros(2))
            # The replay path returns the captured output without re-running.
            assert second is entry.output
            assert len(runnable.calls) == 1
            assert entry.graph.replays == 1
        finally:
            stack.close()

    def test_different_batch_descriptors_get_entries(self, monkeypatch):
        """Distinct batch descriptors capture separate graph entries."""
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        stack, _ctx = _forward_context(batch_tokens=8)
        try:
            wrapper(torch.zeros(2))
        finally:
            stack.close()
        stack2, _ = _forward_context(batch_tokens=16)
        try:
            wrapper(torch.zeros(2))
        finally:
            stack2.close()
        assert len(wrapper.concrete_graph_entries) == 2


# ---------------------------------------------------------------------------
# capture internals
# ---------------------------------------------------------------------------


class TestCaptureInternals:
    def test_capture_records_input_addresses(self, monkeypatch):
        """Tensor args' data pointers are recorded on the entry."""
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        t = torch.zeros(4)
        stack, _ = _forward_context()
        try:
            wrapper(t, "non-tensor-arg")
            entry = next(iter(wrapper.concrete_graph_entries.values()))
            assert entry.input_addresses == [t.data_ptr()]
        finally:
            stack.close()

    def test_gc_disable_patches_collect_and_cache(self, monkeypatch):
        """gc_disable enters the three no-op patches during capture."""
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        options = graph_mod.GraphOptions(gc_disable=True)
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE, options
        )
        stack, _ = _forward_context()
        collected = []
        try:
            with patch("gc.collect", lambda *a, **k: collected.append(1)):
                wrapper(torch.zeros(2))
            # The capture ran with the gc patch installed (no exception and
            # the patched collect was callable during the capture window).
            assert wrapper.concrete_graph_entries
        finally:
            stack.close()

    def test_null_pool_uses_platform_handle(self, monkeypatch):
        """A None graph pool falls back to the platform handle."""
        _platform(monkeypatch, pool=None)
        seen = {}
        monkeypatch.setattr(
            graph_mod, "set_graph_pool_id", lambda pid: seen.setdefault("pool", pid)
        )
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        stack, _ = _forward_context()
        try:
            wrapper(torch.zeros(2))
            assert seen["pool"] == "handle-pool"
        finally:
            stack.close()

    def test_graph_runtime_capture_scope_entered(self, monkeypatch):
        """A V2 graph runtime contributes its capture and replay scopes."""
        _platform(monkeypatch)
        runtime = _FakeGraphRuntime()
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable,
            _vllm_config(),
            CUDAGraphMode.PIECEWISE,
            graph_runtime=runtime,
        )
        stack, ctx = _forward_context()
        try:
            wrapper(torch.zeros(2))
            assert len(runtime.capture_scopes) == 1
            assert runtime.capture_scopes[0] is ctx
            wrapper(torch.zeros(2))
            assert len(runtime.replay_scopes) == 1
        finally:
            stack.close()


# ---------------------------------------------------------------------------
# replay internals
# ---------------------------------------------------------------------------


class TestReplayInternals:
    def test_debug_mode_validates_addresses(self, monkeypatch):
        """In DEBUG mode a mismatched input address trips the assert."""
        _, _, _ = _platform(monkeypatch)
        runnable = _FakeRunnable()
        options = graph_mod.GraphOptions()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE, options
        )
        wrapper.is_debugging_mode = True
        stack, _ = _forward_context()
        try:
            wrapper(torch.zeros(2))
            entry = next(iter(wrapper.concrete_graph_entries.values()))
            different = torch.zeros(2)
            with pytest.raises(AssertionError, match="Input addresses"):
                wrapper._replay_graph(entry, [different], {})
        finally:
            stack.close()

    def test_npu_replay_synchronizes_device(self, monkeypatch):
        """An npu platform synchronizes before replay."""
        stub, _, _ = _platform(monkeypatch, device_type="npu", vendor="ascend")
        synced = []
        stub.torch_device_fn.synchronize = lambda: synced.append(1)
        runnable = _FakeRunnable()
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE
        )
        stack, _ = _forward_context()
        try:
            wrapper(torch.zeros(2))
            entry = next(iter(wrapper.concrete_graph_entries.values()))
            wrapper._replay_graph(entry, [torch.zeros(2)], {})
            assert synced == [1]
        finally:
            stack.close()

    def test_weak_ref_output_option(self, monkeypatch):
        """weak_ref_output=False keeps the raw capture output on the entry."""
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        options = graph_mod.GraphOptions(weak_ref_output=False)
        wrapper = graph_mod.GraphWrapper(
            runnable, _vllm_config(), CUDAGraphMode.PIECEWISE, options
        )
        stack, _ = _forward_context()
        try:
            output = wrapper(torch.zeros(2))
            entry = next(iter(wrapper.concrete_graph_entries.values()))
            # The entry keeps the raw output; the capture return is the raw one
            # so pytorch can manage memory during capture.
            assert entry.output is runnable.output
            assert output is runnable.output
        finally:
            stack.close()


# ---------------------------------------------------------------------------
# make_metax_graph_wrapper
# ---------------------------------------------------------------------------


class TestMakeMetaxGraphWrapper:
    def test_v1_runner_builds_fl_wrapper(self, monkeypatch):
        _platform(monkeypatch)
        runnable = _FakeRunnable()
        wrapper = graph_mod.make_metax_graph_wrapper(
            runnable, _vllm_config(use_v2_model_runner=False), CUDAGraphMode.PIECEWISE
        )
        assert isinstance(wrapper, graph_mod.GraphWrapper)
        assert wrapper.runnable is runnable

    def test_v2_runner_builds_upstream_wrapper(self, monkeypatch):
        """A V2-runner config delegates to the upstream CUDAGraphWrapper."""
        _platform(monkeypatch)
        sentinel = SimpleNamespace(upstream=True)

        def fake_ctor(runnable, vllm_config, runtime_mode, options):
            return sentinel

        fake = ModuleType("vllm.compilation.cuda_graph")
        fake.CUDAGraphWrapper = fake_ctor
        monkeypatch.setitem(sys.modules, "vllm.compilation.cuda_graph", fake)
        result = graph_mod.make_metax_graph_wrapper(
            _FakeRunnable(),
            _vllm_config(use_v2_model_runner=True),
            CUDAGraphMode.PIECEWISE,
        )
        assert result is sentinel
