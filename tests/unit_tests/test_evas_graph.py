# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU graph-support hooks and V2 graph-bucket output ownership contracts.

The graph hooks are imported lazily (only when graph capture is requested), so
the lpu branch is exercised here without enabling graph mode anywhere; the
bucket-output probes cover ownership of outputs from dropped EVAS V2 buckets.
"""

import sys
import types
from contextlib import nullcontext
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock
from weakref import ref

import pytest
import torch


def _install_fake_sdk_package(monkeypatch, name, child, **attrs):
    parts = name.split(".")
    package = types.ModuleType(name)
    package.__path__ = []
    child_module = types.ModuleType(f"{name}.{child}")
    for key, value in attrs.items():
        setattr(child_module, key, value)
    setattr(package, child, child_module)
    monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, f"{name}.{child}", child_module)
    # Ensure any imported parent package exposes the mocked subpackage.
    parent_parts = parts[:-1]
    if parent_parts:
        parent = sys.modules.get(".".join(parent_parts))
        if parent is not None:
            monkeypatch.setattr(parent, parts[-1], package, raising=False)
    return package, child_module


@pytest.fixture
def fake_evas_launcher(monkeypatch):
    """Mock the EVAS Triton launcher so graph hook probes run off LPU."""
    _, launcher = _install_fake_sdk_package(
        monkeypatch, "triton.backends.evas", "launcher"
    )
    return launcher


def test_module_imports_and_capture_stream_uses_device_stream(monkeypatch):
    graph_module = import_module("vllm_fl.compilation.graph")

    active_stream = object()
    device_fn = SimpleNamespace(current_stream=MagicMock(return_value=active_stream))
    stale_stream = MagicMock(return_value=object())
    monkeypatch.setattr(graph_module.current_platform, "device_type", "lpu")
    monkeypatch.setattr(graph_module.current_platform, "torch_device_fn", device_fn)
    monkeypatch.setattr(graph_module, "current_stream", stale_stream)

    assert graph_module._graph_capture_stream() is active_stream
    stale_stream.assert_not_called()


@pytest.mark.gpu
def test_graph_class_selects_lpugraph_on_lpu():
    if not hasattr(getattr(torch, "lpu", None), "LPUGraph"):
        pytest.skip("torch.lpu.LPUGraph is not available")
    graph_module = import_module("vllm_fl.compilation.graph")
    assert graph_module.Graph.graph is torch.lpu.LPUGraph


def test_clear_all_graphs_releases_pinned_modules_when_hook_exists(
    monkeypatch, fake_evas_launcher
):
    graph_module = import_module("vllm_fl.compilation.graph")
    evas_graph = import_module("vllm_fl.dispatch.backends.vendor.evas.graph")
    launcher = fake_evas_launcher

    called = []
    monkeypatch.setattr(
        launcher, "unpin_graph_modules", lambda: called.append(True), raising=False
    )

    wrapper = object.__new__(evas_graph.LPUGraphWrapper)
    wrapper.concrete_graph_entries = {}
    monkeypatch.setattr(graph_module.GraphWrapper, "_all_instances", [wrapper])
    graph_module.GraphWrapper.clear_all_graphs()
    assert called == [True]


def test_clear_all_graphs_tolerates_missing_unpin_hook(monkeypatch, fake_evas_launcher):
    graph_module = import_module("vllm_fl.compilation.graph")
    evas_graph = import_module("vllm_fl.dispatch.backends.vendor.evas.graph")
    launcher = fake_evas_launcher

    monkeypatch.delattr(launcher, "unpin_graph_modules", raising=False)

    wrapper = object.__new__(evas_graph.LPUGraphWrapper)
    wrapper.concrete_graph_entries = {}
    monkeypatch.setattr(graph_module.GraphWrapper, "_all_instances", [wrapper])
    graph_module.GraphWrapper.clear_all_graphs()  # must not raise


def test_clear_graphs_safely_resets_broken_handle_and_releases_pins(
    monkeypatch, fake_evas_launcher
):
    graph_module = import_module("vllm_fl.compilation.graph")
    evas_graph = import_module("vllm_fl.dispatch.backends.vendor.evas.graph")
    launcher = fake_evas_launcher
    called = []
    monkeypatch.setattr(
        launcher, "unpin_graph_modules", lambda: called.append(True), raising=False
    )

    class _BrokenGraph:
        def reset(self):
            raise RuntimeError("evError_t=2058")

    broken = _BrokenGraph()
    wrapper = object.__new__(evas_graph.LPUGraphWrapper)
    wrapper.concrete_graph_entries = {object(): SimpleNamespace(graph=broken)}
    before = len(evas_graph._BROKEN_LPU_GRAPHS)

    wrapper.clear_graphs()

    assert wrapper.concrete_graph_entries == {}
    assert len(evas_graph._BROKEN_LPU_GRAPHS) == before + 1
    assert evas_graph._BROKEN_LPU_GRAPHS[-1] is broken
    assert called == [True]
    assert graph_module.GraphWrapper is not None


def test_wrapper_capture_failure_aborts_pending_handles(monkeypatch):
    from contextlib import nullcontext

    graph_wrapper = import_module("vllm_fl.dispatch.backends.vendor.evas.graph_wrapper")
    evas_graph = import_module("vllm_fl.dispatch.backends.vendor.evas.graph")

    class _Handle:
        def __init__(self):
            self.begins = 0
            self.resets = 0

        def capture_begin(self, pool=None):
            self.begins += 1

        def capture_end(self):
            pass

        def reset(self):
            self.resets += 1

    handles = []

    def factory():
        handle = _Handle()
        handles.append(handle)
        return handle

    def fail_runnable(*_args, **_kwargs):
        raise RuntimeError("capture failed")

    def graph_type_factory():
        return factory

    def capture_stream():
        return object()

    wrapper = object.__new__(evas_graph.LPUGraphWrapper)
    wrapper.runnable = fail_runnable
    wrapper.is_debugging_mode = False
    wrapper.runtime_mode = SimpleNamespace(name="FULL")
    wrapper.cudagraph_options = SimpleNamespace(
        debug_log_enable=False, gc_disable=False, weak_ref_output=False
    )
    wrapper.graph_pool = None
    wrapper.graph_runtime = None
    wrapper._graph_type = graph_type_factory
    wrapper._warmup_and_find_layer_list = lambda *_args, **_kwargs: None
    monkeypatch.setattr(
        graph_wrapper, "validate_cudagraph_capturing_enabled", lambda: None
    )
    monkeypatch.setattr(graph_wrapper, "_graph_capture_stream", capture_stream)
    monkeypatch.setattr(graph_wrapper, "set_graph_pool_id", lambda *_args: None)
    monkeypatch.setattr(
        graph_wrapper,
        "current_platform",
        SimpleNamespace(
            torch_device_fn=SimpleNamespace(
                synchronize=lambda: None,
                empty_cache=lambda: None,
                stream=lambda _stream: nullcontext(),
            ),
            graph_pool_handle=lambda: 0,
        ),
    )
    entry = SimpleNamespace(batch_descriptor="probe")

    with pytest.raises(RuntimeError, match="capture failed"):
        wrapper._capture_graph(entry, (), {})

    assert len(handles) == 1
    assert handles[0].begins == 1
    assert handles[0].resets == 1
    assert not hasattr(entry, "graph")


@pytest.fixture
def evas_graph(monkeypatch):
    # This regression exercises V2. Bypass the unrelated V1 wrapper, whose
    # import selects a device graph backend even on a CPU-only host.
    shared = ModuleType("vllm_fl.compilation.graph")
    shared.GraphWrapper = object
    shared._graph_capture_stream = lambda: None
    path = (
        Path(__file__).resolve().parents[2]
        / "vllm_fl/dispatch/backends/vendor/evas/graph.py"
    )
    spec = spec_from_file_location("_evas_graph_bucket_outputs", path)
    module = module_from_spec(spec)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, shared.__name__, shared)
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("output_kind", ["hidden", "aux", "intermediate"])
@pytest.mark.parametrize("keep_next_bucket", [False, True])
def test_first_dropped_bucket_releases_outputs(
    evas_graph, monkeypatch, output_kind, keep_next_bucket
):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.sequence import IntermediateTensors
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.is_global_first_rank", lambda: False
    )
    monkeypatch.setattr(
        "vllm.forward_context.set_forward_context",
        lambda *args, **kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.cudagraph_utils.prepare_inputs_to_capture",
        lambda *args, **kwargs: (None, None),
    )
    manager = object.__new__(evas_graph._make_evas_model_graph_manager_cls())
    manager.device = "cpu"
    manager._evas_layers_per_seg = 4
    dropped = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    kept = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1, uniform_token_count=1
    )
    descs = [dropped, kept] if keep_next_bucket else [dropped]
    manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    manager._capture_descs = {CUDAGraphMode.FULL: descs}
    manager._max_full_descs_to_capture = None
    manager._candidates = {(d.num_tokens, 0): [d] for d in descs}
    manager.graphs = {}
    manager.is_first_pp_rank = True
    manager.is_last_pp_rank = output_kind != "intermediate"
    manager.hidden_states = None
    manager.aux_hidden_states = []
    manager.intermediate_tensors = None
    manager._desc_hidden_states = {}
    manager._desc_aux_hidden_states = {}
    manager._desc_intermediate_tensors = {}
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1)
    )
    outputs = (
        manager._desc_hidden_states,
        manager._desc_aux_hidden_states,
        manager._desc_intermediate_tensors,
    )

    class _DummySegmented:
        def __init__(self, graphs):
            self.graphs = list(graphs)
            self._replays = 0

        def reset(self):
            self.graphs.clear()

    discarded_refs = []
    kept_graph = _DummySegmented([object()])

    def model(input_ids, **kwargs):
        hidden = torch.ones((len(input_ids), 2), device="cpu")
        if output_kind == "intermediate":
            return IntermediateTensors({"hidden_states": hidden})
        if output_kind == "aux":
            return hidden, [hidden + 1]
        return hidden

    def finish_capture(desc, _target_list, create_forward_fn, _layers_per_seg):
        create_forward_fn(desc, warmup=False)(CUDAGraphMode.NONE)
        if desc == dropped:
            if output_kind == "intermediate":
                inter = manager._desc_intermediate_tensors[desc]
                discarded_refs.extend((ref(inter), ref(inter["hidden_states"])))
            else:
                discarded_refs.append(ref(manager._desc_hidden_states[desc]))
                if output_kind == "aux":
                    discarded_refs.append(ref(manager._desc_aux_hidden_states[desc][0]))
            return _DummySegmented([object()])
        return kept_graph

    monkeypatch.setattr(manager, "_capture_segmented_desc", finish_capture)
    monkeypatch.setattr(
        manager,
        "_launch_segmented_graph",
        lambda segmented: (
            (True, RuntimeError("evError_t=2057"))
            if segmented.graphs is not kept_graph.graphs
            else (False, None)
        ),
    )
    monkeypatch.setattr(evas_graph, "_unpin_evas_graph_caches", lambda: None)
    monkeypatch.setattr(
        evas_graph, "compilation_counter", SimpleNamespace(num_cudagraph_captured=0)
    )
    platform_stub = SimpleNamespace(
        torch_device_fn=SimpleNamespace(synchronize=lambda: None)
    )
    monkeypatch.setattr(evas_graph, "current_platform", platform_stub)

    manager.capture(
        model,
        SimpleNamespace(prepare_dummy_inputs=lambda *_: {}),
        SimpleNamespace(
            input_ids=torch.arange(8),
            positions=torch.arange(8),
            is_padding=torch.zeros(8, dtype=torch.bool),
        ),
        None,
        None,
        None,
        None,
        use_aux_hidden_state_outputs=output_kind == "aux",
    )

    assert (8, 0) not in manager._candidates
    assert all(dropped not in mapping for mapping in outputs)
    assert all(output_ref() is None for output_ref in discarded_refs)
    assert manager.graphs == ({kept: kept_graph} if keep_next_bucket else {})
    assert manager.hidden_states is outputs[0].get(kept)
    if keep_next_bucket and output_kind == "aux":
        assert manager.aux_hidden_states is outputs[1][kept]
    else:
        assert manager.aux_hidden_states == []
    assert manager.intermediate_tensors is outputs[2].get(kept)


def _make_capture_manager(evas_graph, monkeypatch, descs):
    from vllm.config.compilation import CUDAGraphMode

    monkeypatch.setattr(
        "vllm.distributed.parallel_state.is_global_first_rank", lambda: False
    )
    monkeypatch.setattr(
        "vllm.forward_context.set_forward_context",
        lambda *args, **kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.cudagraph_utils.prepare_inputs_to_capture",
        lambda *args, **kwargs: (None, None),
    )
    monkeypatch.setattr(evas_graph, "_unpin_evas_graph_caches", lambda: None)
    monkeypatch.setattr(
        evas_graph, "compilation_counter", SimpleNamespace(num_cudagraph_captured=0)
    )
    platform_stub = SimpleNamespace(
        torch_device_fn=SimpleNamespace(synchronize=lambda: None)
    )
    monkeypatch.setattr(evas_graph, "current_platform", platform_stub)
    manager = object.__new__(evas_graph._make_evas_model_graph_manager_cls())
    manager.device = "cpu"
    manager._evas_layers_per_seg = 4
    manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    manager._capture_descs = {CUDAGraphMode.FULL: descs}
    manager._max_full_descs_to_capture = None
    manager._candidates = {(d.num_tokens, 0): [d] for d in descs}
    manager.graphs = {}
    manager.is_first_pp_rank = True
    manager.is_last_pp_rank = True
    manager.hidden_states = None
    manager.aux_hidden_states = []
    manager.intermediate_tensors = None
    manager._desc_hidden_states = {}
    manager._desc_aux_hidden_states = {}
    manager._desc_intermediate_tensors = {}
    manager.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1)
    )
    return manager


class _DummySegmented:
    def __init__(self, graphs):
        self.graphs = list(graphs)
        self._replays = 0
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.graphs.clear()


def _run_capture(manager):
    return manager.capture(
        lambda input_ids, **kwargs: torch.ones((len(input_ids), 2)),
        SimpleNamespace(prepare_dummy_inputs=lambda *_: {}),
        SimpleNamespace(
            input_ids=torch.arange(8),
            positions=torch.arange(8),
            is_padding=torch.zeros(8, dtype=torch.bool),
        ),
        None,
        None,
        None,
        None,
    )


def test_capture_fatal_peer_vote_terminates_before_upload(evas_graph, monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    next_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1, uniform_token_count=1
    )
    manager = _make_capture_manager(evas_graph, monkeypatch, [desc, next_desc])
    segmented = _DummySegmented([object()])
    votes = iter(
        [
            (1, 0, 0, 0),  # warmup ok
            (0, 0, 0, 1),  # peer reported a fatal capture failure
        ]
    )
    launched = []
    captured = []
    monkeypatch.setattr(manager, "_tp_vote", lambda status: next(votes))
    monkeypatch.setattr(
        manager,
        "_capture_segmented_desc",
        lambda _desc, *args: captured.append(_desc) or segmented,
    )
    monkeypatch.setattr(
        manager,
        "_launch_segmented_graph",
        lambda _segmented: launched.append(True) or (False, None),
    )

    with pytest.raises(RuntimeError, match="aborted during capture"):
        _run_capture(manager)
    assert captured == [desc]
    assert launched == []
    assert manager.graphs == {}


def test_capture_retry_is_coordinated_across_ranks(evas_graph, monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    manager = _make_capture_manager(evas_graph, monkeypatch, [desc])
    seen_layers = []
    segmented = _DummySegmented([object()])

    def fake_capture(_desc, _target_list, _create_forward_fn, layers_per_seg):
        seen_layers.append(layers_per_seg)
        if len(seen_layers) == 1:
            raise evas_graph._CaptureRetry()
        return segmented

    votes = iter(
        [
            (1, 0, 0, 0),  # warmup ok
            (0, 0, 2, 0),  # one rank hit the node limit; retry together
            (1, 0, 0, 0),  # capture ok at the smaller segment size
            (1, 0, 0, 0),  # launch ok
            (1, 0, 0, 0),  # synchronize ok
        ]
    )
    monkeypatch.setattr(manager, "_tp_vote", lambda status: next(votes))
    monkeypatch.setattr(manager, "_capture_segmented_desc", fake_capture)
    monkeypatch.setattr(
        manager, "_launch_segmented_graph", lambda _segmented: (False, None)
    )

    _run_capture(manager)
    assert seen_layers == [4, 3]
    assert manager._evas_layers_per_seg == 3
    assert manager.graphs == {desc: segmented}


def test_capture_asymmetric_upload_drop_is_fatal(evas_graph, monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    manager = _make_capture_manager(evas_graph, monkeypatch, [desc])
    segmented = _DummySegmented([object()])
    votes = iter(
        [
            (1, 0, 0, 0),  # warmup ok
            (1, 0, 0, 0),  # capture ok
            (1, 1, 0, 0),  # local upload failed but a peer launched
        ]
    )
    monkeypatch.setattr(manager, "_tp_vote", lambda status: next(votes))
    monkeypatch.setattr(manager, "_capture_segmented_desc", lambda *args: segmented)
    monkeypatch.setattr(
        manager,
        "_launch_segmented_graph",
        lambda _segmented: (True, RuntimeError("evError_t=2057")),
    )

    with pytest.raises(RuntimeError, match="2057"):
        _run_capture(manager)
    assert segmented.resets == 1
    assert manager.graphs == {}


def test_capture_mixed_upload_drop_reports_mixed_votes(evas_graph, monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    manager = _make_capture_manager(evas_graph, monkeypatch, [desc])
    segmented = _DummySegmented([object()])
    votes = iter(
        [
            (1, 0, 0, 0),  # warmup ok
            (1, 0, 0, 0),  # capture ok
            (1, 1, 0, 0),  # local rank launched while a peer dropped
        ]
    )
    monkeypatch.setattr(manager, "_tp_vote", lambda status: next(votes))
    monkeypatch.setattr(manager, "_capture_segmented_desc", lambda *args: segmented)
    monkeypatch.setattr(
        manager, "_launch_segmented_graph", lambda _segmented: (False, None)
    )

    with pytest.raises(RuntimeError, match="mixed drop/launch"):
        _run_capture(manager)
    assert segmented.resets == 1
    assert manager.graphs == {}


def test_capture_sync_failure_is_voted_fatal(evas_graph, monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    manager = _make_capture_manager(evas_graph, monkeypatch, [desc])
    segmented = _DummySegmented([object()])
    votes = iter(
        [
            (1, 0, 0, 0),  # warmup ok
            (1, 0, 0, 0),  # capture ok
            (1, 0, 0, 0),  # launch ok
            (0, 0, 0, 2),  # synchronize failed on both ranks
        ]
    )
    sync_calls = []

    def fake_sync():
        sync_calls.append(True)
        if len(sync_calls) > 1:
            raise RuntimeError("device lost during upload sync")

    platform_stub = SimpleNamespace(
        torch_device_fn=SimpleNamespace(synchronize=fake_sync)
    )
    monkeypatch.setattr(evas_graph, "current_platform", platform_stub)
    monkeypatch.setattr(manager, "_tp_vote", lambda status: next(votes))
    monkeypatch.setattr(manager, "_capture_segmented_desc", lambda *args: segmented)
    monkeypatch.setattr(
        manager, "_launch_segmented_graph", lambda _segmented: (False, None)
    )

    with pytest.raises(RuntimeError, match="device lost"):
        _run_capture(manager)
    assert segmented.resets == 1
    assert manager.graphs == {}


class _FatalBase(BaseException):
    pass


@pytest.mark.parametrize("exc_type", [RuntimeError, _FatalBase])
def test_capture_failure_drops_buffers_and_votes_before_upload(
    evas_graph, monkeypatch, exc_type
):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    manager = _make_capture_manager(evas_graph, monkeypatch, [desc])
    votes = iter(
        [
            (1, 0, 0, 0),  # warmup ok
            (0, 0, 0, 1),  # local capture failure reported as fatal
        ]
    )

    def fake_capture(_desc, _target_list, create_forward_fn, _layers_per_seg):
        create_forward_fn(_desc, warmup=False)(CUDAGraphMode.NONE)
        assert manager._desc_hidden_states
        raise exc_type("capture exploded")

    launched = []
    monkeypatch.setattr(manager, "_tp_vote", lambda status: next(votes))
    monkeypatch.setattr(manager, "_capture_segmented_desc", fake_capture)
    monkeypatch.setattr(
        manager,
        "_launch_segmented_graph",
        lambda _segmented: launched.append(True) or (False, None),
    )

    with pytest.raises(exc_type, match="capture exploded"):
        _run_capture(manager)
    assert launched == []
    assert manager.graphs == {}
    assert manager._desc_hidden_states == {}
    assert manager._desc_aux_hidden_states == {}
    assert manager._desc_intermediate_tensors == {}
    assert manager.hidden_states is None
    assert manager.aux_hidden_states == []
    assert manager.intermediate_tensors is None


def test_capture_peer_fatal_resets_local_segmented_graph(evas_graph, monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    manager = _make_capture_manager(evas_graph, monkeypatch, [desc])
    segmented = _DummySegmented([object()])
    votes = iter(
        [
            (1, 0, 0, 0),  # warmup ok
            (0, 0, 0, 1),  # capture peer reported fatal
        ]
    )
    launched = []
    monkeypatch.setattr(manager, "_tp_vote", lambda status: next(votes))
    monkeypatch.setattr(manager, "_capture_segmented_desc", lambda *_args: segmented)
    monkeypatch.setattr(
        manager,
        "_launch_segmented_graph",
        lambda _segmented: launched.append(True) or (False, None),
    )

    with pytest.raises(RuntimeError, match="aborted during capture"):
        _run_capture(manager)
    assert segmented.resets == 1
    assert launched == []
    assert manager.graphs == {}


def test_release_graphs_clears_output_buffers_and_pins(evas_graph, monkeypatch):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )

    class _Graph:
        def __init__(self):
            self.resets = 0

        def reset(self):
            self.resets += 1

    graph = _Graph()
    manager = object.__new__(evas_graph._make_evas_model_graph_manager_cls())
    manager.graphs = {desc: graph}
    manager._graphs_captured = True
    manager.breakable_cg_runner = None
    manager.is_last_pp_rank = True
    manager.use_aux_hidden_state_outputs = False
    hidden = torch.zeros((8, 2))
    aux = torch.zeros((8, 2))
    manager.hidden_states = hidden
    manager.aux_hidden_states = [aux]
    manager.intermediate_tensors = None
    manager._desc_hidden_states = {desc: hidden}
    manager._desc_aux_hidden_states = {desc: [aux]}
    manager._desc_intermediate_tensors = {desc: object()}
    pins = []
    monkeypatch.setattr(
        evas_graph, "_unpin_evas_graph_caches", lambda: pins.append(True)
    )

    manager.release_graphs()

    assert graph.resets == 1
    assert manager.graphs == {}
    assert manager._desc_hidden_states == {}
    assert manager._desc_aux_hidden_states == {}
    assert manager._desc_intermediate_tensors == {}
    assert manager.hidden_states is None
    assert manager.aux_hidden_states == []
    assert manager.intermediate_tensors is None
    assert pins == [True]
