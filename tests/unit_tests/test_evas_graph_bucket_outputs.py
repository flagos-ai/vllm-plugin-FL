# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU regression for ownership of outputs from dropped EVAS V2 graph buckets."""

import sys
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from weakref import ref

import pytest
import torch


@pytest.fixture
def evas_graph(monkeypatch):
    # This regression exercises V2. Bypass the unrelated V1 wrapper, whose
    # import selects a device graph backend even on a CPU-only host.
    shared = ModuleType("vllm_fl.compilation.graph")
    shared.GraphWrapper = object
    shared.validate_cudagraph_capturing_enabled = None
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
    monkeypatch.setattr(
        evas_graph,
        "current_platform",
        SimpleNamespace(torch_device_fn=SimpleNamespace(synchronize=lambda: None)),
    )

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
    monkeypatch.setattr(
        evas_graph,
        "current_platform",
        SimpleNamespace(torch_device_fn=SimpleNamespace(synchronize=lambda: None)),
    )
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

    monkeypatch.setattr(
        evas_graph,
        "current_platform",
        SimpleNamespace(torch_device_fn=SimpleNamespace(synchronize=fake_sync)),
    )
    monkeypatch.setattr(manager, "_tp_vote", lambda status: next(votes))
    monkeypatch.setattr(manager, "_capture_segmented_desc", lambda *args: segmented)
    monkeypatch.setattr(
        manager, "_launch_segmented_graph", lambda _segmented: (False, None)
    )

    with pytest.raises(RuntimeError, match="device lost"):
        _run_capture(manager)
    assert segmented.resets == 1
    assert manager.graphs == {}
