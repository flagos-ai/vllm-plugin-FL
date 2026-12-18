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
    discarded_refs = []
    kept_graph = object()

    def model(input_ids, **kwargs):
        hidden = torch.ones((len(input_ids), 2), device="cpu")
        if output_kind == "intermediate":
            return IntermediateTensors({"hidden_states": hidden})
        if output_kind == "aux":
            return hidden, [hidden + 1]
        return hidden

    def finish_capture(desc, _target_list, create_forward_fn):
        create_forward_fn(desc, warmup=False)(CUDAGraphMode.NONE)
        if desc == dropped:
            if output_kind == "intermediate":
                inter = manager._desc_intermediate_tensors[desc]
                discarded_refs.extend((ref(inter), ref(inter["hidden_states"])))
            else:
                discarded_refs.append(ref(manager._desc_hidden_states[desc]))
                if output_kind == "aux":
                    discarded_refs.append(ref(manager._desc_aux_hidden_states[desc][0]))
            return None  # Simulate a failed TaskMem pre-upload.
        return kept_graph

    monkeypatch.setattr(manager, "_capture_segmented_desc", finish_capture)
    monkeypatch.setattr(
        manager, "_all_ranks_drop_bucket", lambda local_failed: local_failed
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
