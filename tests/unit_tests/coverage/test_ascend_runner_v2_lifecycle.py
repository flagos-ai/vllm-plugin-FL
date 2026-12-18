# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU lifecycle checks for the Ascend V2 model runner adapter.

``GPUModelRunnerFLV2`` is loaded standalone via AST extraction with a
recording stand-in for the upstream ``GPUModelRunner`` base, so the NPU
stack is never imported. This file pins the lifecycle contracts that the
phase and block-operation tests leave unverified:

* ``__init__`` rejection gates: non-NPU devices, unsupported cudagraph
  modes and the dense-hybrid cache combined with a KV-transfer config.
* ``shutdown`` and ``profile_cudagraph_memory`` cleanup ordering: graph
  release, block-plane/manager-view clearing, zeroer reset and the
  graph-params registry release.
* ``update_requests`` skips block-table appends for requests whose
  ``new_block_ids`` is ``None``.
"""

import ast
import io
import logging
import sys
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]

_RUNNER_SOURCE = "vllm_fl/dispatch/backends/vendor/ascend/worker/model_runner_v2.py"
_UNDER_TEST = "ascend_runner_v2_lifecycle_under_test"


def _load_definitions(relative_path, names, namespace):
    source = (ROOT / relative_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected = [node for node in tree.body if getattr(node, "name", None) in names]
    assert len(selected) == len(names)
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *selected], type_ignores=[])
    )
    exec(compile(module, relative_path, "exec"), namespace)
    return namespace


class _GraphMode(Enum):
    """Cudagraph mode stub carrying the values the adapter gate checks."""

    NONE = 0
    FULL_DECODE_ONLY = 1
    PIECEWISE = 2
    FULL = 3


class _RecordingBase:
    """Recording stand-in for the upstream ``GPUModelRunner``."""

    def __init__(self, vllm_config=None, device=None):
        self.base_init_args = (vllm_config, device)
        # The adapter must seed its Ascend state before the upstream
        # constructor runs.
        has_planes = hasattr(self, "_ascend_block_planes")
        has_views = hasattr(self, "_ascend_manager_views")
        self.base_saw_ascend_state = has_planes and has_views
        self.event_log = []
        self.profile_result = None
        self.profile_error = None

    def shutdown(self):
        self.event_log.append("base.shutdown")

    def profile_cudagraph_memory(self):
        self.event_log.append("base.profile")
        if self.profile_error is not None:
            raise self.profile_error
        return self.profile_result


class _StubAscendGraphManager:
    """Graph manager stand-in recording its release into an event log."""

    def __init__(self, events):
        self.events = events

    def release_graphs(self):
        self.events.append("release_graphs")


class _RecordingList(list):
    """List stand-in that logs ``clear()`` into a shared event log."""

    def __init__(self, events, tag, items=()):
        super().__init__(items)
        self.events = events
        self.tag = tag

    def clear(self):
        self.events.append(self.tag)
        super().clear()


class _RecordingDict(dict):
    """Dict stand-in that logs ``clear()`` into a shared event log."""

    def __init__(self, events, tag):
        super().__init__()
        self.events = events
        self.tag = tag

    def clear(self):
        self.events.append(self.tag)
        super().clear()


@contextmanager
def _captured_logger(logger):
    """Capture a standalone logger's output on a temporary stream handler."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)


def _runner_config(
    *,
    cudagraph_mode=_GraphMode.FULL_DECODE_ONLY,
    dense_hybrid=False,
    kv_transfer_config=None,
):
    return SimpleNamespace(
        use_v2_model_runner=True,
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
        model_config=SimpleNamespace(dense_hybrid_cache=dense_hybrid),
        kv_transfer_config=kv_transfer_config,
    )


def _bare_runner(cls):
    """Build an adapter instance bypassing ``__init__``."""
    return object.__new__(cls)


@pytest.fixture(autouse=True)
def graph_params_registry(monkeypatch):
    """Satisfy the runner's runtime graph-params import with a stub module.

    ``profile_cudagraph_memory`` imports ``clear_graph_params`` inside its
    cleanup block. Registering a leaf stub in ``sys.modules`` resolves
    that import without loading the real plugin package; monkeypatch
    restores the previous ``sys.modules`` entry afterwards.
    """
    calls = []
    module = ModuleType("vllm_fl.compilation.graph_params")
    module.clear_graph_params = lambda: calls.append("clear_graph_params")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls


@pytest.fixture
def runner_v2():
    calls = SimpleNamespace(hybrid_checks=[], zero_calls=[], copy_calls=[])

    def uses_dense_hybrid_cache(model_config):
        calls.hybrid_checks.append(model_config)
        return model_config.dense_hybrid_cache

    def zero_block_planes(planes, block_ids):
        calls.zero_calls.append((planes, block_ids))

    def copy_block_planes(planes, block_copies):
        calls.copy_calls.append((planes, block_copies))

    logger = logging.Logger("vllm.ascend.model_runner_v2", level=logging.INFO)
    namespace = {
        "__name__": _UNDER_TEST,
        "np": np,
        "CUDAGraphMode": _GraphMode,
        "GPUModelRunner": _RecordingBase,
        "AscendModelGraphManager": _StubAscendGraphManager,
        "uses_dense_hybrid_cache": uses_dense_hybrid_cache,
        "zero_block_planes": zero_block_planes,
        "copy_block_planes": copy_block_planes,
        "logger": logger,
    }
    _load_definitions(_RUNNER_SOURCE, {"GPUModelRunnerFLV2"}, namespace)
    return SimpleNamespace(
        cls=namespace["GPUModelRunnerFLV2"], calls=calls, logger=logger
    )


def test_init_rejects_non_npu_device(runner_v2):
    config = _runner_config()

    with pytest.raises(ValueError, match="is the Ascend V2 adapter"):
        runner_v2.cls(config, SimpleNamespace(type="cuda"))

    # The device gate fires before any cache-layout probing.
    assert runner_v2.calls.hybrid_checks == []


@pytest.mark.parametrize("mode", [_GraphMode.PIECEWISE, _GraphMode.FULL])
def test_init_rejects_unsupported_cudagraph_mode(runner_v2, mode):
    config = _runner_config(cudagraph_mode=mode)

    with pytest.raises(NotImplementedError, match="NONE/FULL_DECODE_ONLY graphs"):
        runner_v2.cls(config, SimpleNamespace(type="npu"))

    assert runner_v2.calls.hybrid_checks == []


@pytest.mark.parametrize(
    ("dense_hybrid", "has_transfer", "expects_error"),
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_init_gates_hybrid_cache_behind_kv_transfer_config(
    runner_v2, dense_hybrid, has_transfer, expects_error
):
    config = _runner_config(
        dense_hybrid=dense_hybrid,
        kv_transfer_config=object() if has_transfer else None,
    )
    device = SimpleNamespace(type="npu")

    if expects_error:
        with pytest.raises(NotImplementedError, match="dense hybrid KV transfer"):
            runner_v2.cls(config, device)
    else:
        with _captured_logger(runner_v2.logger) as stream:
            runner = runner_v2.cls(config, device)
        assert runner.base_init_args == (config, device)
        assert runner.base_saw_ascend_state is True
        assert runner._ascend_manager_views == {}
        assert runner._ascend_block_planes == []
        assert stream.getvalue() == (
            f"Ascend model runner V2 active: {_UNDER_TEST}.GPUModelRunnerFLV2\n"
        )

    assert runner_v2.calls.hybrid_checks == [config.model_config]


@pytest.mark.parametrize(
    "ascend_manager", [True, False], ids=["ascend-manager", "foreign-manager"]
)
def test_shutdown_releases_graphs_before_clearing_ascend_state(
    runner_v2, ascend_manager
):
    events = []
    runner = _bare_runner(runner_v2.cls)
    runner.event_log = events
    runner.cudagraph_manager = (
        _StubAscendGraphManager(events) if ascend_manager else object()
    )
    runner._ascend_block_planes = _RecordingList(events, "planes.clear", [11, 22])
    views = _RecordingDict(events, "views.clear")
    views["attn"] = object()
    runner._ascend_manager_views = views
    runner.kv_block_zeroer = object()

    runner.shutdown()

    prefix = ["release_graphs"] if ascend_manager else []
    assert events == [*prefix, "planes.clear", "views.clear", "base.shutdown"]
    assert runner._ascend_block_planes == []
    assert runner._ascend_manager_views == {}
    assert runner.kv_block_zeroer is None


def test_profile_cudagraph_memory_skips_cleanup_for_none_mode(
    runner_v2, graph_params_registry
):
    events = []
    runner = _bare_runner(runner_v2.cls)
    runner.event_log = events
    runner.compilation_config = SimpleNamespace(cudagraph_mode=_GraphMode.NONE)
    runner.profile_result = 4242
    runner.profile_error = None
    planes = _RecordingList(events, "planes.clear", [1, 2])
    views = _RecordingDict(events, "views.clear")
    views["attn"] = object()
    runner._ascend_block_planes = planes
    runner._ascend_manager_views = views
    zeroer = object()
    runner.kv_block_zeroer = zeroer

    assert runner.profile_cudagraph_memory() == 4242

    # The NONE fast path returns straight from the base without cleanup.
    assert events == ["base.profile"]
    assert planes == [1, 2]
    assert list(views) == ["attn"]
    assert runner.kv_block_zeroer is zeroer
    assert graph_params_registry == []


@pytest.mark.parametrize(
    "base_error",
    [None, RuntimeError("profiling exploded")],
    ids=["base-returns", "base-fails"],
)
def test_profile_cudagraph_memory_clears_ascend_state_after_profiling(
    runner_v2, graph_params_registry, base_error
):
    events = []
    runner = _bare_runner(runner_v2.cls)
    runner.event_log = events
    runner.compilation_config = SimpleNamespace(
        cudagraph_mode=_GraphMode.FULL_DECODE_ONLY
    )
    runner.profile_result = 4242
    runner.profile_error = base_error
    runner._ascend_block_planes = _RecordingList(events, "planes.clear", [1, 2])
    views = _RecordingDict(events, "views.clear")
    views["attn"] = object()
    runner._ascend_manager_views = views
    runner.kv_block_zeroer = object()

    if base_error is None:
        assert runner.profile_cudagraph_memory() == 4242
    else:
        with pytest.raises(RuntimeError, match="profiling exploded"):
            runner.profile_cudagraph_memory()

    # The finally block clears views first, then planes, resets the zeroer
    # and finally releases the graph-params registry after the base call.
    assert events == ["base.profile", "views.clear", "planes.clear"]
    assert runner._ascend_block_planes == []
    assert runner._ascend_manager_views == {}
    assert runner.kv_block_zeroer is None
    assert graph_params_registry == ["clear_graph_params"]


def test_update_requests_skips_append_when_new_block_ids_is_none(runner_v2):
    runner = _bare_runner(runner_v2.cls)
    computed = np.array([5, 0, 3], dtype=np.int32)
    runner.req_states = SimpleNamespace(
        req_id_to_index={"r0": 0, "r2": 2},
        num_computed_tokens_np=computed,
        prefill_len=SimpleNamespace(np=np.array([12, 5, 3], dtype=np.int32)),
        num_computed_prefill_tokens=np.zeros(3, dtype=np.int32),
    )
    appended = []
    runner.block_tables = SimpleNamespace(
        append_block_ids=lambda *args, **kwargs: appended.append((args, kwargs))
    )
    runner._ascend_block_planes = []
    output = SimpleNamespace(
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["r0", "r2"],
            num_computed_tokens=[9, 1],
            new_block_ids=[None, ([6, 7],)],
        ),
        new_block_ids_to_zero=[],
        kv_cache_block_copies=[],
    )

    runner.update_requests(output)

    # Only the request carrying block ids reaches the block tables, while
    # the None entry neither appends nor aborts the remaining updates.
    assert appended == [((2, ([6, 7],)), {"overwrite": False})]
    assert computed.tolist() == [9, 0, 1]
    assert runner.req_states.num_computed_prefill_tokens.tolist() == [9, 0, 1]
    assert runner_v2.calls.zero_calls == []
    assert runner_v2.calls.copy_calls == []
