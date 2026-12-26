# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU graph handle lifecycle and per-descriptor output buffer ownership.

The tracker is the single owner of every ``torch.lpu.LPUGraph`` handle created
during a capture attempt.  It moves handles from ``pending`` to ``captured``
only after ``capture_end`` succeeds, resets failed handles immediately, and
aborts an entire attempt in reverse-independent reset order so a retry starts
from a clean state.

Each captured batch descriptor also keeps its own hidden/aux/intermediate
buffers so replay preserves the LPU double-die layout and exact shape.  This
module owns creation, write-back, drop and full release of those buffers
together with the manager-level fallback references that may alias the first
bucket.
"""

from __future__ import annotations

import ctypes
from contextlib import suppress
from typing import Any

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


class _CaptureRetry(Exception):
    """Request a coordinated capture retry with fewer layers per segment."""


# Broken torch.lpu.LPUGraph handles whose explicit reset() already raised
# (e.g. evError_t=2058 after a failed TaskMem upload).  Keep a reference alive
# for process lifetime so CPython never runs C++ LPUGraph::~LPUGraph(), which
# calls reset() again without catching exceptions and triggers std::terminate().
_BROKEN_LPU_GRAPHS: list[Any] = []


def _safe_reset_graph(
    graph: Any,
    *,
    _broken: list[Any] = _BROKEN_LPU_GRAPHS,
    _py_incref=ctypes.pythonapi.Py_IncRef,
    _py_object=ctypes.py_object,
) -> None:
    try:
        graph.reset()
    except Exception as exc:
        if logger is not None:
            try:
                logger.warning(
                    "EVAS LPUGraph.reset() failed (%s); retaining handle to avoid "
                    "C++ destructor abort",
                    exc,
                )
            except Exception:
                # Best-effort diagnostics; reset already failed.
                pass
        _broken.append(graph)
        # Keep refcount > 0 across Py_FinalizeEx module teardown so CPython
        # never invokes C++ LPUGraph::~LPUGraph() on a broken handle (which
        # calls reset() without catching exceptions and triggers std::terminate).
        try:
            _py_incref(_py_object(graph))
        except Exception:
            # Best-effort refcount pin; never mask the original reset failure.
            pass


class _GraphHandleTracker:
    """Track LPUGraph handles across one capture attempt.

    A handle is ``pending`` between ``capture_begin`` and a successful
    ``capture_end``.  Tracking it while pending closes the last-segment hole:
    if ``capture_end`` raises (node-limit 2050, driver error), the handle never
    reaches the captured list, so without the pending set nothing would reset
    it.  ``rotate`` finishes the current segment and starts the next one;
    ``abort`` resets both lists, so a failed or retried attempt never leaves a
    captured or half-captured handle alive.
    """

    def __init__(self, graph_cls: Any = None, pool: Any = None) -> None:
        self.pending: list[Any] = []
        self.captured: list[Any] = []
        self.current: Any = None
        self._graph_cls = graph_cls
        self._pool = pool

    def begin(self, graph: Any = None) -> Any:
        if graph is None:
            if self._graph_cls is None:
                raise RuntimeError("EVAS graph handle tracker has no graph class")
            graph = self._graph_cls()
        self.pending.append(graph)
        self.current = graph
        return graph

    def start_segment(self) -> Any:
        """Create and start capture for the first/next segment handle."""
        graph = self.begin()
        try:
            graph.capture_begin(pool=self._pool)
        except BaseException:
            self._discard(graph)
            raise
        return graph

    def finish(self, graph: Any, succeeded: bool) -> None:
        """Close the current segment; reset it when capture did not complete."""
        if self.current is graph:
            self.current = None
        if succeeded:
            try:
                graph.capture_end()
            except BaseException:
                self._discard(graph)
                raise
            self._forget(graph)
            self.captured.append(graph)
            return
        try:
            with suppress(Exception):
                graph.capture_end()
        finally:
            self._discard(graph)

    def finish_current(self, succeeded: bool) -> Any:
        """Finish the active segment, clearing the active slot first."""
        graph = self.current
        self.current = None
        if graph is not None:
            self.finish(graph, succeeded)
        return graph

    def rotate(self) -> Any:
        """Finish the active segment and start the next split boundary."""
        self.finish_current(succeeded=True)
        return self.start_segment()

    def _forget(self, graph: Any) -> None:
        with suppress(ValueError):
            self.pending.remove(graph)

    def _discard(self, graph: Any) -> None:
        if self.current is graph:
            self.current = None
        self._forget(graph)
        _safe_reset_graph(graph)

    def abort(self) -> None:
        """Reset every pending/captured handle from this capture attempt."""
        self.current = None
        seen: set[int] = set()
        for graph in [*self.captured, *self.pending]:
            ident = id(graph)
            if ident in seen:
                continue
            seen.add(ident)
            _safe_reset_graph(graph)
        self.captured.clear()
        self.pending.clear()

    def detach_captured(self, descriptor: Any = None) -> _SegmentedLPUGraph:
        """Transfer captured handles into a segmented graph wrapper."""
        graphs, self.captured = self.captured, []
        return _SegmentedLPUGraph(graphs, descriptor=descriptor)


class _EagerFallbackGraph:
    """Sentinel installed when EVAS TaskMem cannot upload another LPUGraph."""

    def reset(self) -> None:
        pass


class _SegmentedLPUGraph:
    """Ordered sequence of ``torch.lpu.LPUGraph`` segments replayed as one unit."""

    def __init__(self, graphs: list[Any], descriptor: Any = None) -> None:
        self.graphs = graphs
        self.descriptor = descriptor
        self._replays = 0
        self._launched_segments = 0

    def replay(self) -> None:
        self._replays += 1
        self._launched_segments = 0
        for idx, graph in enumerate(self.graphs):
            try:
                graph.replay()
            except Exception as exc:
                import torch

                lpu = getattr(torch, "lpu", None)
                mem_msg = ""
                if lpu is not None:
                    with suppress(Exception):
                        free_b, total_b = lpu.mem_get_info()
                        alloc_b = lpu.memory_allocated()
                        resv_b = lpu.memory_reserved()
                        mem_msg = (
                            f" free={free_b / (1 << 20):.1f}MiB"
                            f"/{total_b / (1 << 20):.1f}MiB"
                            f" alloc={alloc_b / (1 << 20):.1f}MiB"
                            f" resv={resv_b / (1 << 20):.1f}MiB"
                        )
                logger.error(
                    "EVAS LPUGraph replay failed: desc=%s replay=#%d seg=%d/%d%s "
                    "exc=%s",
                    self.descriptor,
                    self._replays,
                    idx,
                    len(self.graphs),
                    mem_msg,
                    exc,
                )
                raise
            self._launched_segments = idx + 1

    def reset(self, _safe_reset=_safe_reset_graph) -> None:
        for graph in self.graphs:
            _safe_reset(graph)
        self.graphs.clear()
        self._launched_segments = 0

    def __del__(self) -> None:
        try:
            self.reset()
        except Exception:
            # Destructors must not raise during interpreter teardown.
            pass


def store_capture_output(
    manager: Any,
    desc: Any,
    model_output: Any,
    *,
    is_last_pp_rank: bool,
    use_aux_hidden_state_outputs: bool,
) -> None:
    """Copy one capture/warmup output into the descriptor-owned buffers."""
    if is_last_pp_rank:
        if use_aux_hidden_state_outputs:
            hidden_states, aux_hidden_states = model_output
        else:
            hidden_states = model_output
            aux_hidden_states = None
        buf = manager._desc_hidden_states.get(desc)
        if buf is None:
            buf = torch.empty_like(hidden_states)
            manager._desc_hidden_states[desc] = buf
        buf.copy_(hidden_states)
        if manager.hidden_states is None:
            manager.hidden_states = buf
        if aux_hidden_states is not None:
            aux_bufs = manager._desc_aux_hidden_states.get(desc)
            if aux_bufs is None:
                aux_bufs = [torch.empty_like(x) for x in aux_hidden_states]
                manager._desc_aux_hidden_states[desc] = aux_bufs
            for dst_aux, src_aux in zip(aux_bufs, aux_hidden_states):
                dst_aux.copy_(src_aux)
            if not manager.aux_hidden_states:
                manager.aux_hidden_states = aux_bufs
        return

    from vllm.sequence import IntermediateTensors

    assert isinstance(model_output, IntermediateTensors)
    inter_buf = manager._desc_intermediate_tensors.get(desc)
    if inter_buf is None:
        inter_buf = IntermediateTensors.empty_like(model_output)
        manager._desc_intermediate_tensors[desc] = inter_buf
    for key, value in model_output.tensors.items():
        inter_buf[key].copy_(value)
    if manager.intermediate_tensors is None:
        manager.intermediate_tensors = inter_buf


def drop_descriptor_outputs(manager: Any, desc: Any) -> None:
    """Release per-descriptor capture buffers for a dropped bucket."""
    for name, fallback, empty in (
        ("_desc_hidden_states", "hidden_states", None),
        ("_desc_aux_hidden_states", "aux_hidden_states", []),
        ("_desc_intermediate_tensors", "intermediate_tensors", None),
    ):
        buffers = getattr(manager, name, None)
        if buffers is not None:
            discarded = buffers.pop(desc, None)
            # Warmup can install the first bucket's buffers as fallbacks.
            if discarded is not None and getattr(manager, fallback, None) is discarded:
                setattr(manager, fallback, empty)


def release_output_buffers(manager: Any) -> None:
    """Drop every descriptor-owned output and its manager fallback reference."""
    for name in (
        "_desc_hidden_states",
        "_desc_aux_hidden_states",
        "_desc_intermediate_tensors",
    ):
        buffers = getattr(manager, name, None)
        if buffers is not None:
            buffers.clear()
    manager.hidden_states = None
    manager.aux_hidden_states = []
    manager.intermediate_tensors = None


def read_fullgraph_output(manager: Any, desc: Any) -> Any:
    """Return the exact-shape output buffer owned by ``desc``."""
    if not manager.is_last_pp_rank:
        inter = manager._desc_intermediate_tensors.get(desc)
        if inter is not None:
            return inter
        assert manager.intermediate_tensors is not None
        return manager.intermediate_tensors[: desc.num_tokens]

    hidden_states = manager._desc_hidden_states.get(desc)
    if hidden_states is None:
        assert manager.hidden_states is not None
        hidden_states = manager.hidden_states[: desc.num_tokens]
    if not manager.use_aux_hidden_state_outputs:
        return hidden_states
    aux = manager._desc_aux_hidden_states.get(desc)
    if aux is None:
        aux = [x[: desc.num_tokens] for x in manager.aux_hidden_states]
    return hidden_states, aux
