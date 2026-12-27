# Copyright (c) 2026 BAAI. All rights reserved.
"""EVAS LPU segmented graph wrapper.

EVAS SDK 0.2.6 enforces a hard limit of 1,000 graph nodes per ``LPUGraph``
instance (exceeding it fails ``capture_end()`` with ``evError_t=2050``).
Deep decoder models (36–64+ layers) emit ~1,500–3,000 nodes per forward pass.

``LPUGraphWrapper`` splits a single full-model decode forward into a chain of
consecutive ``LPUGraph`` segments sharing one graph memory pool by attaching
capture-only ``forward_pre_hook`` boundaries every ``K`` decoder layers
(default ``VLLM_FL_EVAS_GRAPH_LAYERS_PER_SEGMENT=4``, ~150–250 nodes/segment).
Replay executes each segment back-to-back on the active stream with negligible
host overhead and zero per-layer Python dispatch.
"""

from __future__ import annotations

import ctypes
import gc
import importlib
import os
from contextlib import ExitStack, nullcontext, suppress
from typing import Any
from unittest.mock import patch

import torch
import torch.nn as nn

from vllm.compilation.counter import compilation_counter
from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_fl.compilation.graph import (
    GraphWrapper,
    _graph_capture_stream,
    validate_cudagraph_capturing_enabled,
)

logger = init_logger(__name__)

_DEFAULT_LAYERS_PER_SEGMENT = 4
_DEFAULT_MOE_LAYERS_PER_SEGMENT = 3

# TP coordination vote slots for V2 capture.  Every rank contributes a
# one-hot vector so the aggregated counts tell the ranks not only whether
# anyone failed but also whether the failure is symmetric (safe to drop) or
# asymmetric (some ranks may already be inside a collective-bearing replay).
_VOTE_OK = 0
_VOTE_DROP = 1
_VOTE_RETRY = 2
_VOTE_FATAL = 3
_VOTE_WIDTH = 4


class _CaptureRetry(Exception):
    """Request a coordinated capture retry with fewer layers per segment."""


def _is_taskmem_exhaustion(exc: BaseException) -> bool:
    msg = str(exc)
    return "2057" in msg or "fail to allocate device memory" in msg


def _default_stream_context():
    default_stream_fn = getattr(
        current_platform.torch_device_fn, "default_stream", None
    )
    if callable(default_stream_fn):
        return current_platform.torch_device_fn.stream(default_stream_fn())
    return nullcontext()


def _tp_vote(status: int) -> tuple[int, ...]:
    """Aggregate a per-rank capture vote across the TP group.

    Coordination runs on the TP group's CPU (gloo) process group so it is
    independent of the device collective stream: a failing rank can report a
    fatal error without ordering its vote against model collectives that
    another rank is still executing.  A missing CPU group is fail-closed
    rather than falling back to the device group, which could race with the
    model collectives the vote is meant to coordinate.
    """
    counts = [0] * _VOTE_WIDTH
    counts[status] = 1
    try:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
    except Exception:
        return tuple(counts)
    if getattr(group, "world_size", 1) <= 1:
        return tuple(counts)
    cpu_group = getattr(group, "cpu_group", None)
    if cpu_group is None:
        raise RuntimeError(
            "EVAS LPUGraph TP coordination requires the TP CPU process group"
        )
    try:
        with torch.inference_mode(False):
            flags = torch.tensor(counts, dtype=torch.int32)
            torch.distributed.all_reduce(flags, group=cpu_group)
            return tuple(int(x) for x in flags.tolist())
    except Exception as exc:
        raise RuntimeError("EVAS LPUGraph TP coordination vote failed") from exc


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
    ``capture_end``.  Tracking it while pending is what closes the
    last-segment hole: if ``capture_end`` raises (node-limit 2050, driver
    error), the handle never reaches the captured list, so without the pending
    set nothing would reset it.  ``abort`` resets both lists, so a failed or
    retried attempt never leaves a captured or half-captured handle alive.
    """

    def __init__(self) -> None:
        self.pending: list[Any] = []
        self.captured: list[Any] = []

    def begin(self, graph: Any) -> Any:
        self.pending.append(graph)
        return graph

    def finish(self, graph: Any, succeeded: bool) -> None:
        """Close the current segment; reset it when capture did not complete."""
        if succeeded:
            try:
                graph.capture_end()
            except BaseException:
                self._discard(graph)
                raise
            self._forget(graph)
            self.captured.append(graph)
            return
        with suppress(Exception):
            graph.capture_end()
        self._discard(graph)

    def _forget(self, graph: Any) -> None:
        with suppress(ValueError):
            self.pending.remove(graph)

    def _discard(self, graph: Any) -> None:
        self._forget(graph)
        _safe_reset_graph(graph)

    def abort(self) -> None:
        for graph in [*self.captured, *self.pending]:
            _safe_reset_graph(graph)
        self.captured.clear()
        self.pending.clear()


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
                    "EVAS LPUGraph replay failed: desc=%s replay=#%d seg=%d/%d%s exc=%s",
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

    def __del__(self) -> None:
        try:
            self.reset()
        except Exception:
            # Destructors must not raise during interpreter teardown.
            pass


def _layers_per_segment(vllm_config: Any = None) -> int:
    raw = os.environ.get("VLLM_FL_EVAS_GRAPH_LAYERS_PER_SEGMENT")
    if raw is not None and raw.strip():
        try:
            return max(int(raw), 1)
        except ValueError:
            pass
    model_cfg = getattr(vllm_config, "model_config", None)
    if getattr(model_cfg, "is_moe", False):
        return _DEFAULT_MOE_LAYERS_PER_SEGMENT
    return _DEFAULT_LAYERS_PER_SEGMENT


def _candidate_layer_lists(root: Any, min_len: int) -> list[nn.ModuleList]:
    if not isinstance(root, nn.Module):
        return []
    found: list[nn.ModuleList] = []
    seen: set[int] = set()
    for module in root.modules():
        if isinstance(module, nn.ModuleList) and len(module) > min_len:
            mid = id(module)
            if mid not in seen:
                seen.add(mid)
                found.append(module)
    return found


def _find_active_layer_list(root: Any, warmup_fn) -> nn.ModuleList | None:
    """Run one eager warmup pass and pick the active decoder layer list."""
    candidates = _candidate_layer_lists(root, 1)
    hit_counts: dict[int, int] = {id(ml): 0 for ml in candidates}
    probe_hooks: list[Any] = []
    for ml in candidates:
        ml_id = id(ml)

        def _make_probe(target_id: int):
            def _probe(_mod: nn.Module, _inp: Any) -> None:
                hit_counts[target_id] += 1

            return _probe

        probe_hooks.append(ml[0].register_forward_pre_hook(_make_probe(ml_id)))

    try:
        # Eager warmup ensures all Triton ELFs are compiled/loaded and
        # lazy weight caches are populated outside LPUGraph capture.
        warmup_fn()
        current_platform.torch_device_fn.synchronize()
    finally:
        for handle in probe_hooks:
            handle.remove()

    active = [ml for ml in candidates if hit_counts.get(id(ml), 0) > 0]
    if not active:
        return None
    return max(active, key=len)


def _split_boundary_layers(
    target_list: nn.ModuleList | None, layers_per_seg: int
) -> list[nn.Module]:
    if target_list is None or len(target_list) <= layers_per_seg:
        return []
    return [
        target_list[idx]
        for idx in range(layers_per_seg, len(target_list), layers_per_seg)
    ]


def _install_split_hooks(
    split_layers: list[nn.Module],
    tracker: _GraphHandleTracker,
    graph_cls: Any,
    pool: Any,
    state: dict[str, Any],
) -> list[Any]:
    """Start a new LPUGraph segment before each boundary layer."""

    def _split_segment_hook(_mod: nn.Module, _inp: Any) -> None:
        cur = state["cur"]
        if cur is None:
            return
        state["cur"] = None
        tracker.finish(cur, succeeded=True)
        nxt = tracker.begin(graph_cls())
        nxt.capture_begin(pool=pool)
        state["cur"] = nxt

    hooks: list[Any] = []
    for layer in split_layers:
        hooks.append(layer.register_forward_pre_hook(_split_segment_hook))
    return hooks


def _preupload_segmented_graph(segmented: _SegmentedLPUGraph) -> bool:
    """Replay once on the default stream to catch TaskMem exhaustion early.

    EVAS SDK uploads graph descriptors into its fixed-size TaskMem pool lazily
    on the first evGraphLaunch and binds them to that launch stream. Pre-upload
    once on the default stream (the live replay stream, while capture-time
    dummy metadata keeps KV/SSM writes disabled via -1/0 sentinel slots) so
    TaskMem exhaustion is detected at startup and degrades cleanly instead of
    crashing live serving with evError_t=2057.

    Returns False after resetting the segments when the pool is exhausted;
    raises after resetting them for any other replay failure.
    """
    try:
        with _default_stream_context():
            segmented.replay()
        current_platform.torch_device_fn.synchronize()
        segmented._replays = 0
        return True
    except RuntimeError as exc:
        if _is_taskmem_exhaustion(exc):
            segmented.reset()
            current_platform.torch_device_fn.synchronize()
            return False
        segmented.reset()
        raise


class LPUGraphWrapper(GraphWrapper):
    """Platform-specific ``GraphWrapper`` for EVAS LPU segmented capture."""

    def clear_graphs(self) -> None:
        for entry in self.concrete_graph_entries.values():
            if entry.graph is not None and hasattr(entry.graph, "reset"):
                entry.graph.reset()
        super().clear_graphs()
        # The EVAS launcher keeps graph-captured modules pinned; release them
        # together with the graphs (same ownership pattern as MUSAGraphWrapper).
        _unpin_evas_graph_caches()

    def _warmup_and_find_layer_list(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> nn.ModuleList | None:
        """Run one eager warmup pass and pick the active decoder layer list."""
        return _find_active_layer_list(
            self.runnable, lambda: self.runnable(*args, **kwargs)
        )

    def _warmup_and_find_split_layers(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], layers_per_seg: int
    ) -> list[nn.Module]:
        """Run one eager warmup pass and pick split boundary layers."""
        target_list = self._warmup_and_find_layer_list(args, kwargs)
        return _split_boundary_layers(target_list, layers_per_seg)

    def _replay_graph(self, entry, args, kwargs):
        if isinstance(entry.graph, _EagerFallbackGraph):
            return self.runnable(*args, **kwargs)
        return super()._replay_graph(entry, args, kwargs)

    def _capture_graph(self, entry, args, kwargs):
        if self.cudagraph_options.debug_log_enable:
            logger.debug(
                "Capturing segmented LPUGraph on (%s,%s)",
                self.runtime_mode.name,
                entry.batch_descriptor,
            )
        if validate_cudagraph_capturing_enabled is not None:
            validate_cudagraph_capturing_enabled()

        layers_per_seg = getattr(self, "_evas_layers_per_seg", _layers_per_segment())
        target_list = self._warmup_and_find_layer_list(args, kwargs)

        input_addresses = [x.data_ptr() for x in args if isinstance(x, torch.Tensor)]
        entry.input_addresses = input_addresses
        capture_inputs = self._capture_inputs(entry, args, kwargs)

        pool = self.graph_pool
        capture_stream = _graph_capture_stream()
        output = None

        while True:
            split_layers = _split_boundary_layers(target_list, layers_per_seg)

            # Free transient warmup / prior-attempt memory before capturing.
            current_platform.torch_device_fn.synchronize()
            gc.collect()
            current_platform.torch_device_fn.empty_cache()

            tracker = _GraphHandleTracker()
            state: dict[str, Any] = {"cur": None}
            split_hooks = _install_split_hooks(
                split_layers, tracker, self._graph_type(), pool, state
            )

            try:
                with ExitStack() as stack:
                    if self.cudagraph_options.gc_disable:
                        stack.enter_context(patch("gc.collect", lambda *a, **kw: None))
                        stack.enter_context(
                            patch(
                                "torch.accelerator.empty_cache",
                                lambda *a, **kw: None,
                            )
                        )
                        stack.enter_context(
                            patch(
                                "vllm_fl.platform.PlatformFL.empty_cache",
                                lambda *a, **kw: None,
                            )
                        )

                    if pool is not None:
                        set_graph_pool_id(pool)
                    else:
                        set_graph_pool_id(current_platform.graph_pool_handle())

                    with suppress(ImportError, RuntimeError):
                        from vllm.model_executor.offloader.base import get_offloader

                        get_offloader().sync_prev_onload()

                    capture_scope = (
                        self.graph_runtime.capture_scope(get_forward_context())
                        if self.graph_runtime is not None
                        else nullcontext()
                    )
                    with (
                        capture_scope,
                        current_platform.torch_device_fn.stream(capture_stream),
                    ):
                        first_graph = tracker.begin(self._graph_type())
                        first_graph.capture_begin(pool=pool)
                        state["cur"] = first_graph
                        succeeded = False
                        try:
                            output = self.runnable(*args, **kwargs)
                            with suppress(ImportError, RuntimeError, UnboundLocalError):
                                get_offloader().join_after_forward()
                            if self.cudagraph_options.weak_ref_output:
                                output = self._weak_ref_output(output)
                            succeeded = True
                        finally:
                            cur = state["cur"]
                            state["cur"] = None
                            if cur is not None:
                                tracker.finish(cur, succeeded)
                break
            except RuntimeError as exc:
                tracker.abort()
                if (
                    "2050" in str(exc)
                    and target_list is not None
                    and layers_per_seg > 1
                ):
                    next_seg = layers_per_seg - 1
                    logger.info(
                        "EVAS LPUGraph segment exceeded node limit (evError_t=2050) "
                        "at layers_per_segment=%d for %s; retrying with "
                        "layers_per_segment=%d",
                        layers_per_seg,
                        entry.batch_descriptor,
                        next_seg,
                    )
                    layers_per_seg = next_seg
                    continue
                raise
            finally:
                for handle in split_hooks:
                    handle.remove()

        self._evas_layers_per_seg = layers_per_seg

        num_segments = len(tracker.captured)
        segmented = _SegmentedLPUGraph(
            tracker.captured, descriptor=entry.batch_descriptor
        )
        if not _preupload_segmented_graph(segmented):
            logger.warning(
                "EVAS LPUGraph TaskMem exhausted uploading %s (%d segments); "
                "falling back to eager for this batch size.",
                entry.batch_descriptor,
                num_segments,
            )
            entry.output = None
            entry.graph = _EagerFallbackGraph()
            self._finish_capture_inputs(entry, capture_inputs)
            return output

        logger.info(
            "EVAS LPUGraph captured & uploaded %s: %d segment(s) (layers_per_segment=%d)",
            entry.batch_descriptor,
            num_segments,
            layers_per_seg,
        )
        entry.output = self._weak_ref_output(output)
        entry.graph = segmented
        self._finish_capture_inputs(entry, capture_inputs)

        compilation_counter.num_cudagraph_captured += 1
        return output


def unpin_evas_graph_caches() -> None:
    """Release EVAS Triton graph-pinned modules when graphs are cleared."""
    with suppress(Exception):
        launcher = importlib.import_module("triton.backends.evas.launcher")
        unpin = getattr(launcher, "unpin_graph_modules", None)
        if callable(unpin):
            unpin()


_unpin_evas_graph_caches = unpin_evas_graph_caches


def _make_evas_model_graph_manager_cls():
    """Build ``EvasModelGraphManager`` subclassing vLLM V2's ``ModelCudaGraphManager``."""
    from tqdm import tqdm
    from vllm.compilation.cudagraph_pool import capture_pool
    from vllm.config import set_current_vllm_config
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.parallel_state import is_global_first_rank
    from vllm.forward_context import BatchDescriptor, set_forward_context
    from vllm.model_executor.offloader.base import get_offloader
    from vllm.sequence import IntermediateTensors
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor,
        CudaGraphManager,
        ModelCudaGraphManager,
        prepare_inputs_to_capture,
    )

    class EvasModelGraphManager(ModelCudaGraphManager):
        """V2 ``ModelCudaGraphManager`` backed by segmented ``torch.lpu.LPUGraph``."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._evas_layers_per_seg = _layers_per_segment(
                getattr(self, "vllm_config", None)
            )
            self._lpu_capture_stream = None
            # Keep a dedicated exact-shape output buffer per captured descriptor
            # so each buffer preserves the native LPU double-die split_dim
            # (avoiding torch_lpu's single-die tensor indexed by dual-die
            # logits_indices corruption, and avoiding stale sliced views on M=1).
            self._desc_hidden_states: dict[
                BatchExecutionDescriptor, torch.Tensor
            ] = {}
            self._desc_aux_hidden_states: dict[
                BatchExecutionDescriptor, list[torch.Tensor]
            ] = {}
            self._desc_intermediate_tensors: dict[
                BatchExecutionDescriptor, IntermediateTensors
            ] = {}

        def _graph_type(self):
            return torch.lpu.LPUGraph

        def _get_capture_stream(self):
            if self._lpu_capture_stream is None:
                self._lpu_capture_stream = current_platform.torch_device_fn.Stream(
                    device=self.device
                )
            return self._lpu_capture_stream

        def release_graphs(self) -> None:
            for graph in self.graphs.values():
                if hasattr(graph, "reset"):
                    graph.reset()
            self._desc_hidden_states.clear()
            self._desc_aux_hidden_states.clear()
            self._desc_intermediate_tensors.clear()
            super().release_graphs()
            _unpin_evas_graph_caches()

        def run_fullgraph(
            self, desc: BatchExecutionDescriptor
        ) -> (
            torch.Tensor
            | tuple[torch.Tensor, list[torch.Tensor]]
            | IntermediateTensors
        ):
            """Replay a captured FULL LPUGraph and return its exact-shape output."""
            CudaGraphManager.run_fullgraph(self, desc)
            if not self.is_last_pp_rank:
                inter = self._desc_intermediate_tensors.get(desc)
                if inter is not None:
                    return inter
                assert self.intermediate_tensors is not None
                return self.intermediate_tensors[: desc.num_tokens]

            hidden_states = self._desc_hidden_states.get(desc)
            if hidden_states is None:
                assert self.hidden_states is not None
                hidden_states = self.hidden_states[: desc.num_tokens]
            if not self.use_aux_hidden_state_outputs:
                return hidden_states
            aux = self._desc_aux_hidden_states.get(desc)
            if aux is None:
                aux = [x[: desc.num_tokens] for x in self.aux_hidden_states]
            return hidden_states, aux

        def _tp_vote(self, status: int) -> tuple[int, ...]:
            """Aggregate one capture-phase vote across all TP ranks."""
            return _tp_vote(status)

        def _raise_capture_fatal(
            self,
            desc: BatchExecutionDescriptor,
            stage: str,
            local_exc: BaseException | None,
            counts: tuple[int, ...],
        ) -> None:
            """Terminate every TP rank when the aggregated vote is fatal."""
            if local_exc is not None:
                raise local_exc
            raise RuntimeError(
                f"EVAS V2 LPUGraph capture aborted during {stage} for {desc}: "
                f"TP vote counts {counts} reported a fatal failure on another rank"
            )

        def _launch_segmented_graph(
            self, segmented: _SegmentedLPUGraph
        ) -> tuple[bool, BaseException | None]:
            """Enqueue the first replay without synchronizing.

            Returns ``(True, exc)`` for recoverable TaskMem exhaustion and
            ``(False, exc)`` for any other launch failure.  The caller votes
            before synchronizing so a rank that failed to launch can still
            reach the host-side coordination point.
            """
            try:
                with _default_stream_context():
                    segmented.replay()
            except RuntimeError as exc:
                # Only a failure before any segment was enqueued is safely
                # recoverable; later segments may already be waiting in a
                # device collective and must terminate every rank instead.
                recoverable = (
                    _is_taskmem_exhaustion(exc)
                    and segmented._launched_segments == 0
                )
                return recoverable, exc
            except Exception as exc:
                return False, exc
            return False, None

        def _drop_descriptor_buffers(self, desc: BatchExecutionDescriptor) -> None:
            """Release per-descriptor capture buffers for a dropped bucket."""
            for name, fallback, empty in (
                ("_desc_hidden_states", "hidden_states", None),
                ("_desc_aux_hidden_states", "aux_hidden_states", []),
                ("_desc_intermediate_tensors", "intermediate_tensors", None),
            ):
                buffers = getattr(self, name, None)
                if buffers is not None:
                    discarded = buffers.pop(desc, None)
                    # Warmup can install the first bucket's buffers as fallbacks.
                    if (
                        discarded is not None
                        and getattr(self, fallback, None) is discarded
                    ):
                        setattr(self, fallback, empty)

        def _prune_failed_descriptor(
            self, failed_desc: BatchExecutionDescriptor
        ) -> None:
            """Drop a TaskMem-exhausted descriptor from V2 dispatch candidates.

            If a larger FULL graph for the same LoRA count is already captured,
            remap those token counts to it so small batches still replay inside
            LPUGraph (padded); otherwise drop the entry so V2 runs eagerly.
            """
            larger_captured = sorted(
                (
                    d
                    for d in self.graphs
                    if d.cg_mode == CUDAGraphMode.FULL
                    and d.num_active_loras == failed_desc.num_active_loras
                    and d.num_tokens > failed_desc.num_tokens
                    and d.uniform_token_count == failed_desc.uniform_token_count
                ),
                key=lambda d: d.num_tokens,
            )
            replacement = [larger_captured[0]] if larger_captured else []
            for key in list(self._candidates.keys()):
                entries = self._candidates[key]
                if failed_desc not in entries:
                    continue
                updated = [d for d in entries if d != failed_desc]
                if not updated and replacement:
                    updated = list(replacement)
                if updated:
                    self._candidates[key] = updated
                else:
                    del self._candidates[key]
            self._drop_descriptor_buffers(failed_desc)

        def _probe_active_layer_list(
            self, model: nn.Module, warmup_fn
        ) -> nn.ModuleList | None:
            return _find_active_layer_list(model, warmup_fn)

        def _capture_segmented_desc(
            self,
            desc: BatchExecutionDescriptor,
            target_list: nn.ModuleList | None,
            create_forward_fn,
            layers_per_seg: int,
        ) -> _SegmentedLPUGraph:
            """Capture one bucket locally; callers coordinate the result.

            Node-limit failures are reported as ``_CaptureRetry`` so every
            rank can agree on the smaller segment count before any rank enters
            the collective-bearing pre-upload replay.
            """
            capture_stream = self._get_capture_stream()
            graph_cls = self._graph_type()
            split_layers = _split_boundary_layers(target_list, layers_per_seg)
            forward_fn = create_forward_fn(desc, warmup=False)
            current_platform.torch_device_fn.synchronize()
            gc.collect()
            current_platform.torch_device_fn.empty_cache()

            tracker = _GraphHandleTracker()
            state: dict[str, Any] = {"cur": None}
            split_hooks: list[Any] = []

            try:
                with (
                    set_current_vllm_config(self.vllm_config),
                    capture_pool(self.pool, self.vllm_config) as active_pool,
                    current_platform.torch_device_fn.stream(capture_stream),
                ):
                    split_hooks = _install_split_hooks(
                        split_layers, tracker, graph_cls, active_pool, state
                    )
                    get_offloader().sync_prev_onload()
                    first_graph = tracker.begin(graph_cls())
                    first_graph.capture_begin(pool=active_pool)
                    state["cur"] = first_graph
                    succeeded = False
                    try:
                        forward_fn(CUDAGraphMode.NONE)
                        get_offloader().join_after_forward()
                        succeeded = True
                    finally:
                        cur = state["cur"]
                        state["cur"] = None
                        if cur is not None:
                            tracker.finish(cur, succeeded)
            except RuntimeError as exc:
                tracker.abort()
                if (
                    "2050" in str(exc)
                    and target_list is not None
                    and layers_per_seg > 1
                ):
                    raise _CaptureRetry() from exc
                raise
            except BaseException:
                tracker.abort()
                raise
            finally:
                for handle in split_hooks:
                    handle.remove()

            return _SegmentedLPUGraph(tracker.captured, descriptor=desc)

        @torch.inference_mode()
        def capture(
            self,
            model: nn.Module,
            model_state,
            input_buffers,
            intermediate_tensors,
            block_tables,
            attn_groups,
            kv_cache_config,
            pcp_manager=None,
            has_lora: bool = False,
            use_aux_hidden_state_outputs: bool = False,
            lora_capture_hook=None,
            progress_bar_desc: str = "Capturing LPUGraphs",
        ) -> None:
            self.use_aux_hidden_state_outputs = use_aux_hidden_state_outputs
            if self.cudagraph_mode.has_piecewise_cudagraphs():
                raise NotImplementedError(
                    f"EVAS V2 supports NONE or FULL_DECODE_ONLY graphs, got "
                    f"{self.cudagraph_mode.name}"
                )

            descs = self._capture_descs.get(CUDAGraphMode.FULL, [])
            if self._max_full_descs_to_capture is not None:
                descs = descs[: self._max_full_descs_to_capture]
            if not descs:
                self._graphs_captured = True
                return

            def store_capture_output(
                desc: BatchExecutionDescriptor, model_output: Any
            ) -> None:
                if self.is_last_pp_rank:
                    if self.use_aux_hidden_state_outputs:
                        hidden_states, aux_hidden_states = model_output
                    else:
                        hidden_states = model_output
                        aux_hidden_states = []
                    buf = self._desc_hidden_states.get(desc)
                    if buf is None:
                        buf = torch.empty_like(hidden_states)
                        self._desc_hidden_states[desc] = buf
                    buf.copy_(hidden_states)
                    if self.hidden_states is None:
                        self.hidden_states = buf
                    if self.use_aux_hidden_state_outputs:
                        aux_bufs = self._desc_aux_hidden_states.get(desc)
                        if aux_bufs is None:
                            aux_bufs = [torch.empty_like(x) for x in aux_hidden_states]
                            self._desc_aux_hidden_states[desc] = aux_bufs
                        for dst_aux, src_aux in zip(aux_bufs, aux_hidden_states):
                            dst_aux.copy_(src_aux)
                        if not self.aux_hidden_states:
                            self.aux_hidden_states = aux_bufs
                else:
                    assert isinstance(model_output, IntermediateTensors)
                    inter_buf = self._desc_intermediate_tensors.get(desc)
                    if inter_buf is None:
                        inter_buf = IntermediateTensors.empty_like(model_output)
                        self._desc_intermediate_tensors[desc] = inter_buf
                    for k, v in model_output.tensors.items():
                        inter_buf[k].copy_(v)
                    if self.intermediate_tensors is None:
                        self.intermediate_tensors = inter_buf

            def create_forward_fn(desc: BatchExecutionDescriptor, warmup: bool):
                num_tokens = desc.num_tokens
                num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
                if lora_capture_hook is not None:
                    lora_capture_hook(desc.num_active_loras, num_reqs, num_tokens)

                num_tokens_across_dp = (
                    torch.full(
                        (self.dp_size,), num_tokens, dtype=torch.int32, device="cpu"
                    )
                    if self.dp_size > 1
                    else None
                )
                model_inputs = {
                    "input_ids": input_buffers.input_ids[:num_tokens],
                    "positions": input_buffers.positions[:num_tokens],
                    "intermediate_tensors": None,
                    **model_state.prepare_dummy_inputs(num_reqs, num_tokens),
                }
                if not self.is_first_pp_rank:
                    model_inputs["input_ids"] = None
                    model_inputs["inputs_embeds"] = None
                    assert intermediate_tensors is not None
                    model_inputs["intermediate_tensors"] = intermediate_tensors[
                        :num_tokens
                    ]

                attn_metadata, slot_mappings = prepare_inputs_to_capture(
                    num_reqs,
                    num_tokens,
                    model_state,
                    input_buffers,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    full_cudagraph=True,
                    max_query_len=desc.max_query_len or desc.uniform_token_count,
                    pcp_manager=pcp_manager,
                )
                input_buffers.is_padding.fill_(True)

                def forward_fn(cg_mode: CUDAGraphMode) -> None:
                    batch_descriptor = None
                    if cg_mode == CUDAGraphMode.PIECEWISE:
                        batch_descriptor = BatchDescriptor(
                            num_tokens=num_tokens,
                            has_lora=has_lora,
                            num_active_loras=desc.num_active_loras,
                        )
                    with set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=cg_mode,
                        num_tokens_across_dp=num_tokens_across_dp,
                        slot_mapping=slot_mappings,
                        batch_descriptor=batch_descriptor,
                        is_padding=input_buffers.is_padding[:num_tokens],
                    ):
                        model_output = model(**model_inputs)
                    store_capture_output(desc, model_output)

                return forward_fn

            target_list: nn.ModuleList | None = None
            iterable = (
                tqdm(descs, desc=f"{progress_bar_desc} (EVAS FULL)")
                if is_global_first_rank()
                else descs
            )
            layers_per_seg = self._evas_layers_per_seg
            for desc in iterable:
                assert desc not in self.graphs, f"Graph already captured for {desc}"
                warmup_exc: BaseException | None = None
                try:
                    warmup_fn = create_forward_fn(desc, warmup=True)
                    if target_list is None:
                        target_list = self._probe_active_layer_list(
                            model, lambda: warmup_fn(CUDAGraphMode.NONE)
                        )
                    else:
                        warmup_fn(CUDAGraphMode.NONE)
                        current_platform.torch_device_fn.synchronize()
                except Exception as exc:
                    warmup_exc = exc
                counts = self._tp_vote(
                    _VOTE_FATAL if warmup_exc is not None else _VOTE_OK
                )
                if counts[_VOTE_FATAL]:
                    self._raise_capture_fatal(desc, "warmup", warmup_exc, counts)

                while True:
                    segmented: _SegmentedLPUGraph | None = None
                    capture_exc: BaseException | None = None
                    try:
                        segmented = self._capture_segmented_desc(
                            desc, target_list, create_forward_fn, layers_per_seg
                        )
                    except _CaptureRetry as exc:
                        capture_exc = exc
                    except Exception as exc:
                        capture_exc = exc

                    if isinstance(capture_exc, _CaptureRetry):
                        capture_status = _VOTE_RETRY
                    elif capture_exc is not None:
                        capture_status = _VOTE_FATAL
                    else:
                        capture_status = _VOTE_OK
                    counts = self._tp_vote(capture_status)
                    if counts[_VOTE_FATAL]:
                        self._raise_capture_fatal(
                            desc,
                            "capture",
                            None
                            if isinstance(capture_exc, _CaptureRetry)
                            else capture_exc,
                            counts,
                        )
                    if counts[_VOTE_RETRY]:
                        if segmented is not None:
                            segmented.reset()
                        if layers_per_seg <= 1:
                            raise RuntimeError(
                                "EVAS V2 LPUGraph capture exceeded the node "
                                f"limit at layers_per_segment=1 for {desc}"
                            )
                        next_seg = layers_per_seg - 1
                        logger.info(
                            "EVAS V2 LPUGraph segment exceeded node limit "
                            "(evError_t=2050) at layers_per_segment=%d for %s; "
                            "retrying with layers_per_segment=%d",
                            layers_per_seg,
                            desc,
                            next_seg,
                        )
                        layers_per_seg = next_seg
                        continue
                    break

                # Capture succeeded on every rank.  Only now may a rank enter
                # the first replay, which uploads TaskMem and executes the
                # collectives captured inside the graph.
                assert segmented is not None
                launch_drop, launch_exc = self._launch_segmented_graph(segmented)
                if launch_drop:
                    launch_status = _VOTE_DROP
                elif launch_exc is not None:
                    launch_status = _VOTE_FATAL
                else:
                    launch_status = _VOTE_OK
                counts = self._tp_vote(launch_status)
                if counts[_VOTE_FATAL]:
                    segmented.reset()
                    self._raise_capture_fatal(
                        desc, "pre-upload launch", launch_exc, counts
                    )
                if counts[_VOTE_DROP]:
                    num_segments = len(segmented.graphs)
                    segmented.reset()
                    if counts[_VOTE_OK]:
                        # Some ranks already enqueued a collective-bearing
                        # replay while others did not; continuing would leave
                        # the launched ranks waiting inside the graph.
                        self._raise_capture_fatal(
                            desc, "pre-upload launch", launch_exc, counts
                        )
                    logger.warning(
                        "EVAS V2 LPUGraph TaskMem exhausted uploading %s "
                        "(%d segments); dropping this capture bucket.",
                        desc,
                        num_segments,
                    )
                    self._prune_failed_descriptor(desc)
                    continue

                sync_exc: BaseException | None = None
                try:
                    current_platform.torch_device_fn.synchronize()
                except Exception as exc:
                    sync_exc = exc
                counts = self._tp_vote(
                    _VOTE_FATAL if sync_exc is not None else _VOTE_OK
                )
                if counts[_VOTE_FATAL]:
                    segmented.reset()
                    self._raise_capture_fatal(
                        desc, "pre-upload synchronize", sync_exc, counts
                    )
                segmented._replays = 0
                self._evas_layers_per_seg = layers_per_seg
                logger.info(
                    "EVAS V2 LPUGraph captured & uploaded %s: %d segment(s) "
                    "(layers_per_segment=%d)",
                    desc,
                    len(segmented.graphs),
                    layers_per_seg,
                )
                self.graphs[desc] = segmented
                compilation_counter.num_cudagraph_captured += 1

            # A capture round that ends with no graph must not leave the
            # graph-pinned module caches behind: this manager is the owner of
            # the pins its capture attempt created.  One model runner per
            # process is the supported shape, so the process-wide unpin is
            # scoped to that owner.
            if not self.graphs:
                _unpin_evas_graph_caches()
            self._graphs_captured = True

    return EvasModelGraphManager


_EVAS_MODEL_GRAPH_MANAGER_CLS = None


def get_evas_model_graph_manager_cls():
    """Return the lazily constructed ``EvasModelGraphManager`` class."""
    global _EVAS_MODEL_GRAPH_MANAGER_CLS
    if _EVAS_MODEL_GRAPH_MANAGER_CLS is None:
        _EVAS_MODEL_GRAPH_MANAGER_CLS = _make_evas_model_graph_manager_cls()
    return _EVAS_MODEL_GRAPH_MANAGER_CLS
