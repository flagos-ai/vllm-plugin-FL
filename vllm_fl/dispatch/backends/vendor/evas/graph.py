# Copyright (c) 2026 BAAI. All rights reserved.
"""EVAS LPU segmented graph support.

Responsibilities are split across sibling modules:

* ``graph_handles`` -- handle tracker state machine, segmented graph and
  per-descriptor output buffer ownership;
* ``graph_wrapper`` -- V1 ``LPUGraphWrapper``.

This module holds the capture runtime helpers, TP coordination votes and the
V2 ``EvasModelGraphManager``, and keeps the historical import path for platform
hooks and tests.
"""

from __future__ import annotations

import gc
import importlib
import os
from contextlib import nullcontext, suppress
from typing import Any

import torch
import torch.nn as nn

from vllm.compilation.counter import compilation_counter
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_fl.dispatch.backends.vendor.evas.graph_handles import (
    _BROKEN_LPU_GRAPHS,
    _CaptureRetry,
    _EagerFallbackGraph,
    _GraphHandleTracker,
    _SegmentedLPUGraph,
    _safe_reset_graph,
    drop_descriptor_outputs,
    read_fullgraph_output,
    release_output_buffers,
    store_capture_output,
)

logger = init_logger(__name__)

_DEFAULT_LAYERS_PER_SEGMENT = 4
_DEFAULT_MOE_LAYERS_PER_SEGMENT = 3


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
        # Eager warmup ensures all Triton ELFs are compiled/loaded and lazy
        # weight caches are populated outside LPUGraph capture.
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
    tracker: Any,
) -> list[Any]:
    """Start a new LPUGraph segment before each boundary layer."""

    def _split_segment_hook(_mod: nn.Module, _inp: Any) -> None:
        if tracker.current is None:
            return
        tracker.rotate()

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


def unpin_evas_graph_caches() -> None:
    """Release EVAS Triton graph-pinned modules when graphs are cleared."""
    with suppress(Exception):
        launcher = importlib.import_module("triton.backends.evas.launcher")
        unpin = getattr(launcher, "unpin_graph_modules", None)
        if callable(unpin):
            unpin()


# Kept as a module-level alias for tests and legacy callers; _GraphPinOwner
# looks it up at call time so monkeypatching this name takes effect.
_unpin_evas_graph_caches = unpin_evas_graph_caches


class _GraphPinOwner:
    """Single cleanup entrypoint for graph-pinned Triton modules."""

    def release(self) -> None:
        _unpin_evas_graph_caches()


_VOTE_OK = 0
_VOTE_DROP = 1
_VOTE_RETRY = 2
_VOTE_FATAL = 3
_VOTE_WIDTH = 4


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


def _capture_vote_status(exc: BaseException | None) -> int:
    """Map a local capture failure to the vote shared before any replay."""
    if isinstance(exc, _CaptureRetry):
        return _VOTE_RETRY
    if exc is not None:
        return _VOTE_FATAL
    return _VOTE_OK


class _ExceptionCapture:
    """Capture any exception, including BaseException, as a vote input.

    Used around a capture stage so a local KeyboardInterrupt/SystemExit still
    reaches the TP coordination vote before the original exception is
    re-raised locally.
    """

    def __init__(self) -> None:
        self.exc: BaseException | None = None

    def __enter__(self) -> _ExceptionCapture:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.exc = exc
        return True


def _launch_vote_status(drop: bool, exc: BaseException | None) -> int:
    """Map a pre-upload launch result to its cross-rank vote."""
    if drop:
        return _VOTE_DROP
    if exc is not None:
        return _VOTE_FATAL
    return _VOTE_OK


def _raise_capture_fatal(
    desc: Any,
    stage: str,
    local_exc: BaseException | None,
    counts: tuple[int, ...],
    detail: str | None = None,
) -> None:
    """Terminate every TP rank when the aggregated vote is fatal."""
    if local_exc is not None:
        raise local_exc
    reason = detail or "reported a fatal failure on another rank"
    raise RuntimeError(
        f"EVAS V2 LPUGraph capture aborted during {stage} for {desc}: "
        f"TP vote counts {counts} {reason}"
    )


def _make_evas_model_graph_manager_cls():
    """Build ``EvasModelGraphManager`` subclassing vLLM V2's ``ModelCudaGraphManager``."""
    from tqdm import tqdm
    from vllm.compilation.cudagraph_pool import capture_pool
    from vllm.config import set_current_vllm_config
    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed.parallel_state import is_global_first_rank
    from vllm.forward_context import BatchDescriptor, set_forward_context
    from vllm.model_executor.offloader.base import get_offloader
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor,
        CudaGraphManager,
        ModelCudaGraphManager,
        prepare_inputs_to_capture,
    )  # noqa: F401 - prepare_inputs_to_capture is used by nested capture()

    class EvasModelGraphManager(ModelCudaGraphManager):
        """V2 ``ModelCudaGraphManager`` backed by segmented ``torch.lpu.LPUGraph``."""

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._evas_layers_per_seg = _layers_per_segment(
                getattr(self, "vllm_config", None)
            )
            self._lpu_capture_stream = None
            self._pin_owner = _GraphPinOwner()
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
                BatchExecutionDescriptor, Any
            ] = {}

        def _release_pins(self) -> None:
            owner = vars(self).get("_pin_owner")
            if owner is None:
                owner = _GraphPinOwner()
            owner.release()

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
                    _safe_reset_graph(graph)
            release_output_buffers(self)
            super().release_graphs()
            self._release_pins()

        def run_fullgraph(
            self, desc: BatchExecutionDescriptor
        ) -> (
            torch.Tensor
            | tuple[torch.Tensor, list[torch.Tensor]]
            | Any
        ):
            """Replay a captured FULL LPUGraph and return its exact-shape output."""
            CudaGraphManager.run_fullgraph(self, desc)
            return read_fullgraph_output(self, desc)

        def _tp_vote(self, status: int) -> tuple[int, ...]:
            """Aggregate one capture-phase vote across all TP ranks."""
            return _tp_vote(status)

        def _raise_capture_fatal(
            self,
            desc: BatchExecutionDescriptor,
            stage: str,
            local_exc: BaseException | None,
            counts: tuple[int, ...],
            detail: str | None = None,
        ) -> None:
            """Terminate every TP rank when the aggregated vote is fatal."""
            _raise_capture_fatal(desc, stage, local_exc, counts, detail)

        def _launch_segmented_graph(
            self, segmented: _SegmentedLPUGraph
        ) -> tuple[bool, BaseException | None]:
            """Enqueue the first replay without synchronizing.

            Returns ``(True, exc)`` for recoverable TaskMem exhaustion and
            ``(False, exc)`` for any other launch failure.  The caller votes
            before synchronizing so a rank that failed to launch can still
            reach the host-side coordination point.
            """
            captured = _ExceptionCapture()
            with captured:
                with _default_stream_context():
                    segmented.replay()
            exc = captured.exc
            if exc is None:
                return False, None
            # Only a failure before any segment was enqueued is safely
            # recoverable; later segments may already be waiting in a device
            # collective and must terminate every rank instead.
            recoverable = (
                isinstance(exc, RuntimeError)
                and _is_taskmem_exhaustion(exc)
                and segmented._launched_segments == 0
            )
            return recoverable, exc

        def _drop_descriptor_buffers(self, desc: BatchExecutionDescriptor) -> None:
            """Release per-descriptor capture buffers for a dropped bucket."""
            drop_descriptor_outputs(self, desc)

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

            tracker: _GraphHandleTracker | None = None
            split_hooks: list[Any] = []
            try:
                with (
                    set_current_vllm_config(self.vllm_config),
                    capture_pool(self.pool, self.vllm_config) as active_pool,
                    current_platform.torch_device_fn.stream(capture_stream),
                ):
                    tracker = _GraphHandleTracker(graph_cls, active_pool)
                    split_hooks = _install_split_hooks(split_layers, tracker)
                    get_offloader().sync_prev_onload()
                    tracker.start_segment()
                    succeeded = False
                    try:
                        forward_fn(CUDAGraphMode.NONE)
                        get_offloader().join_after_forward()
                        succeeded = True
                    finally:
                        tracker.finish_current(succeeded)
            except RuntimeError as exc:
                if tracker is not None:
                    tracker.abort()
                if (
                    "2050" in str(exc)
                    and target_list is not None
                    and layers_per_seg > 1
                ):
                    raise _CaptureRetry() from exc
                raise
            except BaseException:
                if tracker is not None:
                    tracker.abort()
                raise
            finally:
                for handle in split_hooks:
                    handle.remove()

            assert tracker is not None
            return tracker.detach_captured(desc)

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
                    store_capture_output(
                        self,
                        desc,
                        model_output,
                        is_last_pp_rank=self.is_last_pp_rank,
                        use_aux_hidden_state_outputs=(
                            self.use_aux_hidden_state_outputs
                        ),
                    )

                return forward_fn

            target_list: nn.ModuleList | None = None
            iterable = (
                tqdm(descs, desc=f"{progress_bar_desc} (EVAS FULL)")
                if is_global_first_rank()
                else descs
            )
            layers_per_seg = self._evas_layers_per_seg
            for desc in iterable:
                try:
                    assert desc not in self.graphs, f"Graph already captured for {desc}"
                    warmup_exc: BaseException | None = None
                    captured = _ExceptionCapture()
                    with captured:
                        warmup_fn = create_forward_fn(desc, warmup=True)
                        if target_list is None:
                            target_list = self._probe_active_layer_list(
                                model, lambda: warmup_fn(CUDAGraphMode.NONE)
                            )
                        else:
                            warmup_fn(CUDAGraphMode.NONE)
                            current_platform.torch_device_fn.synchronize()
                    warmup_exc = captured.exc
                    counts = self._tp_vote(
                        _VOTE_FATAL if warmup_exc is not None else _VOTE_OK
                    )
                    if counts[_VOTE_FATAL]:
                        self._raise_capture_fatal(desc, "warmup", warmup_exc, counts)

                    while True:
                        segmented: _SegmentedLPUGraph | None = None
                        capture_exc: BaseException | None = None
                        captured = _ExceptionCapture()
                        with captured:
                            segmented = self._capture_segmented_desc(
                                desc,
                                target_list,
                                create_forward_fn,
                                layers_per_seg,
                            )
                        capture_exc = captured.exc

                        counts = self._tp_vote(_capture_vote_status(capture_exc))
                        if counts[_VOTE_FATAL]:
                            if segmented is not None:
                                segmented.reset()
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

                    # Capture succeeded on every rank.  Only now may a rank
                    # enter the first replay, which uploads TaskMem and
                    # executes the collectives captured inside the graph.
                    assert segmented is not None
                    launch_drop, launch_exc = self._launch_segmented_graph(segmented)
                    counts = self._tp_vote(
                        _launch_vote_status(launch_drop, launch_exc)
                    )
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
                            # replay while others did not; continuing would
                            # leave the launched ranks waiting inside the graph.
                            self._raise_capture_fatal(
                                desc,
                                "pre-upload launch",
                                launch_exc,
                                counts,
                                detail=(
                                    "have mixed drop/launch votes: some ranks "
                                    "dropped the pre-upload replay while others "
                                    "launched it"
                                ),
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
                    captured = _ExceptionCapture()
                    with captured:
                        current_platform.torch_device_fn.synchronize()
                    sync_exc = captured.exc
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
                except BaseException:
                    # Capture failed for this descriptor: release its output
                    # buffers so a partial warmup pass cannot pin memory.
                    self._drop_descriptor_buffers(desc)
                    raise

            # A capture round that ends with no graph must not leave the
            # graph-pinned module caches behind: this manager is the owner of
            # the pins its capture attempt created.  One model runner per
            # process is the supported shape, so the process-wide unpin is
            # scoped to that owner.
            if not self.graphs:
                self._release_pins()
            self._graphs_captured = True

    return EvasModelGraphManager


_EVAS_MODEL_GRAPH_MANAGER_CLS = None


def get_evas_model_graph_manager_cls():
    """Return the lazily constructed ``EvasModelGraphManager`` class."""
    global _EVAS_MODEL_GRAPH_MANAGER_CLS
    if _EVAS_MODEL_GRAPH_MANAGER_CLS is None:
        _EVAS_MODEL_GRAPH_MANAGER_CLS = _make_evas_model_graph_manager_cls()
    return _EVAS_MODEL_GRAPH_MANAGER_CLS


def __getattr__(name: str):
    if name == "LPUGraphWrapper":
        from vllm_fl.dispatch.backends.vendor.evas.graph_wrapper import (
            LPUGraphWrapper,
        )

        return LPUGraphWrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "_BROKEN_LPU_GRAPHS",
    "_CaptureRetry",
    "_DEFAULT_LAYERS_PER_SEGMENT",
    "_DEFAULT_MOE_LAYERS_PER_SEGMENT",
    "_EagerFallbackGraph",
    "_GraphHandleTracker",
    "_GraphPinOwner",
    "_SegmentedLPUGraph",
    "_VOTE_DROP",
    "_VOTE_FATAL",
    "_VOTE_OK",
    "_VOTE_RETRY",
    "_VOTE_WIDTH",
    "_candidate_layer_lists",
    "_default_stream_context",
    "_find_active_layer_list",
    "_install_split_hooks",
    "_is_taskmem_exhaustion",
    "_layers_per_segment",
    "_make_evas_model_graph_manager_cls",
    "_preupload_segmented_graph",
    "_safe_reset_graph",
    "_split_boundary_layers",
    "_tp_vote",
    "_unpin_evas_graph_caches",
    "drop_descriptor_outputs",
    "get_evas_model_graph_manager_cls",
    "read_fullgraph_output",
    "release_output_buffers",
    "store_capture_output",
    "unpin_evas_graph_caches",
]
