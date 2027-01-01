# Copyright (c) 2026 BAAI. All rights reserved.
"""V1 ``GraphWrapper`` implementation for EVAS LPU segmented capture."""

from __future__ import annotations

import gc
from contextlib import ExitStack, nullcontext, suppress
from typing import Any
from unittest.mock import patch

import torch
import torch.nn as nn

from vllm.compilation.counter import compilation_counter
from vllm.compilation.monitor import validate_cudagraph_capturing_enabled
from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform

from vllm_fl.compilation.graph import GraphWrapper, _graph_capture_stream

from .graph_handles import (
    _EagerFallbackGraph,
    _GraphHandleTracker,
    _safe_reset_graph,
)
from .graph import (
    _GraphPinOwner,
    _find_active_layer_list,
    _install_split_hooks,
    _layers_per_segment,
    _preupload_segmented_graph,
    _split_boundary_layers,
)

logger = init_logger(__name__)


class LPUGraphWrapper(GraphWrapper):
    """Platform-specific ``GraphWrapper`` for EVAS LPU segmented capture."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pin_owner = _GraphPinOwner()

    def _release_pins(self) -> None:
        owner = vars(self).get("_pin_owner")
        if owner is None:
            owner = _GraphPinOwner()
        owner.release()

    def clear_graphs(self) -> None:
        for entry in self.concrete_graph_entries.values():
            graph = getattr(entry, "graph", None)
            if graph is not None and hasattr(graph, "reset"):
                _safe_reset_graph(graph)
        super().clear_graphs()
        # The EVAS launcher keeps graph-captured modules pinned; release them
        # together with the graphs (same ownership pattern as MUSAGraphWrapper).
        self._release_pins()

    def _warmup_and_find_layer_list(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> nn.ModuleList | None:
        """Run one eager warmup pass and pick the active decoder layer list."""
        return _find_active_layer_list(
            self.runnable, lambda: self.runnable(*args, **kwargs)
        )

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

            tracker = _GraphHandleTracker(self._graph_type(), pool)
            split_hooks = _install_split_hooks(split_layers, tracker)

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
                        tracker.start_segment()
                        succeeded = False
                        try:
                            output = self.runnable(*args, **kwargs)
                            with suppress(ImportError, RuntimeError, UnboundLocalError):
                                get_offloader().join_after_forward()
                            if self.cudagraph_options.weak_ref_output:
                                output = self._weak_ref_output(output)
                            succeeded = True
                        finally:
                            tracker.finish_current(succeeded)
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
            except BaseException:
                tracker.abort()
                raise
            finally:
                for handle in split_hooks:
                    handle.remove()

        self._evas_layers_per_seg = layers_per_seg

        segmented = tracker.detach_captured(entry.batch_descriptor)
        num_segments = len(segmented.graphs)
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
