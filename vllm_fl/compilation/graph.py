# Copyright (c) 2025 BAAI. All rights reserved.
# Adapted from https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/compilation/cuda_graph.py
# Below is the original copyright:
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
import weakref
from collections.abc import Callable
from contextlib import ExitStack, nullcontext, suppress
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import patch

import torch

import vllm.envs as envs
from vllm.compilation.counter import compilation_counter
from vllm.compilation.monitor import validate_cudagraph_capturing_enabled
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
from vllm.forward_context import (
    BatchDescriptor,
    get_forward_context,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import current_stream

if TYPE_CHECKING:
    from vllm.compilation.cuda_graph import CUDAGraphOptions, CUDAGraphWrapper

logger = init_logger(__name__)


# FL-specific: platform-agnostic weak_ref_tensors
def _weak_ref_npu_tensor(value: Any) -> Any:
    if isinstance(value, torch.Tensor) and value.device.type == "npu":
        import torch_npu

        # Bound in torch_npu/csrc/npu/Module.cpp in the pinned 2.10 runtime.
        weak_ref_tensor = getattr(
            getattr(torch_npu, "_C", None), "_weak_ref_tensor", None
        )
        if not callable(weak_ref_tensor):
            raise RuntimeError(
                "NPU graph weak references require torch_npu._C._weak_ref_tensor. "
                "Use the documented torch-npu 2.10 runtime or disable graph mode."
            )
        return weak_ref_tensor(value)
    return value


def _weak_ref_npu_tensors(value: Any) -> Any:
    """Recursively replace NPU tensors without retaining graph-pool storage."""
    if isinstance(value, torch.Tensor):
        return _weak_ref_npu_tensor(value)
    if isinstance(value, list):
        return [_weak_ref_npu_tensors(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_weak_ref_npu_tensors(item) for item in value)
    if isinstance(value, dict):
        return {key: _weak_ref_npu_tensors(item) for key, item in value.items()}

    from vllm.sequence import IntermediateTensors

    if isinstance(value, IntermediateTensors):
        return IntermediateTensors(
            {key: _weak_ref_npu_tensors(item) for key, item in value.tensors.items()}
        )
    return value


def _weak_ref_gcu_tensor(value: torch.Tensor) -> torch.Tensor:
    if value.device.type != "gcu":
        return value

    import torch_gcu

    construct_storage = getattr(torch._C, "_construct_storage_from_data_pointer", None)
    construct_tensor = getattr(
        getattr(torch_gcu, "_C", None),
        "_construct_GCU_Tensor_From_Storage_And_Metadata",
        None,
    )
    if not callable(construct_storage) or not callable(construct_tensor):
        raise RuntimeError(
            "GCU graph weak references require the TorchGCU storage and tensor "
            "construction primitives. Use the documented torch-gcu 2.11 runtime."
        )

    # Match TorchGCU's gcugraph_trees output reconstruction. These are Torch
    # storage handles, not the translated device addresses used by Triton.
    storage = value.untyped_storage()
    metadata = {
        "nbytes": storage.nbytes(),
        "data_ptr": storage.data_ptr(),
        "size": value.shape,
        "stride": value.stride(),
        "dtype": value.dtype,
        "device": value.device,
        "storage_offset": value.storage_offset(),
    }
    borrowed_storage = construct_storage(
        metadata["data_ptr"], metadata["device"], metadata["nbytes"]
    )
    result = construct_tensor(metadata, borrowed_storage)
    if value.is_conj():
        torch._C._set_conj(result, True)
    if value.is_neg():
        torch._C._set_neg(result, True)
    return result


def _weak_ref_gcu_tensors(value: Any) -> Any:
    """Release output ownership while the captured graph retains its pool."""
    if isinstance(value, torch.Tensor):
        return _weak_ref_gcu_tensor(value)
    if isinstance(value, list):
        return [_weak_ref_gcu_tensors(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_weak_ref_gcu_tensors(item) for item in value)
    if isinstance(value, dict):
        return {key: _weak_ref_gcu_tensors(item) for key, item in value.items()}

    from vllm.sequence import IntermediateTensors

    if isinstance(value, IntermediateTensors):
        return IntermediateTensors(
            {key: _weak_ref_gcu_tensors(item) for key, item in value.tensors.items()}
        )
    return value


def _borrow_metax_tensor_storage(value: torch.Tensor) -> torch.Tensor:
    """Rebuild graph-owned tensor metadata without owning its allocation.

    PyTorch's cudagraph_trees uses the same storage constructor: the new
    StorageImpl contains a bare DataPtr with no owning context or deleter.
    These aliases are valid only while the captured graph owns its pool.
    """
    construct_storage = getattr(torch._C, "_construct_storage_from_data_pointer", None)
    if not callable(construct_storage):
        raise RuntimeError(
            "MetaX graph weak references require "
            "torch._C._construct_storage_from_data_pointer. "
            "Use the documented torch 2.10 MACA runtime or disable graph mode."
        )

    storage = value.untyped_storage()
    metadata = {
        "nbytes": storage.nbytes(),
        "data_ptr": storage.data_ptr(),
        "size": value.shape,
        "stride": value.stride(),
        "dtype": value.dtype,
        "device": value.device,
        "storage_offset": value.storage_offset(),
    }
    borrowed_storage = construct_storage(
        metadata["data_ptr"], metadata["device"], metadata["nbytes"]
    )
    construct_tensor = getattr(
        torch._C, "_construct_CUDA_Tensor_From_Storage_And_Metadata", None
    )
    if value.device.type == "cuda" and callable(construct_tensor):
        result = construct_tensor(metadata, borrowed_storage)
    else:
        # Zero elements allocate no device memory. set_ installs only the
        # borrowed storage and view metadata, including the original offset.
        result = torch.empty(0, dtype=value.dtype, device=value.device).set_(
            borrowed_storage,
            metadata["storage_offset"],
            metadata["size"],
            metadata["stride"],
        )
    if value.is_conj():
        torch._C._set_conj(result, True)
    if value.is_neg():
        torch._C._set_neg(result, True)
    result.requires_grad_(value.requires_grad)
    return result


def _weak_ref_metax_tensor(value: torch.Tensor) -> torch.Tensor:
    if value.device.type != "cuda":
        return value

    for namespace in ("_C", "vllm_fl"):
        try:
            has_native = torch._C._dispatch_has_kernel_for_dispatch_key(
                f"{namespace}::weak_ref_tensor", "CUDA"
            )
        except RuntimeError:
            has_native = False
        # The empty wheel has a Composite placeholder that raises. A schema
        # or Meta registration is insufficient evidence of a native kernel.
        if has_native:
            return getattr(torch.ops, namespace).weak_ref_tensor(value)
    return _borrow_metax_tensor_storage(value)


def _weak_ref_metax_tensors(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return _weak_ref_metax_tensor(value)
    if isinstance(value, list):
        return [_weak_ref_metax_tensors(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_weak_ref_metax_tensors(item) for item in value)
    if isinstance(value, dict):
        return {key: _weak_ref_metax_tensors(item) for key, item in value.items()}

    from vllm.sequence import IntermediateTensors

    if isinstance(value, IntermediateTensors):
        return IntermediateTensors(
            {key: _weak_ref_metax_tensors(item) for key, item in value.tensors.items()}
        )
    return value


def weak_ref_tensors(value: Any) -> Any:
    if (
        current_platform.device_type == "cuda"
        and getattr(current_platform, "vendor_name", None) == "metax"
    ):
        # Keep missing native weak refs away from the generic exception path,
        # whose identity fallback would retain captured graph allocations.
        return _weak_ref_metax_tensors(value)

    if (
        current_platform.device_type == "cuda"
        and getattr(current_platform, "vendor_name", None) == "iluvatar"
    ):
        from vllm_fl.dispatch.backends.vendor.iluvatar.graph import (
            _weak_ref_iluvatar_tensors,
        )

        return _weak_ref_iluvatar_tensors(value)

    if current_platform.device_type == "npu":
        # The empty vLLM wheel registers torch.ops._C.weak_ref_tensor as an
        # identity. torch_npu's private primitive creates the real weak tensor
        # needed to release captured graph outputs.
        return _weak_ref_npu_tensors(value)

    if current_platform.device_type == "gcu":
        # The empty wheel's weak_ref_tensor identity keeps each graph output
        # alive and prevents the shared pool from reusing its allocation.
        return _weak_ref_gcu_tensors(value)

    try:
        from vllm.utils.torch_utils import (
            weak_ref_tensors as upstream_weak_ref_tensors,
        )

        return upstream_weak_ref_tensors(value)
    except Exception:
        return value


def _graph_capture_stream() -> Any:
    if current_platform.device_type in ("musa", "npu", "gcu", "ptpu", "txda", "lpu"):
        # Native accelerator contexts do not update vLLM's CUDA stream cache.
        # Read the active accelerator side stream directly during capture.
        return current_platform.torch_device_fn.current_stream()
    return current_stream()


# FL-specific: platform-agnostic graph class selection
class Graph:
    if current_platform.device_type == "cuda":
        graph = torch.cuda.CUDAGraph
    elif current_platform.device_type == "npu":
        graph = torch.npu.NPUGraph
    elif current_platform.device_type == "musa":
        graph = torch.musa.MUSAGraph
    elif current_platform.device_type == "gcu":
        graph = torch.gcu.GCUGraph
    elif current_platform.device_type == "ptpu":
        graph = torch.ptpu.PTPUGraph
    elif current_platform.device_type == "txda":
        graph = torch.txda.TXDAGraph
    elif current_platform.device_type == "lpu":
        graph = torch.lpu.LPUGraph
    else:
        raise NotImplementedError("not support graph")


# Re-export CUDAGraphStat for compatibility
from vllm.compilation.cuda_graph import CUDAGraphStat  # noqa: E402

__all__ = [
    "CUDAGraphStat",
    "Graph",
    "GraphEntry",
    "GraphOptions",
    "GraphWrapper",
    "weak_ref_tensors",
]


@dataclasses.dataclass
class GraphEntry:
    batch_descriptor: BatchDescriptor
    graph: Any | None = None
    output: Any | None = None

    # for graph debugging, track the input addresses
    # during capture, and check if they are the same during replay
    input_addresses: list[int] | None = None


@dataclasses.dataclass
class GraphOptions:
    debug_log_enable: bool = True
    gc_disable: bool = False
    weak_ref_output: bool = True


def make_metax_graph_wrapper(
    runnable: Callable,
    vllm_config: VllmConfig,
    runtime_mode: CUDAGraphMode,
    cudagraph_options: "CUDAGraphOptions | None" = None,
    graph_runtime: Any | None = None,
) -> "CUDAGraphWrapper | GraphWrapper":
    """Build the wrapper from the config passed by the upstream compiler."""
    if vllm_config.use_v2_model_runner:
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        return CUDAGraphWrapper(runnable, vllm_config, runtime_mode, cudagraph_options)
    return GraphWrapper(
        runnable, vllm_config, runtime_mode, cudagraph_options, graph_runtime
    )


class GraphWrapper:
    """FL-specific graph wrapper that supports multiple device types (CUDA, NPU).
    Adapted from upstream CUDAGraphWrapper with platform-agnostic graph capture."""

    entry_type = GraphEntry
    _graph_type = Graph.graph

    _all_instances: ClassVar[weakref.WeakSet["GraphWrapper"]] = weakref.WeakSet()

    @classmethod
    def clear_all_graphs(cls) -> None:
        """Clear captured graphs from all GraphWrapper instances."""
        for instance in list(cls._all_instances):
            instance.clear_graphs()
        if current_platform.device_type == "lpu":
            # The EVAS launcher keeps graph-captured modules pinned; release
            # them with the graphs. The hook only exists in flagtree builds
            # that implement module pinning, so probe for it.
            with suppress(Exception):
                from triton.backends.evas import launcher as _evas_launcher

                unpin = getattr(_evas_launcher, "unpin_graph_modules", None)
                if unpin is not None:
                    unpin()

    def __init__(
        self,
        runnable: Callable,
        vllm_config: VllmConfig,
        runtime_mode: CUDAGraphMode,
        cudagraph_options: GraphOptions | None = None,
        graph_runtime: Any | None = None,
    ):
        self.runnable = runnable
        self.vllm_config = vllm_config
        self.runtime_mode = runtime_mode
        self.compilation_config = vllm_config.compilation_config
        self.graph_runtime = graph_runtime

        self.first_run_finished = False
        self.is_debugging_mode = envs.VLLM_LOGGING_LEVEL == "DEBUG"
        self._runnable_str = str(runnable) if self.is_debugging_mode else None

        # assert runtime_mode is not NONE(no cudagraph), otherwise, we don't
        # need to initialize a GraphWrapper.
        assert self.runtime_mode != CUDAGraphMode.NONE
        # TODO: in the future, if we want to use multiple
        # streams, it might not be safe to share a global pool.
        # only investigate this when we use multiple streams
        self.graph_pool = current_platform.get_global_graph_pool()

        if cudagraph_options is None:
            cudagraph_options = GraphOptions()
        self.cudagraph_options = cudagraph_options
        # the entries for different batch descriptors that we need to capture
        # cudagraphs for.
        self.concrete_graph_entries: dict[BatchDescriptor, GraphEntry] = {}

        GraphWrapper._all_instances.add(self)

    def __getattr__(self, key: str) -> Any:
        # allow accessing the attributes of the runnable.
        if hasattr(self.runnable, key):
            return getattr(self.runnable, key)
        if self.is_debugging_mode:
            raise AttributeError(
                f"Attribute {key} not exists in the runnable of "
                f"cudagraph wrapper: {self._runnable_str}"
            )
        raise AttributeError

    def unwrap(self) -> Callable:
        # in case we need to access the original runnable.
        return self.runnable

    @property
    def cudagraph_wrapper(self) -> "GraphWrapper":
        return self

    def clear_graphs(self) -> None:
        self.concrete_graph_entries.clear()

    def _capture_inputs(self, entry, args, kwargs):
        return None

    def _finish_capture_inputs(self, entry, inputs):
        pass

    def _capture_context(self, graph):
        return nullcontext()

    def _weak_ref_output(self, output):
        return weak_ref_tensors(output)

    def __call__(self, *args, **kwargs):
        if not is_forward_context_available():
            # No forward context means we are outside the normal
            # inference path (e.g. a vision encoder forward pass).
            return self.runnable(*args, **kwargs)

        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        graph_runtime_mode = forward_context.cudagraph_runtime_mode

        if (
            graph_runtime_mode == CUDAGraphMode.NONE
            or graph_runtime_mode != self.runtime_mode
        ):
            return self.runnable(*args, **kwargs)

        assert batch_descriptor is not None
        if batch_descriptor not in self.concrete_graph_entries:
            # create a new entry for this batch descriptor
            self.concrete_graph_entries[batch_descriptor] = self.entry_type(
                batch_descriptor=batch_descriptor
            )

        entry = self.concrete_graph_entries[batch_descriptor]

        if entry.graph is None:
            return self._capture_graph(entry, args, kwargs)
        return self._replay_graph(entry, args, kwargs)

    def _capture_graph(self, entry, args, kwargs):
        if self.cudagraph_options.debug_log_enable:
            logger.debug(
                "Capturing a cudagraph on (%s,%s)",
                self.runtime_mode.name,
                entry.batch_descriptor,
            )
        # validate that cudagraph capturing is legal at this point.
        validate_cudagraph_capturing_enabled()

        # FL-specific (txda only): TXDA needs one eager warmup iteration
        # before capture so flaggems/triton kernels are compiled and their
        # runtime modules are loaded outside the capture stream; a first
        # launch during capture is rejected by the runtime
        # (txLaunchKernel err=0x47000003).
        #
        # The capture-safe operator rewrites must be installed *before* that
        # warmup: they add device work the unpatched path never executes (e.g.
        # ``split_ba`` allocates a scalar ``torch.zeros`` and adds it to
        # materialise a strided view). If those kernels are first compiled
        # inside the capture, the tuner's device sync invalidates the stream:
        #
        #   [libentry] config BLOCK_SIZE: ... failed to compile:
        #   TXDA error: (txDeviceSynchronize()) = Operation not permitted
        #   while the stream is capturing.
        #
        # Installing first makes the warmup exercise the same call graph the
        # capture records, so every kernel is compiled/tuned eagerly.
        if current_platform.device_type == "txda":
            from vllm_fl.dispatch.backends.vendor.txda.patches.capture_safe_ops import (
                install_capture_safe_ops,
            )

            install_capture_safe_ops()
            self.runnable(*args, **kwargs)

        input_addresses = [x.data_ptr() for x in args if isinstance(x, torch.Tensor)]
        entry.input_addresses = input_addresses
        capture_inputs = self._capture_inputs(entry, args, kwargs)
        graph = self._graph_type()

        with ExitStack() as stack:
            stack.enter_context(self._capture_context(graph))
            if self.cudagraph_options.gc_disable:
                stack.enter_context(patch("gc.collect", lambda *args, **kwargs: None))
                stack.enter_context(
                    patch(
                        "torch.accelerator.empty_cache",
                        lambda *args, **kwargs: None,
                    )
                )
                stack.enter_context(
                    patch(
                        "vllm_fl.platform.PlatformFL.empty_cache",
                        lambda *args, **kwargs: None,
                    )
                )

            if self.graph_pool is not None:
                set_graph_pool_id(self.graph_pool)
            else:
                set_graph_pool_id(current_platform.graph_pool_handle())

            # Sync offloader's copy stream before capture if available.
            with suppress(ImportError, RuntimeError):
                from vllm.model_executor.offloader.base import get_offloader

                get_offloader().sync_prev_onload()

            # FL-specific (txda only): torch_txda's ExchangeDevice ->
            # txSetDevice resets the current stream to the device default
            # stream, and flaggems wraps every triton kernel launch in a
            # device guard — without neutralizing it during capture, kernels
            # are diverted to the default stream and the capture is
            # corrupted. The default "global" capture_error_mode also makes
            # the tsingmicro triton launcher reject kernel launches
            # (txLaunchKernel err=0x47000003); "relaxed" captures and
            # replays correctly. Other platforms take the exact previous
            # capture path.
            capture_ctx = nullcontext()
            capture_kwargs: dict[str, Any] = {}
            if current_platform.device_type == "txda":
                from vllm_fl.dispatch.backends.vendor.txda.patch import (
                    capture_guard_context,
                )

                capture_ctx = capture_guard_context()
                capture_kwargs["capture_error_mode"] = "relaxed"
                # The capture-safe operator rewrites were already installed
                # before the eager warmup at the top of this method, so the
                # warmup compiled their kernels outside the capture stream.

            # FL-specific: use platform-agnostic graph capture while
            # preserving the explicit stream used by vLLM v0.28.0.
            capture_scope = (
                self.graph_runtime.capture_scope(get_forward_context())
                if self.graph_runtime is not None
                else nullcontext()
            )
            with (
                capture_scope,
                capture_ctx,
                current_platform.torch_device_fn.graph(
                    graph,
                    pool=self.graph_pool,
                    stream=_graph_capture_stream(),
                    **capture_kwargs,
                ),
            ):
                output = self.runnable(*args, **kwargs)
                with suppress(ImportError, RuntimeError, UnboundLocalError):
                    get_offloader().join_after_forward()
                if self.cudagraph_options.weak_ref_output:
                    output = self._weak_ref_output(output)

        entry.output = self._weak_ref_output(output)
        entry.graph = graph
        self._finish_capture_inputs(entry, capture_inputs)

        compilation_counter.num_cudagraph_captured += 1

        # important: we need to return the output, rather than
        # the weak ref of the output, so that pytorch can correctly
        # manage the memory during graph capture
        return output

    def _validate_replay_addresses(self, entry, args):
        if self.is_debugging_mode:
            # check if the input addresses are the same
            new_input_addresses = [
                x.data_ptr() for x in args if isinstance(x, torch.Tensor)
            ]
            assert new_input_addresses == entry.input_addresses, (
                f"Input addresses for cudagraphs are different "
                f"during replay. Expected {entry.input_addresses}, "
                f"got {new_input_addresses}"
            )

    def _replay_graph(self, entry, args, kwargs):
        self._validate_replay_addresses(entry, args)
        # Sync offloader before replay if available.
        with suppress(ImportError, RuntimeError):
            from vllm.model_executor.offloader.base import get_offloader

            get_offloader().sync_prev_onload()
        if current_platform.device_type == "npu":
            current_platform.torch_device_fn.synchronize()
        if self.graph_runtime is not None:
            with self.graph_runtime.replay_scope(get_forward_context()):
                entry.graph.replay()
        else:
            entry.graph.replay()
        if current_platform.device_type == "ptpu" and self.is_debugging_mode:
            logger.debug(
                "Sunrise graph replay completed runtime_mode=%s batch_descriptor=%s",
                self.runtime_mode.name,
                entry.batch_descriptor,
            )
        return entry.output
