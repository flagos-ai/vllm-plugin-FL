# Copyright (c) 2026 BAAI. All rights reserved.
"""LPU platform compatibility steps for the 0.5 (vLLM 0.32) port.

* ``device_properties``  -- LPU properties lack ``multi_processor_count``.
* ``scatter``            -- LPU index ops take int32 indices only.
* ``accelerator_memory`` -- route memory calls to ``torch_lpu.lpu``.
* ``events`` / ``cuda_stream`` -- Event/synchronize/empty_cache and Stream semantics.
* ``torch_compile``      -- disable Dynamo tracing on the eager LPU path.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import torch

from ._patch_utils import is_patched, mark_patched, record_binding

logger = logging.getLogger(__name__)

_PATCHED = False
_STEP_DONE: set[str] = set()

# Opt-in dropped-event audit (same contract as 0.3: one line per call site).
_AUDIT_ON = False


def _note_dropped_event(op: str, stream: Any = None) -> None:
    if not _AUDIT_ON:
        return
    frame = sys._getframe(2)
    site = f"{frame.f_code.co_filename}:{frame.f_lineno}:{op}"
    if site in _DROPPED_SITES:
        return
    _DROPPED_SITES.add(site)
    logger.warning(
        "[lpu-event] dropped %s() (stream=%r); a later synchronize() must "
        "provide the device-wide barrier",
        op,
        stream,
    )


_DROPPED_SITES: set[str] = set()


def _step_ready(name: str, installed: bool) -> bool:
    """The live slot is the authority, not a sticky done-set."""
    if installed:
        _STEP_DONE.add(name)
        return False
    _STEP_DONE.discard(name)
    return True


def _is_wrapper(fn, marker: str) -> bool:
    return marker in getattr(fn, "__qualname__", "")


def _set_binding(obj: Any, name: str, value: Any) -> None:
    record_binding(obj, name)
    setattr(obj, name, value)


# ---- device_properties ----


def _platform_device_properties() -> None:
    """Add the ``multi_processor_count`` attribute vLLM reads."""
    import torch_lpu._C

    props = torch_lpu._C._LPUDeviceProperties
    if not _step_ready("device_properties", hasattr(props, "multi_processor_count")):
        return
    _set_binding(props, "multi_processor_count", 1)
    _STEP_DONE.add("device_properties")


# ---- events ----


def _event_err_match(exc: RuntimeError) -> bool:
    msg = str(exc)
    return (
        "doesn't support synchronizing events" in msg
        or "operation not supported" in msg
    )


def _patch_event_synchronize() -> None:
    if not _step_ready(
        "event_synchronize", is_patched(torch.Event, "_lpu_event_patch")
    ):
        return
    import torch_lpu

    _OrigEvent = torch.Event

    class _LPUEvent(_OrigEvent):
        _lpu_event_patch = True
        _lpu_unrecorded = False

        def __init__(self, enable_timing=False, blocking=False, interprocess=False):
            # The base torch.Event silently accepts record()/query() on LPU
            # streams (query stays True, synchronize only raises), so an
            # error-driven mirror never engages.  Always delegate to the real
            # SDK event, exactly like the torch.cuda.Event stand-in below.
            try:
                super().__init__(
                    enable_timing=enable_timing,
                    blocking=blocking,
                    interprocess=interprocess,
                )
            except TypeError:
                # Stand-ins used by tests may not accept the keyword form.
                super().__init__()
            self._lpu_sdk = None
            self._lpu_enable_timing = enable_timing
            self._lpu_blocking = blocking

        def _lpu_sdk_event(self):
            # torch.Event cannot synchronize LPU streams on this stack, so the
            # replacement mirrors every record/wait on a real SDK event.  The
            # SDK event is the ordering object: record/wait keep their
            # cross-stream semantics instead of silently succeeding.
            event = self._lpu_sdk
            if event is None:
                event = torch_lpu.lpu.Event(
                    enable_timing=bool(self._lpu_enable_timing),
                    blocking=bool(self._lpu_blocking),
                )
                self._lpu_sdk = event
            return event

        def synchronize(self):
            return self._lpu_sdk_event().synchronize()

        def record(self, stream=None):
            self._lpu_unrecorded = False
            return self._lpu_sdk_event().record(stream)

        def wait(self, stream=None):
            return self._lpu_sdk_event().wait(stream)

        def query(self):
            return self._lpu_sdk_event().query()

        def elapsed_time(self, end_event):
            end = getattr(end_event, "_lpu_sdk", None)
            if end is None:
                return 0.0
            return self._lpu_sdk_event().elapsed_time(end)

    _set_binding(torch, "Event", _LPUEvent)

    # Redirect torch.cuda.Event on every build: a CUDA-labelled build
    # instantiates fine but record()/wait() reject LPU streams, and the V2
    # model runner allocates one unconditionally (AsyncOutput).  The stand-in
    # wraps a real LPU SDK event, so record/wait/query keep their ordering
    # contract across streams; ``synchronize`` waits on that event.
    if not is_patched(torch.cuda.Event, "_lpu_event_patch"):

        class _LPUCudaEvent:
            _lpu_event_patch = True
            _lpu_unrecorded = False

            def __init__(self, enable_timing=False, blocking=False, interprocess=False):
                self._enable_timing = enable_timing
                self._blocking = blocking
                self._lpu_sdk = None

            def _lpu_sdk_event(self):
                if self._lpu_sdk is None:
                    import torch_lpu

                    self._lpu_sdk = torch_lpu.lpu.Event(
                        enable_timing=bool(self._enable_timing),
                        blocking=bool(self._blocking),
                    )
                return self._lpu_sdk

            def record(self, stream=None):
                self._lpu_unrecorded = False
                return self._lpu_sdk_event().record(stream)

            def wait(self, stream=None):
                return self._lpu_sdk_event().wait(stream)

            def query(self):
                return self._lpu_sdk_event().query()

            def synchronize(self):
                self._lpu_sdk_event().synchronize()

            def elapsed_time(self, end_event):
                end = getattr(end_event, "_lpu_sdk", None)
                if end is None:
                    return 0.0
                return self._lpu_sdk_event().elapsed_time(end)

        _set_binding(torch.cuda, "Event", _LPUCudaEvent)


def _patch_accelerator_synchronize() -> None:
    if not _step_ready(
        "accelerator_synchronize",
        is_patched(torch.accelerator.synchronize, "_lpu_accelerator_patch"),
    ):
        return
    import torch_lpu

    _orig_sync = torch.accelerator.synchronize

    def _lpu_accelerator_synchronize(device=None):
        try:
            return _orig_sync(device)
        except RuntimeError as exc:
            if "synchronizing all streams" not in str(exc):
                raise
            if device is None:
                torch_lpu.lpu.synchronize()
            else:
                torch_lpu.lpu.synchronize(device)
            return None

    mark_patched(_lpu_accelerator_synchronize, "_lpu_accelerator_patch")
    _set_binding(torch.accelerator, "synchronize", _lpu_accelerator_synchronize)


def _patch_accelerator_empty_cache() -> None:
    if not _step_ready(
        "accelerator_empty_cache",
        is_patched(torch.accelerator.empty_cache, "_lpu_empty_cache_patch"),
    ):
        return

    def _lpu_empty_cache() -> None:
        try:
            import torch_lpu

            torch_lpu.lpu.empty_cache()
        except Exception:  # noqa: BLE001 -- a flush failure must not break inference
            return

    mark_patched(_lpu_empty_cache, "_lpu_empty_cache_patch")
    _set_binding(torch.accelerator, "empty_cache", _lpu_empty_cache)


def _platform_events() -> None:
    installed = (
        is_patched(torch.Event, "_lpu_event_patch")
        and is_patched(torch.accelerator.synchronize, "_lpu_accelerator_patch")
        and is_patched(torch.accelerator.empty_cache, "_lpu_empty_cache_patch")
        and is_patched(torch.cuda.Event, "_lpu_event_patch")
    )
    if not _step_ready("events", installed):
        return
    _patch_event_synchronize()
    _patch_accelerator_synchronize()
    _patch_accelerator_empty_cache()
    _STEP_DONE.add("events")


# ---- accelerator memory (vLLM 0.32) ----


_MEMORY_PATCHED = False


def _platform_accelerator_memory() -> None:
    """Route torch.accelerator memory APIs to their LPU counterparts.

    vLLM 0.32's ``MemorySnapshot`` calls ``torch.accelerator.memory_stats`` and
    ``get_memory_info``; both assert because the LPU allocator is not a
    ``torch._C.DeviceAllocator``.  ``torch_lpu.lpu`` exposes the same calls.
    """
    if _MEMORY_PATCHED:
        return
    import torch_lpu

    for name in (
        "memory_stats",
        "memory_allocated",
        "max_memory_allocated",
        "memory_reserved",
        "max_memory_reserved",
        "reset_peak_memory_stats",
    ):
        _set_binding(torch.accelerator, name, getattr(torch_lpu.lpu, name))
    _set_binding(
        torch.accelerator,
        "get_memory_info",
        lambda device=None: torch.lpu.mem_get_info(device),
    )
    record_binding(sys.modules[__name__], "_MEMORY_PATCHED")
    globals()["_MEMORY_PATCHED"] = True
    _STEP_DONE.add("accelerator_memory")


# ---- scatter ----


def _int32_index(index: Any) -> Any:
    if torch.is_tensor(index) and index.device.type == "lpu":
        if index.dtype == torch.int64:
            return index.to(torch.int32)
    return index


def _index_op_wrapper(name: str, fn: Any) -> Any:
    def _lpu_index_op(self, dim, index, *args, **kwargs):
        return fn(self, dim, _int32_index(index), *args, **kwargs)

    _lpu_index_op.__name__ = name
    _lpu_index_op.__qualname__ = f"Tensor.{name}._lpu_index_"
    return _lpu_index_op


def _platform_scatter() -> None:
    if not _step_ready("scatter", _is_wrapper(torch.Tensor.scatter_, "_lpu_index_")):
        return
    # These take int32 indices only, while upstream passes int64.
    for name in ("scatter_", "index_fill_", "index_copy_"):
        op = getattr(torch.Tensor, name)
        _set_binding(torch.Tensor, name, _index_op_wrapper(name, op))
    _STEP_DONE.add("scatter")


# ---- cuda_stream ----


# vLLM's V2 runner takes its main stream from ``torch.cuda.current_stream``,
# enters ``torch.cuda.stream(...)`` around its output-copy and broadcast
# streams, and probes ``is_current_stream_capturing``; the CUDA names raise
# "Torch not compiled with CUDA enabled" on this stack.  torch_lpu exposes the
# same call shapes, so redirect the whole family, not just ``Stream``.
_CUDA_STREAM_ATTRS: tuple[str, ...] = (
    "Stream",
    "current_stream",
    "default_stream",
    "set_stream",
    "stream",
    "is_current_stream_capturing",
)


def _platform_cuda_stream() -> None:
    """Redirect the ``torch.cuda`` stream family to ``torch.lpu`` on LPU."""
    installed = all(
        getattr(torch.cuda, name) is getattr(torch.lpu, name, None)
        for name in _CUDA_STREAM_ATTRS
    )
    if not _step_ready("cuda_stream", installed):
        return
    for name in _CUDA_STREAM_ATTRS:
        _set_binding(torch.cuda, name, getattr(torch.lpu, name))
    _STEP_DONE.add("cuda_stream")


# ---- torch.compile ----


def _lpu_torch_compile(
    model=None,
    *,
    fullgraph=False,
    dynamic=None,
    backend="inductor",
    mode=None,
    options=None,
    disable=False,
):
    """Eager LPU stand-in for ``torch.compile``.

    Mirror the upstream call contract: a callable model passed directly
    (with or without compiler options) is returned unchanged, while calling
    without a model returns the identity decorator.  Failing to check for a
    model before handling kwargs used to send the direct-call form into the
    decorator branch, so ``torch.compile(fn, backend="eager")(x)`` returned
    ``fn`` instead of calling it.
    """
    if model is None:
        return lambda fn: fn
    if not callable(model):
        raise TypeError("torch.compile expects a callable model")
    return model


def _platform_torch_compile() -> None:
    if not _step_ready(
        "torch_compile", is_patched(torch.compile, "_lpu_compile_patch")
    ):
        return
    mark_patched(_lpu_torch_compile, "_lpu_compile_patch")
    _set_binding(torch, "compile", _lpu_torch_compile)
    _STEP_DONE.add("torch_compile")


# ---- jit monitor ----


def _define_evas_options_fields() -> None:
    """Define ``launch_cooperative_grid`` so Triton hook formatting works."""
    try:
        from triton.backends.evas.compiler import EvasOptions

        if not hasattr(EvasOptions, "launch_cooperative_grid"):
            _set_binding(EvasOptions, "launch_cooperative_grid", False)
    except Exception:  # noqa: BLE001 - the hook no-op is the main fix
        pass


def _platform_jit_monitor() -> None:
    """Stop vLLM's JIT monitor from installing its post-compile hook.

    The hook renders every compiled kernel with
    ``options.launch_cooperative_grid``, a field flagtree's ``EvasOptions``
    does not define, so ``TritonJITFunction._call_hook`` raises
    ``AttributeError`` on the first Triton compilation that happens after
    warmup -- the monitor turns into the failure it exists to report.  On LPU
    there is nothing to monitor anyway: the path is eager only and no CUDA
    graph is captured, so a lazy compile is expected rather than suspicious.

    The attribute is also defined when missing: any other path that installs
    ``jit_post_compile_hook`` still formats options in ``_call_hook``.
    """
    _define_evas_options_fields()
    from vllm.utils import jit_monitor

    if is_patched(jit_monitor.activate, "_evas_noop"):
        _STEP_DONE.add("jit_monitor")
        return

    def activate(*args, **kwargs):
        logger.debug("evas: JIT monitor left inactive on LPU")

    mark_patched(activate, "_evas_noop")
    _set_binding(jit_monitor, "activate", activate)
    _STEP_DONE.add("jit_monitor")


# ---- entry point ----


_STEP_ORDER: tuple[str, ...] = (
    "device_properties",
    "scatter",
    "accelerator_memory",
    "events",
    "cuda_stream",
    "torch_compile",
    "jit_monitor",
)

_STEP_FUNCS = {
    "device_properties": _platform_device_properties,
    "scatter": _platform_scatter,
    "accelerator_memory": _platform_accelerator_memory,
    "events": _platform_events,
    "cuda_stream": _platform_cuda_stream,
    "torch_compile": _platform_torch_compile,
    "jit_monitor": _platform_jit_monitor,
}


def patch_platform_compat(steps=None) -> None:
    """Install the requested steps, always in canonical order (idempotent)."""
    if _PATCHED and steps is None:
        return
    global _STEP_DONE
    wanted = _STEP_ORDER if steps is None else tuple(steps)
    unknown = set(wanted) - set(_STEP_ORDER)
    if unknown:
        raise ValueError(
            f"unknown platform-compat step(s): {sorted(unknown)}; "
            f"expected a subset of {list(_STEP_ORDER)}"
        )
    # Step helpers mutate this set in place. Keep the original for undo.
    mod = sys.modules[__name__]
    record_binding(mod, "_STEP_DONE")
    _STEP_DONE = _STEP_DONE.copy()
    for name in _STEP_ORDER:
        if name in wanted:
            _STEP_FUNCS[name]()
    if steps is None:
        record_binding(mod, "_PATCHED")
        globals()["_PATCHED"] = all(name in _STEP_DONE for name in _STEP_ORDER)
