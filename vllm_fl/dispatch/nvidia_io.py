# Copyright (c) 2026 BAAI. All rights reserved.

"""Opt-in IO bridge for native vLLM CUDA entry points."""

from collections.abc import Callable
from types import MethodType
from typing import Any

from vllm_fl.dispatch.io_common import is_io_active, managed_inference_mode

_NATIVE_RUNNER_IO_METHODS = ("execute_model", "sample_tokens", "pool")


def _install_native_runner_io_methods(model_runner: Any) -> None:
    """Replace native runner inference-mode wrappers on one runner instance.

    vLLM's NVIDIA runner decorates its execution entry points
    with ``torch.inference_mode``. IO dumping needs ``torch.no_grad`` while its
    TorchDispatchMode is active. Unwrapping only that outer decorator keeps the
    native runner implementation and any inner vLLM decorators unchanged.
    """
    replacements = {}
    for method_name in _NATIVE_RUNNER_IO_METHODS:
        bound_method = getattr(model_runner, method_name, None)
        if bound_method is None or getattr(bound_method, "_vllm_fl_managed_io", False):
            continue

        method = getattr(bound_method, "__func__", bound_method)
        native_impl = getattr(method, "__wrapped__", None)
        if native_impl is None:
            raise RuntimeError(
                f"Native model runner method {method_name!r} no longer exposes "
                "the vLLM inference-mode wrapper"
            )

        managed_impl = managed_inference_mode()(native_impl)
        managed_impl._vllm_fl_managed_io = True
        replacements[method_name] = MethodType(managed_impl, model_runner)

    # Validate the complete interface before changing any runner method.
    for name, replacement in replacements.items():
        setattr(model_runner, name, replacement)


def call_worker_step(method: Callable, argument: Any) -> Any:
    """Preserve every upstream decorator unless IO tracing needs no_grad."""
    if not is_io_active():
        return method(argument)

    native_impl = getattr(method, "__wrapped__", None)
    if native_impl is None:
        raise RuntimeError(
            f"Native worker method {method.__name__!r} no longer exposes "
            "the vLLM inference-mode wrapper"
        )

    from vllm_fl.dispatch.io_dumper import advance_io_step

    output = managed_inference_mode()(native_impl)(method.__self__, argument)
    if output is not None:
        advance_io_step()
    return output
