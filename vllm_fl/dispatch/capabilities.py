# SPDX-License-Identifier: Apache-2.0
"""Runtime kernel and public operator capabilities shared by adapters/providers."""

import importlib

import torch

import vllm_fl.envs as fl_envs


def get_flaggems_vllm_operator(name: str):
    """Look up a public operator without importing model/attention adapters."""
    try:
        import flaggems_vllm
    except ModuleNotFoundError as exc:
        if exc.name != "flaggems_vllm":
            raise
        return None
    return getattr(flaggems_vllm, name, None)


def has_device_kernel(name: str, device_type: str) -> bool:
    """A schema or a Meta kernel alone does not implement runtime execution."""
    key = {"cuda": "CUDA", "cpu": "CPU", "xpu": "XPU"}.get(device_type, "PrivateUse1")
    try:
        return any(
            torch._C._dispatch_has_kernel_for_dispatch_key(name, k)
            for k in (key, "CompositeImplicitAutograd", "CompositeExplicitAutograd")
        )
    except RuntimeError:
        return False


def get_flaggems_operator(name: str):
    """Resolve a callable from the configured FlagGems provider."""
    if fl_envs.VLLM_FL_USE_FLAGGEMS_VLLM:
        op = get_flaggems_vllm_operator(name)
    else:
        try:
            import flag_gems
        except ModuleNotFoundError as exc:
            if exc.name != "flag_gems":
                raise
            return None
        op = getattr(flag_gems, name, None)
    return op if callable(op) else None


def get_vendor_operator(module: str, name: str):
    """Look up an installed vendor library's public operator."""
    try:
        provider = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if not (module == exc.name or module.startswith(f"{exc.name}.")):
            raise
        return None
    return getattr(provider, name, None)
