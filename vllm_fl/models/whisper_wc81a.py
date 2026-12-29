# SPDX-License-Identifier: Apache-2.0
"""wc81a metadata guards and process-local FlagGems registration."""

import os

ENABLED = os.getenv("FL_WHISPER_C550") == "1" and os.getenv("FL_WHISPER_WC81A") == "1"


def supports_kv(key, value, kc, vc, slots, mode, torch):
    if mode != "auto" or key.ndim != 3 or key.shape[1:] != (20, 64):
        return False
    if not (
        key.is_cuda
        and value.shape == key.shape
        and kc.ndim == 4
        and kc.shape == vc.shape
        and kc.shape[2:] == (20, 64)
        and kc.shape[0] > 0
        and kc.shape[1] > 0
    ):
        return False
    for x in (key, value, kc, vc):
        if (
            x.device != key.device
            or x.dtype != torch.float16
            or x.layout != torch.strided
            or x.is_neg()
            or x.is_conj()
        ):
            return False
    return (
        slots.ndim == 1
        and slots.device == key.device
        and slots.layout == torch.strided
        and slots.dtype in (torch.int32, torch.int64)
        and not slots.is_neg()
        and slots.numel() <= key.shape[0]
    )


def is_audio_view(x, torch):
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and x.shape == (1500, 1280)
        and x.stride() == (1, 1500)
        and not x.requires_grad
        and not x.is_neg()
    )


def wc81a_registrar(registrar):
    """Change two entries for this worker only. Keep other registrations intact."""
    from functools import wraps

    import torch

    def register(config, *args, **kwargs):
        entries = []
        names = set()
        for name, fn, *rest in config:
            if name == "stack":
                fn = _stack_wrapper(fn, torch, wraps)
                names.add(name)
            elif name == "native_layer_norm":
                fn = _norm_wrapper(fn, torch, wraps)
                names.add(name)
            entries.append((name, fn, *rest))
        if names != {"stack", "native_layer_norm"}:
            raise RuntimeError("wc81a requires FlagGems stack and native_layer_norm")
        active = registrar(tuple(entries), *args, **kwargs)
        if hasattr(active, "get_all_keys"):
            keys = set(active.get_all_keys())
            if not names.issubset(keys):
                raise RuntimeError(
                    f"Excluded wc81a operator(s): {sorted(names - keys)}"
                )
        return active

    return register


def _stack_wrapper(original, torch, wraps):
    @wraps(original)
    def stack(tensors, dim=0):
        if tensors and all(
            is_audio_view(x, torch) and x.device == tensors[0].device for x in tensors
        ):
            from .whisper_c550.wc81a_kernels import transpose

            tensors = [transpose(x) for x in tensors]
        return original(tensors, dim)

    return stack


def _norm_wrapper(original, torch, wraps):
    @wraps(original)
    def native_layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
        if (
            tuple(normalized_shape) == (1280,)
            and input.ndim > 0
            and input.shape[-1] == 1280
            and input.numel() > 0
            and input.is_cuda
            and not torch.is_grad_enabled()
            and all(
                t is None or (t.shape == (1280,) and t.device == input.device)
                for t in (weight, bias)
            )
            and all(
                t is None or (t.dtype == torch.float16 and not t.is_neg())
                for t in (input, weight, bias)
            )
        ):
            from .whisper_c550.wc81a_kernels import normalize

            return normalize(input, weight, bias, eps)
        return original(input, normalized_shape, weight, bias, eps)

    return native_layer_norm
