# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Reuse the allocator between TTS requests and materialize frozen HiFT convolution weights once."""

import functools
import inspect
import types

import torch


class Overlay:
    def __init__(self, original, **attrs):
        self.original = original
        self.__dict__.update(attrs)

    def __getattr__(self, name):
        return getattr(self.original, name)


def install(model):
    m = model.model
    fn = m.tts.__func__
    if not ("empty_cache" in fn.__code__.co_names and fn.__globals__["torch"] is torch):
        raise RuntimeError("Unexpected TTS release logic")
    # Keep the original CPU delivery and stream synchronization. Only this bound generator
    # uses the local allocator policy. Other torch callers still have full cache control.
    cuda = Overlay(torch.cuda, empty_cache=lambda: None)
    scope = dict(fn.__globals__, torch=Overlay(torch, cuda=cuda))
    optimized = types.FunctionType(
        fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__
    )
    optimized.__kwdefaults__ = fn.__kwdefaults__
    m.tts = types.MethodType(optimized, m)

    if m.hift.training:
        raise RuntimeError("HiFT weights can be frozen only for inference")
    precomputed = []
    with torch.no_grad():
        for name, block in list(m.hift.named_modules()):
            if torch.nn.utils.parametrize.is_parametrized(block, "weight"):
                params = block.parametrizations.weight
                if len(params) != 1 or type(params[0]).__name__ != "_WeightNorm":
                    continue
                ref = block.weight.detach().clone()
                torch.nn.utils.parametrize.remove_parametrizations(
                    block, "weight", leave_parametrized=True
                )
                if not torch.equal(ref, block.weight):
                    raise RuntimeError("Weight norm differs after materialization")
                precomputed.append(name)

    model.inference_zero_shot = checked_zero_shot(model.inference_zero_shot)
    return len(precomputed)


class InvalidUtterance(RuntimeError):
    """No acceptable non-streaming output is available for this request."""


def waveform_state(chunks, limit=1e-3):
    import numpy as np

    if not chunks:
        return {"condition": "empty"}
    arrays = []
    for chunk in chunks:
        t = chunk.get("tts_speech")
        if t is None or t.ndim != 2 or t.shape[0] != 1 or t.device.type != "cpu":
            return {"condition": "layout"}
        x = t.detach().numpy()
        if x.dtype != np.float32:
            return {"condition": "dtype"}
        if not x.size:
            return {"condition": "empty"}
        if not np.isfinite(x).all():
            return {"condition": "nonfinite"}
        arrays.append(x)
    full = np.concatenate(arrays, axis=-1) if len(arrays) > 1 else arrays[0]
    std = float(full.std())
    dc = float(full.mean())
    bad_dc = abs(dc) > 0.9 or (
        abs(dc) > 0.2
        and (
            full.size < 2 or float(np.diff(np.signbit(full.reshape(-1))).mean()) < 1e-4
        )
    )
    if not np.isfinite(std) or not np.isfinite(dc):
        return {"condition": "nonfinite"}
    reason = "dc" if bad_dc else "low_std" if std <= limit else "ok"
    return dict(condition=reason, n=full.size, std=std, dc=dc)


def checked_zero_shot(generate):
    signature = inspect.signature(generate)
    if "stream" not in signature.parameters:
        raise ValueError("Explicit stream argument is required")

    @functools.wraps(generate)
    def checked(*args, **kwargs):
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        if call.arguments["stream"]:
            yield from generate(*args, **kwargs)
            return

        chunks = list(generate(*args, **kwargs))
        state = waveform_state(chunks)

        if state["condition"] != "ok":
            raise InvalidUtterance("Speech output rejected: " + state["condition"])
        yield from chunks

    return checked
