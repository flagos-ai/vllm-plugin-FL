# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Install one model-owned eager specialization. Never patch a global class."""

import ast
import hashlib
import inspect
import textwrap

import torch

from vllm_fl.dispatch import resolve_op

_NAME = "triton_red_fused_fused_add_rms_norm_1"
_ABI = "ce32a576ca5037c97fc1ac4b4d7f1a72db872bc9849db7c3f2ca5cff717d1b24"


def matches(target):
    if target.inductor_meta.get("kernel_name") != _NAME or len(target.launchers) != 1:
        return False
    config = target.launchers[0].config
    if (config.num_warps, config.num_stages) != (8, 1):
        return False
    if config.kwargs.get("R0_BLOCK") != 2048 or config.kwargs.get("XBLOCK") != 1:
        return False
    module = ast.parse(textwrap.dedent(target.fn.src))
    fn = next(n for n in module.body if isinstance(n, ast.FunctionDef))
    body = ast.dump(ast.Module(body=fn.body, type_ignores=[]))
    return hashlib.sha256(body.encode()).hexdigest() == _ABI


def _supported(args, stream):
    if len(args) != 8:
        return False
    a, b, c, w, p, y, n, dim = args
    if type(n) is not int or not 8192 <= n <= 16384 or dim != 4096:
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if stream != torch.cuda.current_stream().cuda_stream:
        return False
    spans = []
    for i, t in enumerate((a, b, c, w, p, y)):
        if not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16:
            return False
        if not t.is_cuda or t.device != a.device:
            return False
        if t.requires_grad and (i != 3 or torch.is_grad_enabled()):
            return False
        if not t.is_contiguous() or t.data_ptr() % 16:
            return False
        if tuple(t.shape) != ((4096,) if i == 3 else (n, 4096)):
            return False
        spans.append((t.data_ptr(), t.data_ptr() + 2 * t.numel()))
    spans.sort()
    return all(x[1] <= z[0] for x, z in zip(spans, spans[1:]))


def install(target, model_config):
    """Bind after warm-up and before admitting requests. Return an undo callback."""
    if "MiMoV2OmniForCausalLM" not in (model_config.hf_config.architectures or []):
        return None
    old = target.run
    undo = getattr(old, "_mimo_restore", None)
    if undo is not None:
        return undo
    if not matches(target):
        return None
    api = resolve_op("residual3_rms_norm")
    inspect.signature(api).bind(*([None] * 6), epsilon=1.0e-6)

    def launch(*args, stream, **kwargs):
        if kwargs or not _supported(args, stream):
            return old(*args, stream=stream, **kwargs)
        a, b, c, w, p, y = args[:6]
        # A read-only nn.Parameter can keep its training flag in inference.
        # Share the exact same weight storage. No casts or output aliasing.
        if isinstance(w, torch.Tensor) and w.requires_grad:
            w = w.detach()
        return api(a, b, c, w, p, y, epsilon=1.0e-6)

    def restore():
        if target.run is launch:
            target.run = old

    launch._mimo_restore = restore
    try:
        target.run = launch
    except BaseException:
        restore()
        raise
    return restore
