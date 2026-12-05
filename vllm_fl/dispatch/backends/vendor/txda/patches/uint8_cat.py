# Copyright (c) 2026 BAAI. All rights reserved.

"""uint8 ``cat`` for the DP-sharded vision path on TXDA.

The Qwen-VL family runs the vision tower on Data-Parallel shards when the
server is started with ``--mm-encoder-tp-mode data``. ``vision.py`` assembles
each rank's pixel patch slices with ``torch.cat`` on the *uint8* pixel tensor:

    pixel_values_local = torch.cat([
        pixel_values[cum_patches_per_image[i]:cum_patches_per_image[i + 1]]
        for i in image_idxs_local
    ])

On TXDA FlagGems' ``cat`` lowers each slice copy through a pointwise kernel
whose tile is ``tensor<...xi8>``. The Tsingmicro Triton backend rejects that
tile:

    'tts.get_structured_state' op operand #0 must be ptr or ranked tensor of
    ptr or ... 16/32/64-bit integers, but got 'tensor<1x1024xi8>'

so every multimodal request crashes the engine ("TXDA error: ... lowering
command failed"). uint16/uint32/uint64 tiles compile, so the workaround is to
cat the same bytes through an ``int16`` view and view the result back as
``uint8``. The byte layout is identical; only the element width of the copy
kernel changes.

Only the contiguous ``dim == 0`` case is rewritten -- that is what
``vision.py`` uses, and the flat-view trick is exact for it. Everything else
falls through to the unpatched ``cat``.

Removal condition: delete this module once the Tsingmicro Triton backend
accepts i8/uint8 tiles in pointwise kernels.
"""

from __future__ import annotations

from typing import Iterable

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_installed = False

# Registering through a ``torch.library.Library`` only lasts while the handle
# lives; keep it referenced at module scope for the process lifetime.
_aten_lib = None

# Where to resume when a call is not ours to rewrite: the next implementation
# below the FlagGems PrivateUse1 kernel.
_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)

# Set once, at install time, because the redispatch below re-enters
# PrivateUse1 while still on the stack and must not loop back into ``cat``.
_original_cat = None


def _fallback(tensors, dim):
    return _original_cat.redispatch(_FALLBACK_KEYSET, tensors, dim)


def _cat_uint8_flat(tensors: Iterable[torch.Tensor], dim: int = 0) -> torch.Tensor:
    """``torch.cat`` on uint8 by concatenating an int16 view of the bytes."""
    tensors = list(tensors)
    first = tensors[0]
    shape = list(first.shape)
    shape[dim] = sum(t.shape[dim] for t in tensors)
    # The int16 view needs both an even element count per flat buffer and a
    # last-dim stride of 1, i.e. a contiguous buffer whose base dim is the
    # outer one. ``vision.py`` slices rows out of a contiguous patch tensor.
    flats = [t.reshape(-1) for t in tensors]
    if dim not in (0, -first.ndim):
        raise TypeError("only dim=0 is rewritten")
    if any(f.numel() % 2 != 0 for f in flats):
        raise TypeError("element count is not int16-aligned")
    joined = torch.cat([f.view(torch.int16) for f in flats], dim=0)
    return joined.view(torch.uint8).reshape(shape)


def install_uint8_cat() -> None:
    """Route uint8 ``aten::cat`` through the int16 flat-view rewrite."""
    global _installed, _aten_lib
    if _installed:
        return

    # FlagGems registers kernels through a module-level ``torch.library.Library``
    # ("aten", "IMPL"). Re-register into the same dispatch key from a fresh
    # handle: ``flag_gems.aten_lib`` is not reliably the live registration
    # object after enable(), and impl() on a stale handle is silently ignored.
    aten_lib = torch.library.Library("aten", "IMPL")
    _aten_lib = aten_lib

    global _original_cat
    _original_cat = torch.ops.aten.cat.default

    # ``aten::cat`` is the default-overload schema FlagGems overrides for
    # PrivateUse1. Calls that are not uint8 fall back to the
    # CompositeExplicitAutograd implementation so the other dtypes keep their
    # normal behaviour.
    def cat(tensors, dim=0):
        tensors = list(tensors)
        if (
            not tensors
            or any(t.dtype != torch.uint8 for t in tensors)
            or any(t.layout != torch.strided for t in tensors)
            or any(t.device != tensors[0].device for t in tensors)
            or any(not t.is_contiguous() for t in tensors)
        ):
            return _fallback(tensors, dim)
        try:
            return _cat_uint8_flat(tensors, dim)
        except TypeError:
            return _fallback(tensors, dim)

    # Do NOT override ``aten::cat.out``: CompositeExplicitAutograd's ``cat``
    # implementation dispatches to ``cat.out`` again, so overriding both makes
    # the fallback bounce between them. The functional rewrite covers
    # ``vision.py``; ``cat.out`` keeps FlagGems' kernel.

    registered = 0
    for op, fn in (("aten::cat", cat),):
        try:
            aten_lib.impl(op, fn, "PrivateUse1")
            registered += 1
        except Exception:  # pragma: no cover - optional operator
            continue

    if registered == 0:
        logger.warning("Could not override aten cat on PrivateUse1 for TXDA")
        return
    logger.info("Installed TXDA uint8 cat rewrite (%d ops)", registered)
    _installed = True
