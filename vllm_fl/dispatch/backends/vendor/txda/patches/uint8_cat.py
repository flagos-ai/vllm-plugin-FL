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

from collections.abc import Iterable

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Where to resume when a call is not ours to rewrite: the next implementation
# below the FlagGems PrivateUse1 kernel.
_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)

# ``None`` until the first install. The dict keeps the ``torch.library.Library``
# handle (registration only lasts while it lives) and the original
# ``aten::cat`` op (the redispatch below re-enters PrivateUse1 while still on
# the stack, so it must not loop back into the wrapper).
_state: dict[str, object] = {}


def _fallback(tensors, dim):
    return _state["original"].redispatch(_FALLBACK_KEYSET, tensors, dim)


def _cat_uint8_flat(tensors: Iterable[torch.Tensor], dim: int = 0) -> torch.Tensor:
    """``torch.cat`` on uint8 by concatenating an int16 view of the bytes.

    Raises ``TypeError`` unless the inputs match the contract the rewrite
    relies on, so the caller can fall back to the real ``cat`` instead of
    producing a wrong result or an error the original operator would not
    raise. The contract:

    * non-empty input list, no tensor is empty (a zero-size slice needs no
      copying at all), ``dim`` is the outer dimension;
    * every tensor is a contiguous uint8 tensor with identical rank and
      identical sizes on every dimension except the concatenated one;
    * each slice's storage offset and element count are int16-aligned, so
      the byte range can be re-viewed as int16 exactly.
    """
    tensors = list(tensors)
    if not tensors:
        raise TypeError("empty tensor list")
    ndim = tensors[0].dim()
    dim = (dim + ndim) % ndim if ndim else 0
    if dim != 0:
        raise TypeError("only dim=0 is rewritten")

    expected_tail = tuple(tensors[0].shape[1:])
    for t in tensors:
        if t.dim() != ndim or tuple(t.shape[1:]) != expected_tail:
            # The real ``cat`` rejects mismatched non-cat dimensions; never
            # let the flat rewrite paper over that with a silently wrong
            # shape.
            raise TypeError("non-cat dimensions differ")
        if not t.is_contiguous():
            raise TypeError("tensor is not contiguous")
        if t.numel() == 0:
            raise TypeError("empty tensor slice")
        # ``view(torch.int16)`` needs the byte range to be 2-byte aligned at
        # the base *and* even in length; both must be pre-checked because
        # ``view`` raises RuntimeError, not TypeError, when they are not.
        if t.storage_offset() % 2 != 0 or t.numel() % 2 != 0:
            raise TypeError("slice is not int16-aligned")

    shape = list(tensors[0].shape)
    shape[dim] = sum(t.shape[dim] for t in tensors)
    joined = torch.cat([t.reshape(-1).view(torch.int16) for t in tensors], dim=0)
    return joined.view(torch.uint8).reshape(shape)


def install_uint8_cat() -> None:
    """Route uint8 ``aten::cat`` through the int16 flat-view rewrite."""
    if _state:
        return

    # FlagGems registers kernels through a module-level ``torch.library.Library``
    # ("aten", "IMPL"). Re-register into the same dispatch key from a fresh
    # handle: ``flag_gems.aten_lib`` is not reliably the live registration
    # object after enable(), and impl() on a stale handle is silently ignored.
    _state["lib"] = torch.library.Library("aten", "IMPL")
    _state["original"] = torch.ops.aten.cat.default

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
            _state["lib"].impl(op, fn, "PrivateUse1")
            registered += 1
        except Exception:  # pragma: no cover - optional operator
            continue

    if registered == 0:
        logger.warning("Could not override aten cat on PrivateUse1 for TXDA")
        return
    logger.info("Installed TXDA uint8 cat rewrite (%d ops)", registered)
