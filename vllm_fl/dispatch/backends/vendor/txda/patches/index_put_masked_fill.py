# Copyright (c) 2026 BAAI. All rights reserved.

"""Device-only masked fill for GDN's leading-dim ``aten::index_put_`` on TXDA.

``qwen_gdn_linear_attn.py`` resets the GDN recurrent state per prefill chunk:

    initial_state = ssm_state[prefill_state_indices]
    initial_state[~prefill_has_initial_state, ...] = 0

Every new image prefill reaches this with a **leading-dim boolean mask**
(``mask.shape == inp.shape[:1]``) and a device-resident 0-d value.  On TXDA the
setitem lowers to ``aten::index_put_`` with that mask, and FlagGems routes it:

* its elementwise masked-fill fast path is gated on ``mask.shape == inp.shape``
  (a *full*-shape mask), so a leading-only mask misses it;
* the generic ``index_put_`` path then expands the mask with ``nonzero`` into
  one integer index per true element and scatters them.  ``nonzero`` performs a
  device->host readback to learn the count -- a **device-wide synchronize**.

In the graph engine the MoE AllReduce is submitted on a dedicated side stream
(``TXDAFlagCXAllReduceStream``, see ``flagcx.py``).  A CPU-side sync like this
``nonzero`` does not wait for that side stream; whichever rank reaches the sync
finds another rank's collective still pending and the two rendezvous into a
deadlock.  Warm caches do not help: it is shape-driven, so any *new* prefill
shape (a different prompt / vision token count) re-enters it.  Micro-benchmark:
the original setitem is 2-4 ms/call here; the rewrite is ~0.6 ms with zero CPU
ops.

The rewrite recognises exactly that contract -- a single boolean mask covering
the outer dimension, no accumulation, a supported dtype, a same-device 0-d
value and no storage overlap -- and writes the fill with a flat elementwise
Triton kernel.  The kernel reads the scalar through its data pointer (no
``.item()``) and indexes the per-element mask by ``idx // T`` where ``T`` is the
trailing size, so it copies just the leading mask into a unit block and streams
over ``inp``.

The hook is scoped to GDN: it wraps
``QwenGatedDeltaNetAttention._forward_core`` and enables a ``TorchDispatchMode``
only while a prefill batch runs through that method.  It does **not** register a
``PrivateUse1`` kernel for ``aten::index_put_``, so:

* every call outside the GDN forward keeps its original routing untouched;
* calls inside GDN that do not match the contract above still go through
  ``torch.ops.aten.index_put_`` unchanged, preserving FlagGems' full-shape
  masked-fill fast path when ``index_put_`` is enabled and the ATen composite
  path under the default TXDA blacklist.

Removal condition: drop this module once FlagGems' masked-fill fast path also
accepts a broadcast/leading-dim mask (or once the GDN reset stops issuing the
setitem on TXDA).
"""

from __future__ import annotations

from functools import wraps

import torch
import triton
import triton.language as tl
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.logger import init_logger

logger = init_logger(__name__)

_ATEN_INDEX_PUT = torch.ops.aten.index_put_.default

_BLOCK = 4096
# Real dtypes the Triton kernel can load/store on TXDA without float64/int64
# emulation (see the vendor descriptor's fp64_enabled/int64_enabled flags).
_SUPPORTED_DTYPES = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.uint8,
    }
)
_installed = False


@triton.jit
def _prefix_fill_kernel(inp_ptr, mask_ptr, value_ptr, N, T, BLOCK: tl.constexpr):
    """``inp.view(-1)[mask_lead.view(-1)[i // T]] = value`` for all flat ``i``.

    Divergence-free: no ``nonzero``, no host readback.  ``mask_ptr`` holds the
    leading mask broadcast over the trailing ``T`` elements.
    """
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    val = tl.load(value_ptr)
    for off in range(pid * BLOCK, N, num * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < N
        maskv = tl.load(mask_ptr + (idx // T), mask=m)
        cur = tl.load(inp_ptr + idx, mask=m)
        out = tl.where(maskv, val.to(cur.dtype), cur)
        tl.store(inp_ptr + idx, out, mask=m)


def _sm_count() -> int:
    try:
        return torch.txda.get_device_properties(0).multi_processor_count
    except Exception:  # pragma: no cover - very old TXDA runtime
        return 32


def _prefix_fill_(
    inp: torch.Tensor, mask: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    value = value if value.dtype == inp.dtype else value.to(inp.dtype)
    n = inp.numel()
    if n == 0:
        return inp
    tail = n // mask.numel()
    max_prog = max(1, min(_sm_count() * 2, 128))
    grid = (min(triton.cdiv(n, _BLOCK), max_prog),)
    _prefix_fill_kernel[grid](inp.view(-1), mask.view(-1), value, n, tail, BLOCK=_BLOCK)
    return inp


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when two on-device tensors share any byte of backing memory."""
    if a.device != b.device:
        return False
    if a.numel() == 0 or b.numel() == 0:
        return False
    try:
        a0 = a.data_ptr()
        a1 = a0 + a.numel() * a.element_size()
        b0 = b.data_ptr()
        b1 = b0 + b.numel() * b.element_size()
    except RuntimeError:  # pragma: no cover - meta tensors have no address
        return True
    return a0 < b1 and b0 < a1


def _matches_leading_mask(inp, indices, values, accumulate=False) -> bool:
    """True for the GDN contract: one bool mask over the outer dim, scalar value.

    The Triton kernel takes raw data pointers, so only accept inputs whose
    device, dtype, layout and memory ranges are known to be safe: a same-device
    0-d value, a contiguous strided input and mask, a supported dtype pair, and
    no overlap between the written input and the mask/value it reads.
    """
    if accumulate:
        return False
    if not isinstance(inp, torch.Tensor) or not isinstance(values, torch.Tensor):
        return False
    if not isinstance(indices, (list, tuple)) or len(indices) != 1:
        return False
    mask = indices[0]
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        return False
    if (
        inp.layout != torch.strided
        or mask.layout != torch.strided
        or values.layout != torch.strided
    ):
        return False
    if inp.dtype not in _SUPPORTED_DTYPES or values.dtype != inp.dtype:
        return False
    if mask.device != inp.device or values.device != inp.device:
        return False
    if values.dim() != 0 or not values.is_contiguous():
        return False
    if not inp.is_contiguous() or not mask.is_contiguous():
        return False
    if inp.numel() == 0 or mask.numel() == 0:
        return False
    # Leading dims: the mask covers ``inp``'s outer axes and nothing else.  A
    # full-shape mask is FlagGems' own fast path; leave it there.
    if mask.dim() >= inp.dim() or tuple(inp.shape[: mask.dim()]) != tuple(mask.shape):
        return False
    return not (_overlaps(inp, mask) or _overlaps(inp, values))


class _LeadingMaskFillMode(TorchDispatchMode):
    """Intercept only the GDN leading-mask reset inside ``_forward_core``.

    Non-matching calls are dispatched through the original op unchanged, so
    this does not replace or bypass any registered FlagGems/ATen kernel.
    """

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is _ATEN_INDEX_PUT:
            inp = args[0] if len(args) > 0 else kwargs.get("self")
            indices = args[1] if len(args) > 1 else kwargs.get("indices")
            values = args[2] if len(args) > 2 else kwargs.get("values")
            accumulate = args[3] if len(args) > 3 else kwargs.get("accumulate", False)
            try:
                matched = _matches_leading_mask(inp, indices, values, accumulate)
            except Exception:  # pragma: no cover - defensive contract check
                matched = False
            if matched:
                return _prefix_fill_(inp, indices[0], values)
        return func(*args, **kwargs)


def _gdn_prefill_active(attn) -> bool:
    """Whether this ``_forward_core`` call will reach the GDN state reset."""
    try:
        from vllm.forward_context import get_forward_context

        raw = getattr(get_forward_context(), "attn_metadata", None)
        if isinstance(raw, dict):
            metadata = raw.get(getattr(attn, "prefix", None))
        else:
            metadata = raw
        if metadata is None:
            # ``_forward_core`` returns after ``_warmup_prefill_kernels``.
            return False
        return int(getattr(metadata, "num_prefills", 0) or 0) > 0
    except Exception:  # pragma: no cover - depends on vLLM context internals
        # Be conservative: entering the scoped mode is always safe, it only
        # intercepts the exact leading-mask contract and delegates the rest.
        return True


def install_index_put_masked_fill() -> None:
    """Scope the device-only fill to ``QwenGatedDeltaNetAttention`` prefills."""
    global _installed
    if _installed:
        return
    from vllm.platforms import current_platform

    if current_platform.device_type != "txda":
        return
    try:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )
    except Exception:  # pragma: no cover - model module absent in some builds
        logger.debug("GDN index_put_ patch skipped: module unavailable")
        return
    if _patch_gdn_class(QwenGatedDeltaNetAttention):
        _installed = True
        logger.info("Installed TXDA GDN-scoped leading-mask index_put_ fill")


def _patch_gdn_class(cls) -> bool:
    """Wrap ``cls._forward_core`` so the fill mode is active only in prefills."""
    if getattr(cls, "_fl_txda_gdn_mask_fill", False):
        return False
    original = cls._forward_core

    @wraps(original)
    def _forward_core(self, *args, **kwargs):
        if not _gdn_prefill_active(self):
            return original(self, *args, **kwargs)
        with _LeadingMaskFillMode():
            return original(self, *args, **kwargs)

    cls._forward_core = _forward_core
    cls._fl_txda_gdn_mask_fill = True
    return True
