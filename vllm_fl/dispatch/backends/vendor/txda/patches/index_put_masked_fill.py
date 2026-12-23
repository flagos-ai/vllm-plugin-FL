# Copyright (c) 2026 BAAI. All rights reserved.

"""Device-only masked fill for leading-dim ``aten::index_put_`` on TXDA.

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
the outer dimension, no accumulation, a scalar value -- and writes the fill with
a flat elementwise Triton kernel.  The kernel reads the scalar through its data
pointer (no ``.item()``) and indexes the per-element mask by ``idx // T`` where
``T`` is the trailing size, so it copies just the leading mask into a unit block
and streams over ``inp``.  Anything else (full-shape masks, integer indices,
broadcast/None indices, accumulate) redispatches to FlagGems' implementation
unchanged, so it keeps the existing fast path and general path.

Removal condition: drop this module once FlagGems' masked-fill fast path also
accepts a broadcast/leading-dim mask (or once the GDN reset stops issuing the
setitem on TXDA).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from vllm.logger import init_logger

logger = init_logger(__name__)

# Resume below the FlagGems PrivateUse1 kernel when a call is not ours: the
# same key set the uint8-cat rewrite uses, so unhandled calls keep the vendor
# fast path (not this module's).
_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)

_BLOCK = 4096
# Empty until install; the dict holds the live ``torch.library.Library``
# (registration only lasts while it lives) and the original aten op.
_state: dict[str, object] = {}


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


def _matches_leading_mask(inp, indices, values, accumulate) -> bool:
    """True for the GDN contract: one bool mask over the outer dim, scalar value."""
    if accumulate:
        return False
    if not isinstance(indices, (list, tuple)) or len(indices) != 1:
        return False
    mask = indices[0]
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        return False
    if mask.device != inp.device or not mask.is_contiguous():
        return False
    # Leading dims: the mask covers ``inp``'s outer axes and nothing else.  A
    # full-shape mask is FlagGems' own fast path; leave it there.
    if mask.dim() >= inp.dim() or tuple(inp.shape[: mask.dim()]) != tuple(mask.shape):
        return False
    if not inp.is_contiguous():
        return False
    return isinstance(values, torch.Tensor) and values.numel() == 1


def _index_put_(inp, indices, values, accumulate=False):
    if _matches_leading_mask(inp, indices, values, accumulate):
        return _prefix_fill_(inp, indices[0], values)
    return _state["original"].redispatch(
        _FALLBACK_KEYSET, inp, indices, values, accumulate
    )


def install_index_put_masked_fill() -> None:
    """Route the leading-mask ``index_put_`` setitem to the device-only fill."""
    if _state:
        return
    # Installing this override replaces FlagGems' ``PrivateUse1`` kernel for
    # every tensor on the process, and the fallback below redispatches *below*
    # PrivateUse1. Other non-CUDA backends (GCU among them) also dispatch
    # through ``PrivateUse1``, so refuse to install anywhere but TXDA rather
    # than silently removing their fast path.
    from vllm.platforms import current_platform

    if current_platform.device_type != "txda":
        return
    _state["lib"] = torch.library.Library("aten", "IMPL")
    _state["original"] = torch.ops.aten.index_put_.default
    try:
        _state["lib"].impl("aten::index_put_", _index_put_, "PrivateUse1")
    except Exception:  # pragma: no cover - optional operator
        logger.warning(
            "Could not override aten index_put_ on PrivateUse1 for TXDA; "
            "the GDN leading-mask reset will keep synchronizing via nonzero"
        )
        _state.clear()
        return
    logger.info("Installed TXDA device-only leading-mask index_put_ fill")
