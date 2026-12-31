# Copyright (c) 2026 BAAI. All rights reserved.
"""1-D element view over a tensor backing storage, for the LPU host round trip.

The only symbol here is ``storage_flat``.  Per-layer KV allocation replaced the
packed-pool window readers, and the FlagGems source this file was adapted from
no longer carries these helpers: the plugin owns the code and evolves it here.
"""

import torch


def storage_flat(t: torch.Tensor) -> torch.Tensor:
    """1-D tensor over the WHOLE backing storage of ``t``, in ``t``'s OWN dtype.

    Reading or writing it moves the entire allocation and nothing else -- the
    only transient-free route on the LPU backend.

    The view is built in ``t.dtype`` on purpose.  A dtype-reinterpreted ``set_``
    view (uint8 over a bf16 buffer, say) is a plain alias on CPU, but on LPU it
    does not carry the layout descriptor of a >=2-D tensor: a D2H through it
    reads correctly while an H2D through it writes NOTHING and raises nothing.
    Callers that want bytes can ``.view(torch.uint8)`` the result -- a
    dtype-changing *view* is fine, only a dtype-changing ``set_`` is not.
    """
    storage = t.untyped_storage()
    n = storage.nbytes() // t.element_size()
    return torch.empty(0, dtype=t.dtype, device=t.device).set_(
        storage, 0, (n,), (1,)
    )
