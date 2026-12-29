# Copyright (c) 2026 BAAI. All rights reserved.
"""Operator lookup across split ``flaggems_vllm`` and ``flag_gems`` packages.

In the split-package layout (``flag_gems`` for core ATen ops, ``flaggems_vllm``
for vLLM inference/fused ops), EVAS overrides for vLLM ops live in
``flaggems_vllm`` while ``flag_gems`` either omits them or exposes generic
CUDA/deprecated fallbacks.  Preferring ``flaggems_vllm`` whenever it is
installed and exports ``name`` — and falling back to ``flag_gems`` otherwise —
keeps ``vendor/evas`` compatible with both split and legacy monolithic installs.
"""

from __future__ import annotations

def _flaggems_vllm_operator(name: str):
    """Look up a public ``flaggems_vllm`` operator without importing adapters.

    vllm-plugin-fl 0.5 dropped ``dispatch.capabilities``; the lookup is the
    same two lines its ``get_flaggems_vllm_operator`` used.
    """
    try:
        import flaggems_vllm
    except ModuleNotFoundError as exc:
        if exc.name != "flaggems_vllm":
            raise
        return None
    return getattr(flaggems_vllm, name, None)


def get_gems_op(name: str, *, required: bool = True):
    """Resolve an EVAS operator from ``flaggems_vllm`` first, then ``flag_gems``."""
    fn = _flaggems_vllm_operator(name)
    if fn is not None:
        return fn

    try:
        import flag_gems
    except ImportError:
        flag_gems = None

    if flag_gems is not None:
        fn = getattr(flag_gems, name, None)
        if fn is not None:
            return fn

    if required:
        raise AttributeError(
            f"EVAS operator {name!r} not found in flaggems_vllm or flag_gems"
        )
    return None
