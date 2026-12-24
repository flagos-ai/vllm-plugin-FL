# Copyright (c) 2026 BAAI. All rights reserved.
"""Small helpers shared by the LPU patches."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, MutableMapping
from functools import partial
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Undo attribute and registry writes in reverse order when an install fails.
_UNDO_LOG: list[Callable[[], None]] = []
_MISSING = object()


def is_patched(obj: Any, marker: str) -> bool:
    """Return whether an object carries a truthy patch marker."""
    return bool(getattr(obj, marker, False))


def mark_patched(obj: Any, marker: str) -> None:
    """Record and set a patch marker so failed installs can roll it back."""
    record_binding(obj, marker)
    setattr(obj, marker, True)


def undo_mark() -> int:
    """Return a position in the binding log for a later ``undo_to``."""
    return len(_UNDO_LOG)


def undo_to(mark: int) -> None:
    """Restore every write recorded after ``mark``."""
    while len(_UNDO_LOG) > mark:
        undo = _UNDO_LOG.pop()
        try:
            undo()
        except Exception:  # a dead module cannot be restored
            logger.exception("evas patch rollback step failed")


def record_binding(module: Any, attr: str) -> None:
    """Record the local attribute so rollback also removes added shadows."""
    old = vars(module).get(attr, _MISSING)
    if old is _MISSING:
        _UNDO_LOG.append(partial(delattr, module, attr))
    else:
        _UNDO_LOG.append(partial(setattr, module, attr, old))


def record_mapping_entry(mapping: MutableMapping, key: Any) -> None:
    """Snapshot one registry key, preserving absence and value identity."""
    if key in mapping:
        _UNDO_LOG.append(partial(mapping.__setitem__, key, mapping[key]))
    else:
        _UNDO_LOG.append(partial(mapping.pop, key, None))


def rebind(replacements: dict[str, tuple[Any, Any]]) -> None:
    """Point loaded consumers at the replacements.

    A patch replaces a module-level function, but callers that did ``from
    module import name`` before the patch still hold the old object.  Modules
    imported afterwards read the patched attribute, so only already-loaded ones
    need the extra ``setattr``.

    ``replacements`` maps an attribute name to ``(old, new)``.
    """
    for module in list(sys.modules.values()):
        if module is None:
            continue
        if not getattr(module, "__name__", "").startswith("vllm."):
            continue
        for attr, (old, new) in replacements.items():
            if getattr(module, attr, None) is old:
                record_binding(module, attr)
                setattr(module, attr, new)


def unpack_bits(packed: np.ndarray, width: int) -> np.ndarray:
    """LSB-first bit unpack of a packed int32 mask, as bool."""
    words = np.ascontiguousarray(packed, dtype=np.uint32)
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")
    return bits[:width].astype(bool)
