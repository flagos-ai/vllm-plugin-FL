# Copyright (c) 2026 BAAI. All rights reserved.
"""Transactional helpers shared by the LPU patches."""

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


def _attribute_undo(owner: Any, attr: str) -> Callable[[], None]:
    try:
        attributes = vars(owner)
    except TypeError:
        old = getattr(owner, attr, _MISSING)
    else:
        old = attributes.get(attr, _MISSING)
    if old is _MISSING:
        return partial(delattr, owner, attr)
    return partial(setattr, owner, attr, old)


def record_binding(owner: Any, attr: str) -> None:
    """Record the local attribute so rollback also removes added shadows."""
    _UNDO_LOG.append(_attribute_undo(owner, attr))


def bind_attribute(owner: Any, attr: str, value: Any) -> Any:
    """Snapshot one attribute, install ``value`` and schedule its rollback."""
    undo = _attribute_undo(owner, attr)
    setattr(owner, attr, value)
    _UNDO_LOG.append(undo)
    return value


def mark_patched(obj: Any, marker: str) -> None:
    """Install a patch marker so failed installs can roll it back."""
    bind_attribute(obj, marker, True)


def bind_mapping_entry(
    mapping: MutableMapping, key: Any, value: Any
) -> Any:
    """Snapshot one registry key, install ``value`` and schedule its rollback."""
    if key in mapping:
        undo = partial(mapping.__setitem__, key, mapping[key])
    else:
        undo = partial(mapping.pop, key, None)
    mapping[key] = value
    _UNDO_LOG.append(undo)
    return value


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
                bind_attribute(module, attr, new)


class PatchTransaction:
    """One rollback boundary for a group of patch writes.

    Writes made through :meth:`bind`, :meth:`bind_mapping`,
    :meth:`mark_patched` and :meth:`rebind` snapshot the previous state before
    installing.  Any exception inside the context restores every write in
    reverse order, including attributes, registry entries and module latches.
    """

    def __init__(self) -> None:
        self._mark = undo_mark()
        self._closed = False

    @property
    def mark(self) -> int:
        """Position in the undo log at transaction entry."""
        return self._mark

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> PatchTransaction:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.rollback()
        else:
            self.commit()
        return False

    def rollback(self) -> None:
        if not self._closed:
            undo_to(self._mark)
            self._closed = True

    def commit(self) -> None:
        self._closed = True

    def bind(self, owner: Any, attr: str, value: Any) -> Any:
        return bind_attribute(owner, attr, value)

    def bind_mapping(self, mapping: MutableMapping, key: Any, value: Any) -> Any:
        return bind_mapping_entry(mapping, key, value)

    def mark_patched(self, obj: Any, marker: str) -> None:
        mark_patched(obj, marker)

    def rebind(self, replacements: dict[str, tuple[Any, Any]]) -> None:
        rebind(replacements)

    def track_latches(
        self, module: Any, suffixes: tuple[str, ...] = ("_PATCHED", "_APPLIED")
    ) -> None:
        """Snapshot module-level entry latches before running a patch."""
        for flag in (n for n in vars(module) if n.endswith(suffixes)):
            record_binding(module, flag)

    def require(self, condition: bool, message: str) -> None:
        """Abort the transaction before installing more writes."""
        if not condition:
            raise RuntimeError(message)


def unpack_bits(packed: np.ndarray, width: int) -> np.ndarray:
    """LSB-first bit unpack of a packed int32 mask, as bool."""
    words = np.ascontiguousarray(packed, dtype=np.uint32)
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")
    return bits[:width].astype(bool)
