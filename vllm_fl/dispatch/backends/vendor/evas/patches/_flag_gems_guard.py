# Copyright (c) 2026 BAAI. All rights reserved.
"""Shared installation path for FlagGems runtime guards.

``only_enable(include=...)`` resolves operators through
``flag_gems.FULL_CONFIG_BY_FUNC`` and prefers the live ``flag_gems.<name>``
attribute over the function captured in a config entry.  Each guard therefore
has to rewrite all three views: the ``_FULL_CONFIG`` tuples, the by-name map,
and the module attributes.  This helper keeps that bookkeeping and its
rollback in one place so guards differ only in their entry predicate and
wrapper factory.
"""

from __future__ import annotations

from collections.abc import Callable

from ._patch_utils import is_patched, record_binding, undo_mark, undo_to


def install_flag_gems_guard(
    rewrap_entry: Callable[[tuple, dict[int, object]], tuple],
    marker: str,
) -> bool:
    """Rewrite matching FlagGems entries in all three resolution views.

    ``rewrap_entry(entry, cache)`` returns the guarded entry or the original
    one; wrappers cached by ``id(orig)`` are exposed on the live module
    attribute unless already marked with ``marker``.  Returns ``False`` when
    FlagGems or its config table is unavailable, leaving the module untouched.
    """
    try:
        import flag_gems
    except ModuleNotFoundError:
        return False

    cache: dict[int, object] = {}
    mark = undo_mark()
    try:
        config = getattr(flag_gems, "_FULL_CONFIG", None)
        if not config:
            return False
        entries = [rewrap_entry(entry, cache) for entry in config]
        if any(new is not old for new, old in zip(entries, config)):
            record_binding(flag_gems, "_FULL_CONFIG")
            flag_gems._FULL_CONFIG = tuple(entries)

        by_func = getattr(flag_gems, "FULL_CONFIG_BY_FUNC", None)
        if by_func:
            record_binding(flag_gems, "FULL_CONFIG_BY_FUNC")
            flag_gems.FULL_CONFIG_BY_FUNC = {
                name: [rewrap_entry(entry, cache) for entry in items]
                for name, items in by_func.items()
            }

        # ``_resolve_live_override`` prefers ``getattr(flag_gems, func_name)`` when
        # it differs from the config entry; bind the wrapper there as well so the
        # resolution cannot fall back to the unwrapped original.
        for wrapped in cache.values():
            name = wrapped.__name__
            current = getattr(flag_gems, name, None)
            if callable(current) and not is_patched(current, marker):
                record_binding(flag_gems, name)
                setattr(flag_gems, name, wrapped)
    except Exception:
        undo_to(mark)
        raise
    return True
