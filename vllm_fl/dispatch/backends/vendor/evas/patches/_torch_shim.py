# Copyright (c) 2026 BAAI. All rights reserved.
"""Shared skeleton for EVAS pure-torch contract shims.

A pure-torch shim replaces an upstream kernel the EVAS stack cannot lower with
a torch implementation that keeps the same call contract.  The shims share
three pieces:

* ``install_shim`` records every binding, marker and consumer rebind through
  the patch transaction undo log and sets the module latch last.  The latch is
  written directly: the group installer snapshots module latches with
  ``PatchTransaction.track_latches`` before calling the patch, so standalone
  callers that need undo must snapshot the latch themselves first.
* ``KernelShim`` adapts ``triton.jit``-style ``kernel[grid](...)`` launches to
  a plain Python ``run(grid, ...)`` body.
* ``host_list`` copies a request-scale metadata vector to host Python values.

Restore condition: each shim remains installed only while its trigger in the
module docstring holds; revert to the upstream kernel and re-run the module's
contract probe once the trigger is fixed.
"""

from __future__ import annotations

from collections.abc import MutableMapping, Sequence
from typing import Any

from ._patch_utils import bind_attribute, mark_patched, rebind


class KernelShim:
    """Triton kernel stand-in: ``kernel[grid](*args, **kwargs)``."""

    def __getitem__(self, grid: Any):
        normalized = (grid,) if isinstance(grid, int) else tuple(grid)

        def launch(*args: Any, **kwargs: Any) -> Any:
            return self.run(normalized, *args, **kwargs)

        return launch

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.run((), *args, **kwargs)

    def run(self, grid: tuple[Any, ...], *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def install_shim(
    module_globals: MutableMapping[str, Any],
    *,
    bindings: Sequence[tuple[Any, str, Any]],
    markers: Sequence[tuple[Any, str]] = (),
    replacements: dict[str, tuple[Any, Any]] | None = None,
) -> None:
    """Install one pure-torch shim and latch its owning module.

    ``bindings`` are ``(owner, attr, value)`` writes; ``markers`` attach
    idempotency markers to replacement callables; ``replacements`` redirect
    already-imported vLLM consumers from the captured originals.  The module
    ``_PATCHED`` latch is set last when the module declares one, so a failed
    group install rolls back every write and a retry starts clean.  The latch
    is assigned directly and relies on the caller (the group installer's
    ``PatchTransaction.track_latches`` or a standalone snapshot) for undo.
    """
    for owner, attr, value in bindings:
        bind_attribute(owner, attr, value)
    for obj, marker in markers:
        mark_patched(obj, marker)
    if replacements:
        rebind(replacements)
    if "_PATCHED" in module_globals:
        module_globals["_PATCHED"] = True


def host_list(values: Any) -> list[Any]:
    """Return a request-scale tensor or sequence as flat Python values."""
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "reshape"):
        values = values.reshape(-1)
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)
