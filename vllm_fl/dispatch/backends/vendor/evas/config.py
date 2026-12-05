# Copyright (c) 2026 BAAI. All rights reserved.
"""Evas (LPU) centralized environment-variable configuration.

The patch-disable list lives here rather than as a raw ``os.environ.get`` call
scattered through the backend. The authoritative list of what else is tunable
lives in ``patches/registry.py``.

Usage::

    cfg = EvasConfig()
    if cfg.disable_patches:
        ...
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


def disabled_patches() -> set[str]:
    """The patch names the user disabled, parsed from either spelling.

    The single parser for this knob: the plural name is the documented one and
    the singular is a long-standing alias, and the two must decide the same
    thing wherever they are consulted (the worker-side registry and the
    EngineCore-side installer are separate entries with no shared state).

    Read live rather than from a snapshot: callers install patches from more
    than one entry point, and a value captured at import time would freeze a
    knob that a later import, a test, or an in-process reconfiguration is
    entitled to change.
    """
    raw = (
        os.environ.get("VLLM_FL_LPU_DISABLE_PATCHES", "")
        or os.environ.get("VLLM_FL_LPU_DISABLE_PATCH", "")
    )
    return {p.strip() for p in raw.split(",") if p.strip()}


@dataclass
class EvasConfig:
    """Centralized evas/LPU runtime configuration.

    All fields map to ``VLLM_FL_*`` environment variables.
    """

    # ---- Patch toggles ----
    # Comma-separated list of patch names to disable, e.g. "gdn,gemm".  A
    # snapshot of ``disabled_patches()`` taken when the config is built; the
    # installers that can run later call the function instead.
    disable_patches: set[str] = field(default_factory=disabled_patches)


# Singleton, built on first use: the snapshot above is taken once per process.
# Code that may run before the environment is final (an installer called from a
# second entry point, a test that sets a knob late) reads ``disabled_patches()``
# instead of this object.
_evas_config: Optional[EvasConfig] = None


def get_evas_config() -> EvasConfig:
    """Return the (lazy-singleton) EvasConfig."""
    global _evas_config
    if _evas_config is None:
        _evas_config = EvasConfig()
    return _evas_config
