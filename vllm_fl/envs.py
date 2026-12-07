# Copyright (c) 2025 BAAI. All rights reserved.

import os
from collections.abc import Callable
from typing import Any

from vllm_fl.utils import use_flaggems

fl_vllm_environment_variables: dict[str, Callable[[], Any]] = {
    "VLLM_FL_PREFER_ENABLED": lambda: (
        os.environ.get("VLLM_FL_PREFER_ENABLED", "True").lower() in ("true", "1")
    ),
    "FLAGGEMS_ENABLE_OPLIST_PATH": lambda: os.environ.get(
        "FLAGGEMS_ENABLE_OPLIST_PATH", "/tmp/flaggems_enable_oplist.txt"
    ),
    "USE_FLAGGEMS": use_flaggems,
    "VLLM_FL_ILUVATAR_PAGED_ATTENTION": lambda: (
        os.environ.get("VLLM_FL_ILUVATAR_PAGED_ATTENTION", "0").lower() in ("1", "true")
    ),
    "VLLM_FL_ILUVATAR_FUSED_ROPE_CACHE": lambda: (
        os.environ.get("VLLM_FL_ILUVATAR_FUSED_ROPE_CACHE", "0").lower() in ("1", "true")
    ),
    "VLLM_FL_USE_FLAGGEMS_VLLM": lambda: (
        os.environ.get("VLLM_FL_USE_FLAGGEMS_VLLM", "0").lower() in ("1", "true")
    ),
}


def __getattr__(name: str):
    # lazy evaluation of environment variables
    if name in fl_vllm_environment_variables:
        return fl_vllm_environment_variables[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return list(fl_vllm_environment_variables.keys())


def is_set(name: str):
    """Check if an environment variable is explicitly set."""
    if name in fl_vllm_environment_variables:
        return name in os.environ
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
