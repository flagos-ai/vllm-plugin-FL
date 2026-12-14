# Copyright (c) 2026 BAAI. All rights reserved.

"""
ILUVATAR backend for vllm-plugin-FL dispatch.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .iluvatar import IluvatarBackend

__all__ = ["IluvatarBackend"]


def __getattr__(name: str):
    """Load the backend and its compatibility patches on explicit access."""
    if name == "IluvatarBackend":
        from .iluvatar import IluvatarBackend

        return IluvatarBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
