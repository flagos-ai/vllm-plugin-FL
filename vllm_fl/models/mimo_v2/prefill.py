# SPDX-License-Identifier: Apache-2.0
"""One per-worker immutable set of preselected public operations."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable

import torch

from vllm_fl.dispatch import resolve_op


@dataclass(frozen=True)
class Prefill:
    merge: Callable
    aq: Callable
    align: Callable
    sequence: Callable


def create_prefill():
    return Prefill(
        resolve_op("mimo_merge_out"),
        resolve_op("mimo_aq_out"),
        resolve_op("mimo_align_routes"),
        torch.ops.aten.arange.default,
    )



_ACTIVE = ContextVar("mimo_handle_owner", default=None)


@contextmanager
def handle_scope(owner):
    storage = {}
    owner.exit.callback(storage.clear)
    token = _ACTIVE.set(storage)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def handles_for(device, factory):
    storage = _ACTIVE.get()
    if storage is None:
        raise RuntimeError("MiMo handles must belong to a loading worker")
    if device not in storage:
        storage[device] = factory(device)
    return storage[device]
