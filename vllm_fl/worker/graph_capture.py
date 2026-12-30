# Copyright (c) 2026 BAAI. All rights reserved.
"""Graph capture for backends providing a torch device stream API."""

from contextlib import contextmanager

from vllm.distributed.parallel_state import GraphCaptureContext
from vllm.platforms import current_platform


@contextmanager
def device_graph_capture(device, stream=None):
    """Follow the 0.36 graph capture API, including caller-owned streams."""
    backend = current_platform.torch_device_fn
    if stream is None:
        stream = backend.Stream(device=device)
    context = GraphCaptureContext(stream)
    current = backend.current_stream()
    if current != stream:
        stream.wait_stream(current)
    with backend.stream(stream):
        yield context
