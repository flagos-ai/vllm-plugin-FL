# SPDX-License-Identifier: Apache-2.0
"""Opt-in rank-zero slot-mapping evidence for the C550 text embedding example."""

import base64
import hashlib
import inspect
import json
import os
import sys
import uuid
from functools import wraps
from importlib import metadata
from pathlib import Path


def _wheel_digest(dist, cls):
    """Check the loaded file, as multiple wheels can own the triton namespace."""
    path = Path(inspect.getfile(cls)).resolve()
    digest = hashlib.sha256(path.read_bytes())
    expected = base64.urlsafe_b64encode(digest.digest()).decode().rstrip("=")
    for item in dist.files or ():
        if item.name != path.name or Path(dist.locate_file(item)).resolve() != path:
            continue
        if item.hash and item.hash.mode == "sha256" and item.hash.value == expected:
            return digest.hexdigest()
    raise ValueError("Active Triton implementation differs from FlagTree RECORD")


class SlotObserver:
    """Wrap only the loaded slot kernel. Never serialize device pointers."""

    def __init__(self, directory):
        from triton.compiler.compiler import CompiledKernel, make_backend

        self.root = Path(directory)
        self.root.mkdir()
        self.session = uuid.uuid4().hex
        self.window = None
        self.handles = {}
        dist = metadata.distribution("flagtree")
        loader = _wheel_digest(dist, CompiledKernel)
        original = CompiledKernel._init_handles

        @wraps(original)
        def init(kernel, *args, **kwargs):
            unloaded = getattr(kernel, "module", None) is None
            result = original(kernel, *args, **kwargs)
            if unloaded and kernel.module is not None:
                self._bind(kernel, dist, loader, make_backend)
            return result

        CompiledKernel._init_handles = init

    def _bind(self, kernel, dist, loader, make_backend):
        module = sys.modules.get("vllm.v1.worker.block_table")
        owner = getattr(module, "ComputeSlotMappingKernel", None)
        fn = getattr(getattr(getattr(kernel, "src", None), "fn", None), "fn", None)
        if owner is None or fn is None or fn is not getattr(owner.kernel, "fn", None):
            return
        import torch

        backend = type(make_backend(kernel.metadata.target))
        source = Path(inspect.getsourcefile(fn))
        function = kernel.function
        if not function or not kernel.kernel or source.name != "block_table.py":
            raise ValueError("Cannot identify the loaded slot-mapping function")
        artifact = hashlib.sha256(kernel.kernel).hexdigest()
        info = dict(
            handle=self.handles.setdefault((function, artifact), len(self.handles) + 1),
            binary_sha256=artifact,
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            function=fn.__module__ + "." + fn.__qualname__,
            flagtree=dist.version,
            loader_sha256=loader,
            backend_sha256=_wheel_digest(dist, backend),
        )
        launch = kernel._run

        def observed(*args, **kwargs):
            window = self.window
            if window is None:
                return launch(*args, **kwargs)
            if len(args) < 5 or args[4] != function or kernel.function != function:
                raise ValueError("Slot-mapping function handle changed")
            calls = window["calls"]
            label = f"FL_slot_{window['nonce']}_{len(calls)}"
            with torch.profiler.record_function(label):
                result = launch(*args, **kwargs)
            calls.append(dict(**info, label=label, grid=list(args[:3]), matched=True))
            return result

        kernel._run = observed

    def begin(self):
        if self.window is not None:
            raise ValueError("Overlapping slot-mapping windows")
        pending = self.root / "pending.json"
        spec = json.loads(pending.read_bytes())
        pending.unlink()
        self.window = dict(**spec, session=self.session, pid=os.getpid(), calls=[])

    def end(self):
        window, self.window = self.window, None
        if window is None:
            raise ValueError("No active slot-mapping window")
        length = int(window["length"])
        requests = self.root.parent / "results/profile" / str(length) / "requests.json"
        if requests.is_file():
            window["requests_sha256"] = hashlib.sha256(
                requests.read_bytes()
            ).hexdigest()
        with (self.root / f"{length}.json").open("x") as stream:
            json.dump(window, stream)
