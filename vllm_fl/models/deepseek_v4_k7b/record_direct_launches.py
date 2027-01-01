# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Opt-in launch receipts for a measured rank-zero E window. Importing this module never touches a device.

After the original worker's profile(True) succeeds, call recorder.profile_start().
After profile(False), call recorder.profile_stop() in finally. The archived session is
in provenance/direct/rank0-pid<PID>/window.json. Each successful call needs a unique
real CPU marker, same-thread module launch and correlated GPU event before use.
"""

import hashlib
import inspect
import json
import marshal
import os
import sys
import threading
from collections import Counter
from itertools import count
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


class DirectRecorder:
    def __init__(self, root, session, names, torch, cls):
        self.session = session
        self.torch = torch
        self.cls = cls
        self.names = frozenset(names)
        self.root = Path(root) / "provenance/direct" / f"rank0-pid{os.getpid()}"
        self.original = None
        self.wrapper = None
        self.active = False
        self.stopped = False
        self.started = False
        self.lock = threading.RLock()
        self.local = threading.local()
        self.sequence = count(1)
        self.functions = {}
        self.compiled = {}
        self.stacks = {}
        self.files = {}

        self.calls = []
        self.errors = Counter()
        self.skipped = Counter()
        self.inflight = 0

    def issue(self, phase, exc):
        with self.lock:
            self.errors[f"{phase}/{type(exc).__name__}: {exc}"] += 1

    def source(self, filename):
        if filename not in self.files:
            path = Path(filename)
            if not path.is_absolute() or not path.is_file():
                raise ValueError("Missing absolute Python source file")
            data = path.read_bytes()
            key = digest(data)
            self.files[filename] = key

        return self.files[filename]

    def function(self, kernel):
        key = id(kernel)
        if key not in self.compiled:
            jit = getattr(getattr(getattr(kernel, "src", None), "fn", None), "fn", None)
            code = getattr(jit, "__code__", None)
            binary = kernel.kernel
            handle = kernel.function
            if (
                code is None
                or type(handle) is not int
                or handle <= 0
                or getattr(kernel, "module", None) is None
                or not isinstance(binary, bytes | memoryview | bytearray)
                or not len(binary)
            ):
                raise ValueError(
                    "Cannot identify the launched binary, function and Python definition"
                )
            self.functions[key] = dict(
                function_handle=handle,
                kernel_name=kernel.name,
                source=code.co_filename,
                source_sha256=self.source(code.co_filename),
                definition=jit.__qualname__,
                definition_line=code.co_firstlineno,
                bytecode_sha256=digest(marshal.dumps(code)),
                binary_sha256=digest(binary),
                target=str(kernel.metadata.target),
                registers=getattr(kernel, "n_regs", None),
                shared=getattr(kernel.metadata, "shared", None),
            )
            self.compiled[key] = kernel
        return key

    def stack(self, source):
        frames = []
        frame = sys._getframe(1)
        for _ in range(56):
            if frame is None:
                break
            code = frame.f_code
            filename = code.co_filename
            if filename == source or any(
                k in filename
                for k in (
                    "/vllm/",
                    "/vllm_metax/",
                    "/vllm_fl/",
                    "/candidate/",
                    "/probe/",
                    "/flaggems_vllm/",
                    "/flag_gems/",
                )
            ):
                frames.append(
                    (
                        filename,
                        frame.f_lineno,
                        frame.f_lasti,
                        code.co_qualname,
                        self.source(filename),
                    )
                )
            frame = frame.f_back
        if not frames:
            raise ValueError("Missing verified model, candidate or source caller")
        frozen = tuple(frames)
        return self.stacks.setdefault(frozen, len(self.stacks))

    def call(self, kernel, launcher, args, kwargs):
        if not self.active or getattr(self.local, "launching", False):
            return launcher(*args, **kwargs)
        try:
            if (
                len(args) < 5
                or any(type(x) is not int for x in args[:5])
                or any(x <= 0 for x in args[:3])
                or args[4] != kernel.function
            ):
                raise ValueError(
                    "Actual C550 launcher arguments do not identify the compiled function"
                )
            capturing = self.torch.cuda.is_current_stream_capturing()
            if not capturing and args[3] != int(
                self.torch.cuda.current_stream().cuda_stream
            ):
                raise ValueError(
                    "Explicit stream differs from the current stream; capture status unverified"
                )
            with self.lock:
                if capturing:
                    self.skipped["graph_capture"] += 1
                    observe = False
                elif not self.active:
                    observe = False
                else:
                    observe = True
                    key = self.function(kernel)
                    stack = self.stack(self.functions[key]["source"])
                    seq = next(self.sequence)
                    label = f"dsv4_direct_launch_{os.getpid()}_{seq}"
                    marker = self.torch.profiler.record_function(label)
                    record = dict(
                        sequence=seq,
                        marker=label,
                        tid=threading.get_native_id(),
                        kernel=key,
                        stack=stack,
                        grid=list(args[:3]),
                        stream=args[3],
                        function_handle=args[4],
                    )
                    marker.__enter__()
                    self.inflight += 1
        except Exception as exc:
            self.issue("before_launch", exc)
            observe = False
        if not observe:
            return launcher(*args, **kwargs)
        # A model exception must propagate. Never retry the application launch just
        # because observation, marker entry, or marker exit failed.
        self.local.launching = True
        success = False
        try:
            value = launcher(*args, **kwargs)
            success = True
            return value
        finally:
            exception = sys.exc_info()
            try:
                marker.__exit__(*exception)
                record["marker_exit"] = True
            except Exception as exc:
                self.issue("marker_exit", exc)
                record["marker_exit"] = False
            finally:
                self.local.launching = False
                with self.lock:
                    record["launch_returned"] = success
                    self.calls.append(record)
                    self.inflight -= 1

    def profile_start(self):
        with self.lock:
            if self.started or self.stopped:
                raise ValueError(
                    "Direct observation supports one measured window per recorder"
                )
            self.started = True
            prop = vars(self.cls).get("run")
            if not isinstance(prop, property) or prop.fget is None:
                self.issue("start", ValueError("Missing CompiledKernel.run property"))
                return False
            if (self.root / "window.json").exists():
                self.issue(
                    "start",
                    ValueError("A direct-launch window already exists for this worker"),
                )
                return False
            try:
                path = inspect.getsourcefile(prop.fget)
                self.loader = dict(
                    path=path,
                    sha256=self.source(path),
                    line=prop.fget.__code__.co_firstlineno,
                )

                def get(kernel):
                    launcher = prop.__get__(kernel, self.cls)
                    if not self.active or kernel.name not in self.names:
                        return launcher

                    def launch(*args, **kwargs):
                        return self.call(kernel, launcher, args, kwargs)

                    return launch

                self.original = prop
                self.wrapper = property(get, prop.fset, prop.fdel, prop.__doc__)
                self.cls.run = self.wrapper
                self.active = True
                return True
            except Exception as exc:
                self.issue("start", exc)
                return False

    def profile_stop(self):
        with self.lock:
            if self.stopped:
                return None
            self.active = False
            self.stopped = True
            restored = False
            try:
                if (
                    self.wrapper is not None
                    and vars(self.cls).get("run") is self.wrapper
                ):
                    self.cls.run = self.original
                    restored = True
                elif self.wrapper is not None:
                    raise ValueError(
                        "CompiledKernel.run changed externally during observation"
                    )
            except Exception as exc:
                self.issue("restore", exc)
            if self.inflight:
                self.issue("stop", ValueError("A launch was in flight at window close"))
            self.compiled.clear()
            stacks = {
                idx: [
                    dict(file=f, line=l, bytecode_offset=b, function=q, source_sha256=h)
                    for f, l, b, q, h in frames
                ]
                for frames, idx in self.stacks.items()
            }
            receipt = dict(
                schema="dsv4-direct-v1",
                session=self.session,
                pid=os.getpid(),
                rank=0,
                arm="E",
                observer_sha256=digest(Path(__file__).read_bytes()),
                loader=getattr(self, "loader", None),
                allow_names=sorted(self.names),
                restored=restored,
                errors=dict(self.errors),
                skipped=dict(self.skipped),
                compiled=self.functions,
                stacks=stacks,
                calls=self.calls,
            )
            # Persist only after the measurement. The receiver requires a full, parseable
            # receipt; no GPU event is qualified by this file without the raw trace.
            self.root.mkdir(parents=True, exist_ok=True)
            with (self.root / "window.json").open("x") as f:
                json.dump(receipt, f, separators=(",", ":"))
                f.write("\n")

            return self.root / "window.json"


def install(worker, root, session, arm, *, names=None):
    if int(worker.rank) != 0 or arm != "E":
        return None
    import torch
    from triton.compiler.compiler import CompiledKernel

    chosen = {"Kernel", "kernel"} if names is None else set(names)
    if not chosen or any(not isinstance(v, str) or not v for v in chosen):
        raise ValueError(
            "An explicit nonempty device-kernel name allowlist is required"
        )
    recorder = getattr(worker, "_dsv4_direct_launches", None)
    if recorder is not None:
        if recorder.names != chosen or recorder.session != session:
            raise ValueError("Conflicting direct observer")
        return recorder
    recorder = DirectRecorder(root, session, chosen, torch, CompiledKernel)
    worker._dsv4_direct_launches = recorder
    return recorder
