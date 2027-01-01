# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Observe the actual rank-zero worker and the binaries its active Triton backend loads."""

import base64
import hashlib
import inspect
import json
import os
import sys
import time
from functools import cache, wraps
from importlib import metadata
from pathlib import Path


def observe(worker):
    root = Path(os.environ["DSV4_CAPTURE_ROOT"])
    session = os.environ["DSV4_CAPTURE_SESSION"]
    arm = os.environ["DSV4_CAPTURE_ARM"]
    if arm not in {"D", "E"} or not session:
        raise ValueError("Set DSV4_CAPTURE_ARM and a unique DSV4_CAPTURE_SESSION")
    proof = root / "provenance"
    proof.mkdir(parents=True, exist_ok=True)
    logfile = proof / f"rank0-pid{os.getpid()}.jsonl"

    def write(kind, **fields):
        with logfile.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    dict(
                        evidence_kind=kind,
                        session=session,
                        arm=arm,
                        rank=int(worker.rank),
                        pid=os.getpid(),
                        unix_ns=time.time_ns(),
                        **fields,
                    )
                )
                + "\n"
            )

    @cache
    def snapshot(path):
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        return {"sha256": digest}

    # Validate the active bytes against the installed RECORD. Some images contain two
    # distributions that both list the same triton/ Python paths.
    @cache
    def record_index(package):
        try:
            dist = metadata.distribution(package)
        except metadata.PackageNotFoundError:
            return None, {}
        return dist.version, {
            Path(dist.locate_file(f)).resolve(): f.hash
            for f in dist.files or ()
            if f.hash and f.hash.mode == "sha256"
        }

    @cache
    def verified(path, package):
        version, files = record_index(package)
        if path not in files:
            return None
        actual = (
            base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest())
            .decode()
            .rstrip("=")
        )
        return version if actual == files[path].value else None

    worker_class = type(worker)
    write(
        "worker_ready",
        worker=worker_class.__module__ + "." + worker_class.__qualname__,
        source=snapshot(Path(inspect.getfile(worker_class))),
        plugins=os.getenv("VLLM_PLUGINS"),
    )

    def profile_sources():
        loaded = {}
        for prefix in ("vllm_fl", "flag_gems", "flaggems_vllm", "flagtree", "flagcx"):
            modules = sorted(
                m for m in sys.modules if m == prefix or m.startswith(prefix + ".")
            )
            if modules:
                module_path = getattr(sys.modules.get(prefix), "__file__", None)
                loaded[prefix] = {"modules": modules, "entry_file": module_path}
                if module_path and Path(module_path).is_file():
                    loaded[prefix]["entry_snapshot"] = snapshot(Path(module_path))
        write("profile_start_modules", loaded=loaded)

    worker._dsv4_profile_source_receipt = profile_sources
    if arm == "D":
        return
    try:
        from triton.compiler.compiler import CompiledKernel, make_backend

        loader = Path(inspect.getfile(CompiledKernel)).resolve()
        original = CompiledKernel._init_handles
        if getattr(original, "_dsv4_observed", False):
            return
        tree_loader = verified(loader, "flagtree")
        write(
            "loader_ready",
            loader=str(loader),
            loader_snapshot=snapshot(loader),
            flagtree_record_version=tree_loader,
        )
    except (ImportError, ValueError, OSError, AttributeError, TypeError) as exc:
        write("unresolved_loader", reason=str(exc))
        return

    def record(kernel):
        backend_path = Path(
            inspect.getfile(type(make_backend(kernel.metadata.target)))
        ).resolve()
        compiler_tree = verified(backend_path, "flagtree")
        jit = getattr(getattr(kernel.src, "fn", None), "fn", None)
        source = inspect.getsourcefile(jit) if inspect.isfunction(jit) else None
        if not source or not Path(source).is_file():
            source = getattr(kernel.src, "path", None)
        if not source or not Path(source).is_file():
            (source,) = [
                p
                for p in getattr(kernel, "metadata_group", {}).values()
                if str(p).endswith(".ttir")
            ]
        path = Path(source).resolve()
        providers = []
        if tree_loader and tree_loader == compiler_tree:
            providers.append("flagtree")
        source_packages = {}
        for package in ("flag-gems", "flaggems-vllm"):
            version = verified(path, package)
            if version:
                source_packages[package] = version
        if source_packages:
            providers.append("flaggems")
        if not isinstance(kernel.kernel, bytes | bytearray | memoryview):
            raise ValueError("Missing loaded device binary")
        write(
            "jit_kernel_loaded",
            kernel_name=kernel.name,
            providers=providers,
            artifact_sha256=hashlib.sha256(kernel.kernel).hexdigest(),
            target=str(kernel.metadata.target),
            source_path=str(path),
            source_snapshot=snapshot(path),
            source_packages=source_packages,
            compiler_path=str(backend_path),
            compiler_snapshot=snapshot(backend_path),
            flagtree_record_version=compiler_tree
            if tree_loader == compiler_tree
            else None,
        )

    @wraps(original)
    def init(kernel, *args, **kwargs):
        unloaded = getattr(kernel, "module", None) is None
        result = original(kernel, *args, **kwargs)
        if unloaded and getattr(kernel, "module", None) is not None:
            try:
                record(kernel)
            except (AttributeError, OSError, TypeError, ValueError) as exc:
                write(
                    "unresolved_load",
                    kernel_name=getattr(kernel, "name", None),
                    reason=str(exc),
                )
        return result

    init._dsv4_observed = True
    CompiledKernel._init_handles = init


def _base_instrument(worker_class):
    if not os.environ.get("DSV4_CAPTURE_ROOT"):
        return
    original_init = worker_class.init_device
    original_profile = worker_class.profile

    @wraps(original_init)
    def init_device(self, *args, **kwargs):
        if int(self.rank) == 0:
            observe(self)
        return original_init(self, *args, **kwargs)

    @wraps(original_profile)
    def profile(self, *args, **kwargs):
        if int(self.rank) == 0:
            if args[0] if args else kwargs.get("is_start", True):
                self._dsv4_profile_source_receipt()
            return original_profile(self, *args, **kwargs)
        return None

    worker_class.init_device = init_device
    worker_class.profile = profile


# Keep the stock rank-zero recorder. Correlate the two prefill JITs that
# both report "Kernel" to the profiler, only inside the measured window.


def instrument(worker_class):
    _base_instrument(worker_class)
    if not os.getenv("DSV4_CAPTURE_ROOT") or os.getenv("DSV4_CAPTURE_ARM") != "E":
        return
    original_profile = worker_class.profile

    @wraps(original_profile)
    def profile(self, *args, **kwargs):
        if int(self.rank) != 0:
            return original_profile(self, *args, **kwargs)
        if args[0] if args else kwargs.get("is_start", True):
            from .record_direct_launches import install

            recorder = install(
                self,
                Path(os.environ["DSV4_CAPTURE_ROOT"]),
                os.environ["DSV4_CAPTURE_SESSION"],
                "E",
            )
            result = original_profile(self, *args, **kwargs)
            recorder.profile_start()
            return result
        try:
            return original_profile(self, *args, **kwargs)
        finally:
            recorder = getattr(self, "_dsv4_direct_launches", None)
            if recorder is not None:
                recorder.profile_stop()

    worker_class.profile = profile
