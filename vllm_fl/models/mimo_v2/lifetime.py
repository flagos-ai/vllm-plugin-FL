# SPDX-License-Identifier: Apache-2.0
"""Collect this worker's newly loaded dynamic module during its own warmup."""
from contextlib import ExitStack, contextmanager
from functools import wraps
from threading import RLock, get_ident

from . import residual3

_LOCK = RLock()


class ModelBindings:
    def __init__(self):
        self._seen = {}
        self.exit = ExitStack()
        self.ready = False

    @contextmanager
    def compiling(self, cache):
        # The loader is restored on both normal exit and failed compilation.
        # No scan of GC, global module dictionaries or old cached kernels.
        with _LOCK:
            owner = get_ident()
            descriptor = vars(cache)["load_by_key_path"]
            if not isinstance(descriptor, classmethod):
                raise RuntimeError("Unsupported Inductor cache loader")
            original = descriptor.__func__

            @wraps(original)
            def load(cls, *args, **kwargs):
                module = original(cls, *args, **kwargs)
                if get_ident() == owner:
                    obj = getattr(module, residual3._NAME, None)
                    if obj is not None:
                        self._seen[id(obj)] = obj
                return module

            wrapper = classmethod(load)
            try:
                cache.load_by_key_path = wrapper
                yield
            finally:
                if vars(cache)["load_by_key_path"] is wrapper:
                    cache.load_by_key_path = descriptor

    def finish(self, config, install=residual3.install):
        if self.ready:
            return
        selected = [fn for fn in self._seen.values()
                    if hasattr(fn, "inductor_meta") and residual3.matches(fn)]
        if len(selected) != 1:
            raise RuntimeError(f"Expected one dynamic residual, got {len(selected)}")
        restore = install(selected[0], config)
        if not callable(restore):
            raise RuntimeError("Failed to bind MiMo residual")
        self.exit.callback(restore)
        self._seen.clear()
        self.ready = True

    def close(self):
        self.ready = False
        self._seen.clear()
        self.exit.close()


def during_compile(fn):
    @wraps(fn)
    def invoke(worker, *args, **kwargs):
        bindings = getattr(worker, "_mimo_bindings", None)
        if bindings is None or bindings.ready:
            return fn(worker, *args, **kwargs)
        from torch._inductor.codecache import PyCodeCache

        try:
            from .combo import compilation_scope
            with bindings.compiling(PyCodeCache), compilation_scope():
                return fn(worker, *args, **kwargs)
        except BaseException:
            worker._release_mimo()
            raise
    return invoke


def during_submission(fn):
    """Apply the no-retry contract only inside a bound MiMo worker call."""
    @wraps(fn)
    def invoke(worker, *args, **kwargs):
        if getattr(worker, "_mimo_bindings", None) is None:
            return fn(worker, *args, **kwargs)
        from vllm_fl.dispatch import get_default_manager

        with get_default_manager().single_submission():
            return fn(worker, *args, **kwargs)

    return invoke
