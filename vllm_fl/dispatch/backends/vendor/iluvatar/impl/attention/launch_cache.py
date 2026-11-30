"""Code-only bounded cache using this installed Triton's native binder.

Scoped to the two plain kernels in this experiment, with conservative fallback.
Tensors remain real launch arguments; the CoreX driver checks their pointers.
"""
from collections import OrderedDict
from threading import RLock
from triton import knobs
from triton.runtime.driver import driver
from triton.runtime._distributed import DistributedRtContext
from flagtree import _flagprism

_MISSING = object()


def _inactive_hook(hook):
    return hook is None or (type(hook) is knobs.HookChain and not hook.calls)


class BoundedLauncher:
    def __init__(self, jit, max_entries=128):
        assert max_entries > 0
        self.jit = jit
        self.max_entries = max_entries
        self.arg_names = tuple(jit.arg_names)
        self.source = jit.src
        self.cache = OrderedDict()
        self.lock = RLock()
        self.disabled = False
        self.cold_calls = self.hot_calls = self.fallback_calls = self.evictions = 0

    def _eligible(self):
        return (not self.disabled and not self.jit.pre_run_hooks
                and not self.jit.debug and not knobs.runtime.debug
                and not knobs.compilation.instrumentation_mode
                and _inactive_hook(knobs.runtime.launch_enter_hook)
                and _inactive_hook(knobs.runtime.launch_exit_hook)
                and not _flagprism._components
                and DistributedRtContext._init_count == 0
                and tuple(self.jit.arg_names) == self.arg_names
                and self.jit.src == self.source)

    def _globals_unchanged(self):
        for (name, _), (value, scope) in getattr(self.jit, 'used_global_vals', {}).items():
            if scope.get(name, _MISSING) != value:
                return False
        return True

    def _normal(self, grid, args, options):
        self.fallback_calls += 1
        return self.jit[grid](*args, **options)

    def __getitem__(self, grid):
        grid = tuple(grid)
        def call(*args, **options):
            if (not self._eligible() or not self._globals_unchanged()
                    or len(grid) not in (1, 2, 3) or options.get('debug', False)
                    or options.get('instrumentation_mode')):
                return self._normal(grid, args, options)
            device = driver.active.get_current_device()
            _, _, _, _, binder = self.jit.device_caches[device]
            # These two options match JITFunction.run under the guards above.
            options['debug'] = False
            options['instrumentation_mode'] = knobs.compilation.instrumentation_mode
            bound_args, specialization, native_options = binder(*args, **options)
            # Same inner specialization/options key as native compute_cache_key,
            # with device and grid added because a cached runner binds its grid.
            key = (device, grid, tuple(specialization), str(native_options))
            with self.lock:
                entry = self.cache.get(key)
                if entry is not None:
                    self.cache.move_to_end(key)
            if entry is not None:
                runner, _ = entry
                # New actual bound values every call; never retain input/stream.
                runner(*bound_args.values())
                self.hot_calls += 1
                return None
            compiled = self.jit[grid](*args, **options)
            self.cold_calls += 1
            if (compiled is None or compiled.metadata.target.backend != 'corex'
                    or getattr(compiled.metadata, 'tle_node_buffer_bindings', ())):
                self.disabled = True
                return compiled
            runner = compiled[grid + (1,) * (3-len(grid))]
            with self.lock:
                self.cache[key] = (runner, ())
                self.cache.move_to_end(key)
                while len(self.cache) > self.max_entries:
                    self.cache.popitem(last=False)
                    self.evictions += 1
            return compiled
        return call

    def clear(self):
        with self.lock:
            self.cache.clear()

    def stats(self):
        with self.lock:
            size = len(self.cache)
        return {'entries':size,'max_entries':self.max_entries,'cold_calls':self.cold_calls,
                'hot_calls':self.hot_calls,'fallback_calls':self.fallback_calls,'evictions':self.evictions}
