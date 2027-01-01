# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Per-thread launch state for the shared 0.28 tuner and fixed masked pointwise tiles."""

import functools
import os
import threading


class Scratch:
    def __init__(self, name):
        self.name = name
        self.attr = "_cv3_thread_" + name

    def __get__(self, obj, cls):
        if obj is None:
            return self
        state = obj.__dict__.get(self.attr)
        if state is None or not hasattr(state, "value"):
            return obj.__dict__.get(self.name)
        return state.value

    def __set__(self, obj, value):
        state = obj.__dict__.get(self.attr)
        if state is None:
            state = obj.__dict__.setdefault(self.attr, threading.local())
        state.value = value


def install():
    from flag_gems.utils.libentry import LibTuner
    from triton.runtime.autotuner import Autotuner

    if getattr(Autotuner, "_cv3_safe", False):
        return
    # Each launch assigns these scratch fields before use. They must not be
    # overwritten or cleared by the other 15 threads while a kernel runs.
    for key in (
        "nargs",
        "best_config",
        "seen_tuned_metas",
        "_last_benchmark_args",
        "_last_benchmark_meta",
        "_flagtune_fallback_cache",
    ):
        setattr(Autotuner, key, Scratch(key))
    mutex = threading.Lock()

    def wrapped(original):
        @functools.wraps(original)
        def run(self, *args, **kw):
            if not getattr(self, "_cv3_selected", False):
                with mutex:
                    if not getattr(self, "_cv3_selected", False):
                        name = getattr(self.base_fn, "__name__", "")
                        configs = self.configs
                        # Keep the actual kernel and a tile from its published search
                        # space. Only masked 1-D kernels with a unique BLOCK_SIZE key.
                        if (
                            name.startswith(
                                (
                                    "mul_generic_nd_kernel",
                                    "mul_scalar_kernel",
                                    "mul_broadcast_2d_kernel",
                                    "_leaky_relu_kernel",
                                    "upsample_nearest1d_kernel",
                                    "upsample_linear1d_metax_kernel",
                                )
                            )
                            and len(configs) > 1
                            and all(set(c.kwargs) == {"BLOCK_SIZE"} for c in configs)
                            and not getattr(self, "early_config_prune", None)
                        ):

                            def key(c):
                                return (
                                    abs(c.kwargs["BLOCK_SIZE"] - 512),
                                    abs(c.num_warps - 4),
                                    abs(c.num_stages - 2),
                                )

                            choice = min(configs, key=key)
                            self.configs = [choice]

                        self._cv3_selected = True
            return original(self, *args, **kw)

        return run

    for cls in (Autotuner, LibTuner):
        cls.run = wrapped(cls.run)
    Autotuner._cv3_safe = True

    os.environ["TRITON_PRINT_AUTOTUNING"] = "0"
