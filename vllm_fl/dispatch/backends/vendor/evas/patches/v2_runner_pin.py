# Copyright (c) 2026 BAAI. All rights reserved.
"""Pin LPU to the V1 model runner, whatever upstream would resolve.

``VllmConfig.use_v2_model_runner`` is not a worker-side preference: the
Scheduler reads it and swaps the request-data protocol
(``v1/core/sched/scheduler.py`` folds resumed requests into
``scheduled_new_reqs``, stops populating ``CachedRequestData.all_token_ids``
and stops refreshing the V1 bookkeeping).  This plugin builds the V1 runner
only -- ``WorkerFL`` constructs ``ModelRunnerFL`` regardless of the flag -- so
a True value would pair a V2 Scheduler with a V1 runner: a resumed request
would take the streaming branch and have its output history cleared, and an
async step would read ``all_token_ids``, which that protocol does not provide.

The flag can resolve True without any opt-in: upstream ships a default
architecture list (``DEFAULT_V2_MODEL_RUNNER_ARCHITECTURES``, which contains
``Qwen3ForCausalLM``), LPU reports ``HAS_TRITON`` True, and none of the
unsupported-feature gates apply to our recipes.  An explicit request for V2 is
refused instead of silently ignored: what is missing is the runner, not a
preference.

Installed from the plugin's ``register_model()`` hook (``vllm_fl/__init__.py``),
because the value is consumed in the EngineCore process, which runs neither
``apply_evas_patches()`` nor ``register_oot_ops()`` -- the same reason
``kv_config_unpacked`` has a call site there.  Deliberately not a ``PatchSpec``:
a correctness pin for the runner protocol is not an A/B arm, and making it
disable-able would let a knob silently restore the mismatch it removes.
"""

from __future__ import annotations

import os

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV_V2_MODEL_RUNNER = "VLLM_USE_V2_MODEL_RUNNER"

# Idempotency marker on vllm.config.vllm.VllmConfig.
_PINNED_ATTR = "_fl_lpu_v1_runner_pinned"


def _requested_v2(explicit: str) -> bool:
    """Whether ``explicit`` asks for the V2 runner, in vLLM's own dialect.

    The variable is parsed upstream by ``envs.maybe_convert_bool``, i.e.
    ``bool(int(value))``: ``+0``/``00``/``-0`` all mean False and a non-numeric
    value raises there.  Deciding with a spelling list of our own would refuse
    values vLLM accepts and accept values vLLM cannot parse (which then raise
    from inside the resolver, where the traceback names envs.py, not this pin).
    """
    from vllm.envs import maybe_convert_bool

    try:
        return bool(maybe_convert_bool(explicit))
    except ValueError:
        raise RuntimeError(
            f"{ENV_V2_MODEL_RUNNER}={explicit!r} is not a value vLLM can parse: "
            "the variable is read as bool(int(value)), so use 0/1 (or unset "
            "it). This plugin pins LPU to the V1 model runner and refuses to "
            "guess at a spelling the framework itself would reject."
        ) from None


def apply_v2_runner_pin() -> bool:
    """Keep LPU on the V1 model runner; return True when the pin is in place.

    Idempotent, and a no-op off LPU.  Raises when the environment explicitly
    asks for the V2 runner, because the plugin cannot honour it.
    """
    from vllm.platforms import current_platform

    if current_platform.device_type != "lpu":
        return False

    import vllm.config.vllm as _vllm_config

    config_cls = _vllm_config.VllmConfig
    if getattr(config_cls, _PINNED_ATTR, False):
        return True

    explicit = os.environ.get(ENV_V2_MODEL_RUNNER)
    if explicit is not None and _requested_v2(explicit):
        raise RuntimeError(
            f"{ENV_V2_MODEL_RUNNER}={explicit} is not supported on LPU: this "
            "plugin implements the V1 model runner only, and the Scheduler "
            "would follow the V2 request protocol while the worker builds "
            "ModelRunnerFL (resumed requests lose their output history, async "
            "steps read a key V2 does not provide). Unset it to run V1, or "
            "port the V2 runner contract first."
        )

    original = config_cls.use_v2_model_runner
    reported = False

    @property
    def _lpu_v1_model_runner(self):
        # The value returned is ours alone; the upstream value is reported once,
        # for the record.  Reading it is best-effort on purpose: the returned
        # False must not depend on the original resolver, which can raise for
        # reasons that have nothing to do with this pin.
        nonlocal reported
        if not reported:
            reported = True
            try:
                resolved = original.fget(self)
            except Exception as exc:  # noqa: BLE001 - reporting must not raise
                resolved = f"<unresolved: {type(exc).__name__}: {exc}>"
            logger.info(
                "[vllm_fl] LPU pins the model runner to V1; "
                "use_v2_model_runner resolved %s upstream",
                resolved,
            )
        return False

    config_cls.use_v2_model_runner = _lpu_v1_model_runner
    setattr(config_cls, _PINNED_ATTR, True)
    return True


__all__ = ["ENV_V2_MODEL_RUNNER", "apply_v2_runner_pin"]
