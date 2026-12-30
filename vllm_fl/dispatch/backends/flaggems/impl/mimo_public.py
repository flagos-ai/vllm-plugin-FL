# SPDX-License-Identifier: Apache-2.0
"""FL registration for the optional C550 MiMo backend."""
from inspect import signature

from vllm_fl.dispatch.types import BackendImplKind, BackendPriority, OpImpl


ARG_COUNTS = {
    "mimo_publish": 3,
    "mimo_gather": 3,
    "mimo_read_tokens": 5,
    "mimo_restore_sample_and_logits": 5,

    "mimo_d16": 1,
    "mimo_swas": 1,
    "mimo_vf": 1,
    "mimo_prepare_w8a8": 1,
    "mimo_align_routes": 3,
    "mimo_w8a8_forward": 8,
    "mimo_pack_v_out": 4,
    "mimo_merge_out": 3,
    "mimo_aq_out": 3,
}


_MODEL_OPS = frozenset(ARG_COUNTS)
ARG_COUNTS["mimo_audio_bmm"] = 2


def _lookup(name):
    if name == "mimo_audio_bmm":
        # Audio uses the public generic FP32 implementation. The C550 fast
        # BMM compiler cannot lower the 101 x 101 by 101 x 64 specialization.
        from flag_gems.ops import bmm

        return bmm
    try:
        import flaggems_vllm.models.mimo_v2_6 as mimo_v2_6
    except ModuleNotFoundError as exc:
        if exc.name in ("flaggems_vllm", "flaggems_vllm.models", "flaggems_vllm.models.mimo_v2_6"):
            return None
        raise
    return getattr(mimo_v2_6, name, None)


def _available(name):
    import torch
    import flag_gems

    if (getattr(flag_gems, "vendor_name", None) != "metax"
            or not torch.cuda.is_available()
            or "c550" not in torch.cuda.get_device_name().lower()):
        return False
    api = _lookup(name)
    if not callable(api):
        return False
    extra = {"prefill": None} if name == "mimo_w8a8_forward" else {}
    signature(api).bind(*([None] * ARG_COUNTS[name]), **extra)
    return True


def _provider(name):
    # Import and cache the public symbol before the first use, never retry.
    bound = None

    def ready():
        nonlocal bound
        if not _available(name):
            return False
        bound = _lookup(name)
        return True

    def call(*args, **kwargs):
        if bound is None:
            raise RuntimeError("Unresolved MiMo operation")
        return bound(*args, **kwargs)

    call._is_available = ready
    call.__name__ = name
    return call


def register_mimo(registry, allow):
    for name in ARG_COUNTS:
        if allow(name):
            registry.register_impl(OpImpl(
                op_name=name, impl_id="default.flagos", kind=BackendImplKind.DEFAULT,
                vendor=None, priority=BackendPriority.DEFAULT, fn=_provider(name),
            ))
