# Copyright (c) 2025 BAAI. All rights reserved.

import logging

from vllm.model_executor.custom_op import CustomOp, PluggableLayer

from .activation import *  # noqa F403 F401
from .fused_moe import *  # noqa F403 F401
from .layernorm import *  # noqa F403 F401
from .rotary_embedding import *  # noqa F403 F401

logger = logging.getLogger(__name__)

# Mapping from OOT operator name (op_name, internal/whitelist) to (class, registration_name).
# registration_name is passed to CustomOp.register_oot and must match what vLLM uses
# when looking up the OOT op (typically the base class name).
# item example as follows:
# op_name: (class, registration_name of vllm's CustomOp.register_oot)
# note: cannot control inner gems op of UnquantizedFusedMoEMethodFL via env variable.
OOT_OPS = {
    "silu_and_mul": (SiluAndMulFL, "SiluAndMul"),  # noqa F405
    "gelu_and_mul": (GeluAndMulFL, "GeluAndMul"),  # noqa F405
    "rms_norm": (RMSNormFL, "RMSNorm"),  # noqa F405
    "rotary_embedding": (RotaryEmbeddingFL, "RotaryEmbedding"),  # noqa F405
    # NOTE: fused_moe is NOT registered via PluggableLayer/CustomOp.register_oot.
    # In vLLM 0.28.0, FusedMoEFactory is a function (not a class), so the
    # PluggableLayer OOT path is incompatible.  Instead, FusedMoEFL is injected
    # via monkey-patch in register_oot_ops() below.
    # "fused_moe": (FusedMoEFactoryFL, "FusedMoEFactory"),
    # unquantized_fused_moe_method is also handled via FusedMoEFL factory —
    # no separate registration needed.
    # "unquantized_fused_moe_method": (UnquantizedFusedMoEMethodFL, "UnquantizedFusedMoEMethod"),
}


def _patch_unquantized_moe_oracle(*, native: bool = False) -> None:
    """
    Monkey-patch the upstream select_unquantized_moe_backend so it does not
    short-circuit to (OOT, None) on our platform.  Instead it falls through
    to the normal CUDA/ROCm backend priority selection — the same logic that
    select_unquantized_moe_backend_oot uses.

    This is needed when FusedMoEFL is NOT registered (PREFER_ENABLED=0 or
    fused_moe blacklisted): without the patch, the in-tree UnquantizedFusedMoEMethod
    would get (OOT, None), skip _setup_kernel, and crash at inference time.
    """
    import vllm.model_executor.layers.fused_moe.oracle.unquantized as _oracle_mod

    from vllm_fl.ops.fused_moe.fused_moe_utils import select_unquantized_moe_backend_oot

    selector = select_unquantized_moe_backend_oot
    if native:
        from vllm_fl.ops.fused_moe.fused_moe_utils import _native_unquantized_selector

        selector = _native_unquantized_selector
    _oracle_mod.select_unquantized_moe_backend = selector
    # Also patch the import in unquantized_fused_moe_method module
    import vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method as _method_mod

    _method_mod.select_unquantized_moe_backend = selector
    logger.info("Patched select_unquantized_moe_backend to bypass OOT short-circuit")


def register_oot_ops(whitelist: list[str] | None = None) -> None:
    """
    Register OOT (out-of-tree) custom operators.

    Args:
        whitelist: If provided, only register operators in this list.
                   If None, check VLLM_FL_OOT_WHITELIST env var.
                   If neither is set, register all operators.

    Operators in VLLM_FL_OOT_BLACKLIST or platform config oot_blacklist
    will be excluded from registration.

    When fused_moe is not registered (PREFER_ENABLED=0 or blacklisted),
    the upstream select_unquantized_moe_backend oracle is monkey-patched
    so it picks native CUDA backends instead of returning (OOT, None).
    """
    from vllm.platforms import current_platform

    from vllm_fl.utils import (
        get_oot_blacklist,
        get_oot_whitelist,
        is_oot_enabled,
        use_flaggems_op,
    )

    is_nvidia = getattr(current_platform, "vendor_name", None) == "nvidia"
    # Check if OOT registration is enabled
    if not is_oot_enabled():
        # Patch the upstream oracle so in-tree FusedMoE works on this platform.
        _patch_unquantized_moe_oracle()
        return

    # Get blacklist (from env var or platform config)
    blacklist = get_oot_blacklist() or []

    # Determine which operators to register
    env_whitelist = get_oot_whitelist()
    if env_whitelist is not None:
        ops_to_register = env_whitelist
    elif whitelist is not None:
        ops_to_register = whitelist
    else:
        ops_to_register = list(OOT_OPS.keys())

    # Apply blacklist
    ops_to_register = [op for op in ops_to_register if op not in blacklist]

    # If fused_moe is excluded (blacklisted or not in whitelist), patch the
    # upstream oracle so the in-tree FusedMoE doesn't crash on OOT platforms.
    if is_nvidia and whitelist is not None and "fused_moe" not in ops_to_register:
        _patch_unquantized_moe_oracle(native=True)
    elif is_nvidia or "fused_moe" not in ops_to_register:
        _patch_unquantized_moe_oracle()

    for op_name in ops_to_register:
        if op_name not in OOT_OPS:
            logger.warning(f"OOT op '{op_name}' not found in OOT_OPS, skipping.")
            continue

        # unquantized_fused_moe_method only registers when use_flaggems_op is True
        if op_name == "unquantized_fused_moe_method" and not use_flaggems_op(op_name):
            logger.debug(f"Skipping '{op_name}': use_flaggems_op returned False")
            continue

        op_cls, registration_name = OOT_OPS[op_name]
        logger.info(f"Registering oot op: {op_name} as '{registration_name}'")
        if issubclass(op_cls, PluggableLayer):
            PluggableLayer.register_oot(
                _decorated_layer_cls=op_cls, name=registration_name
            )
        else:
            CustomOp.register_oot(_decorated_op_cls=op_cls, name=registration_name)
        # Apply Ascend NPU monkey-patches if running on NPU.
        # These replace upstream module-level functions (e.g. in qwen3_next) with
        # Ascend implementations that bypass the CustomOp/dispatch path.
        if current_platform.device_type == "npu":
            from vllm_fl.dispatch.backends.vendor.ascend.patch import (
                apply_ascend_patches,
            )

            apply_ascend_patches()

        # Apply Sunrise/PTPU monkey-patches if running on PTPU.
        if current_platform.device_type == "ptpu":
            from vllm_fl.dispatch.backends.vendor.sunrise.patch import (
                apply_sunrise_patches,
            )

            apply_sunrise_patches()

        # Apply GCU monkey-patches (Triton grid limits, etc.).
        if getattr(current_platform, "vendor_name", None) in ("gcu", "enflame"):
            from vllm_fl.dispatch.backends.vendor.gcu.patch import apply_gcu_patches

            apply_gcu_patches()
    # Kunlunxin patches must run even when no OOT operator was selected.
    from vllm_fl.dispatch.config.utils import get_platform_name

    if get_platform_name() == "kunlunxin":
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patch import (
            apply_kunlunxin_patches,
        )

        apply_kunlunxin_patches()

    # --- FusedMoEFactory monkey-patch (vLLM 0.28.0) ---
    # FusedMoEFactory is a function, not a PluggableLayer
    # subclass, so it cannot be registered via CustomOp/PluggableLayer.register_oot.
    # Instead we replace the factory function in the two places vllm imports it
    # from, so all model code transparently gets FusedMoEFL.
    # NVIDIA selects experts before weight creation through the native
    # method's oracle. Keep the original factory and model-specific hooks.
    if not is_nvidia and "fused_moe" not in (blacklist or []):
        _patch_fused_moe_factory()


def _patch_fused_moe_factory() -> None:
    """Replace ``FusedMoEFactory`` without losing target-version semantics."""
    import sys

    import vllm.model_executor.layers.fused_moe as _fused_moe_pkg
    import vllm.model_executor.layers.fused_moe.layer as _fused_moe_layer

    # vLLM 0.28 API compatibility (NOT MetaX-specific): 0.28 renamed this
    # factory to FusedMoEFactory and kept FusedMoE as a deprecated alias, so
    # patch both names.  This is a backend-agnostic rename shim -- every
    # vendor goes through it, not just metax.
    _names = ("FusedMoE", "FusedMoEFactory")
    if any(
        getattr(_fused_moe_layer, _n, None) in (FusedMoEFL, FusedMoEFactoryFL)
        for _n in _names
    ):
        # Already patched — idempotent.
        return
    originals = {_n: getattr(_fused_moe_layer, _n, None) for _n in _names}
    for _mod in (_fused_moe_layer, _fused_moe_pkg):
        for _n in _names:
            if hasattr(_mod, _n):
                setattr(_mod, _n, FusedMoEFactoryFL)

    # Model modules can import the factory before worker initialization. Patch
    # those cached module globals as well, but only when they still point to
    # the exact upstream object. Inspect stored globals directly: getattr on
    # lazy modules (for example transformers) can import unrelated models.
    for module in tuple(sys.modules.values()):
        if module is None:
            continue
        for _n in _names:
            _orig = originals.get(_n)
            if _orig is not None and vars(module).get(_n) is _orig:
                setattr(module, _n, FusedMoEFactoryFL)

    logger.info("Monkey-patched FusedMoE/FusedMoEFactory -> FusedMoEFL")
