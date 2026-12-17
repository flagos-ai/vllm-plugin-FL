# Copyright (c) 2026 BAAI. All rights reserved.

"""Runtime initialization shared by the NVIDIA and multi-vendor workers."""

from vllm.logger import init_logger

import vllm_fl.envs as fl_envs
from vllm_fl.attention.utils import patch_mm_encoder_attention
from vllm_fl.utils import get_flag_gems_whitelist_blacklist

logger = init_logger(__name__)


def _initialize_fl_runtime(rank: int) -> None:
    """Install FL dispatch hooks before model/operator construction."""
    from vllm_fl.ops.custom_ops import register_oot_ops
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", "") == "metax":
        from vllm_fl.dispatch.backends.vendor.metax.patches import ensure_patches

        # import_kernels() can patch _custom_ops while its module body is
        # still executing. Its later definitions then replace those wrappers.
        # At this worker boundary the imports above are complete; restore the
        # live bindings before any router/model caches a callable.
        ensure_patches()

    if getattr(current_platform, "vendor_name", "") == "evas":
        # The evas Triton cat/tril launcher only accepts dense, zero-offset
        # bases; densify those arguments before the op table is bound below.
        from vllm_fl.dispatch.backends.vendor.evas.patches.evas_triton_guard import (
            install_evas_triton_dense_guard,
        )

        install_evas_triton_dense_guard()
        # FlagGems promotes boolean sum to an int64 store that the EVAS
        # compiler rejects; accumulate in int32 before the op table binds.
        from vllm_fl.dispatch.backends.vendor.evas.patches.sum_dtype_guard import (
            install_evas_sum_dtype_guard,
        )

        install_evas_sum_dtype_guard()

    # CustomOp caches its selected forward method in __init__, so the
    # multimodal attention patch must run before model construction.
    patch_mm_encoder_attention()
    register_oot_ops()

    if not fl_envs.USE_FLAGGEMS:
        return

    import flag_gems

    whitelist, blacklist = get_flag_gems_whitelist_blacklist()
    should_record = rank == 0
    common = {
        "record": should_record,
        "once": True,
        "path": fl_envs.FLAGGEMS_ENABLE_OPLIST_PATH,
    }
    if whitelist:
        logger.info("[FlagGems] Enable only the following ops: %s", whitelist)
        flag_gems.only_enable(include=whitelist, **common)
    elif blacklist:
        logger.info("[FlagGems] Disable the following ops: %s", blacklist)
        from vllm.platforms import current_platform

        if getattr(current_platform, "vendor_name", None) == "amd":
            # enable(unused=...) does not actually exclude every operator in
            # FlagGems 5.4.0, which AMD depends on; see _enable_except. Scoped
            # to AMD so the other backends keep their proven call unchanged.
            _enable_except(flag_gems, blacklist, common)
        else:
            flag_gems.enable(unused=blacklist, **common)
    else:
        logger.info("[FlagGems] Enable all ops")
        flag_gems.enable(**common)

    _install_txda_flag_gems_fixes()


def _install_txda_flag_gems_fixes() -> None:
    """Apply TXDA-specific FlagGems fixes that must hold in *every* mode.

    These live here rather than in the capture-safe graph patches because they
    are not capture-specific: eager serving hits them too. The most important
    is FlagGems' ``new_zeros`` scratch allocation, which falls back to
    ``torch.empty(..., device="cuda")`` for any non-CUDA, non-pinned tensor. On
    TXDA (a ``PrivateUse1`` build with no CUDA) that raises

        AssertionError: Torch not compiled with CUDA enabled

    during FLA's chunked GDN kernel warmup, which every Qwen3.5 layer runs on
    the prefill path -- so eager mode logged one failure per layer and left the
    GDN kernels untuned ("First inference may OOM due to autotuner").
    """
    from vllm.platforms import current_platform

    if current_platform.device_type != "txda":
        return

    from vllm_fl.dispatch.backends.vendor.txda.patches.capture_safe_ops import (
        _install_new_zeros_device,
    )
    from vllm_fl.dispatch.backends.vendor.txda.patches.pos_embed_grid import (
        install_pos_embed_native,
    )
    from vllm_fl.dispatch.backends.vendor.txda.patches.uint8_cat import (
        install_uint8_cat,
    )

    _install_new_zeros_device()
    install_uint8_cat()
    install_pos_embed_native()


def _enable_except(flag_gems, blacklist: list[str], common: dict) -> None:
    """Enable every FlagGems op except *blacklist*.

    ``flag_gems.enable(unused=...)`` is not honoured for every operator in
    FlagGems 5.4.0 — blacklisted ATen overloads such as ``pow.Scalar`` still get
    their CUDA kernel replaced, which breaks backends whose Triton compiler
    rejects the generated code. Deriving an explicit whitelist from the full
    operator list keeps the exclusion effective, and falls back to ``unused=``
    when the operator list cannot be read.

    Only AMD calls this today: the other backends have a working
    ``enable(unused=...)`` path on their own stacks and this has not been
    validated on their hardware, so their behaviour is left untouched.
    """
    excluded = set(blacklist)
    try:
        all_ops = [entry[0] for entry in flag_gems._FULL_CONFIG]
    except Exception as e:  # pragma: no cover - depends on FlagGems internals
        logger.error(
            "[FlagGems] _FULL_CONFIG unavailable (%s); falling back to "
            "enable(unused=...) which may not exclude pow/float_power — "
            "AMD Triton will reject __nv_powf symbols if hit.",
            e,
        )
        flag_gems.enable(unused=blacklist, **common)
        return

    include = [op for op in all_ops if op not in excluded]
    missed = excluded.difference(all_ops)
    if missed:
        logger.warning(
            "[FlagGems] Blacklisted ops not present in the operator list: %s",
            sorted(missed),
        )
    logger.info(
        "[FlagGems] Enabling %d of %d ops (excluding %d blacklisted).",
        len(include),
        len(all_ops),
        len(all_ops) - len(include),
    )
    flag_gems.only_enable(include=include, **common)
