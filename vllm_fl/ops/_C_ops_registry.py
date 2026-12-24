# Copyright (c) 2025 BAAI. All rights reserved.
#
# Register namespaced vLLM op schemas so that vllm compilation passes can
# reference them for pattern matching even when the native vllm._C extension
# is not compiled for this platform.

import importlib
import logging
import os
from contextlib import suppress
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)

# These optional kernels use schema presence as an upstream capability probe.
# They are not needed by compilation pattern imports. Defining only a schema
# would suppress the real Triton/Torch fallback despite having no CUDA kernel.
_OPTIONAL_NATIVE_ONLY_OPS = frozenset(
    {
        "dsv3_fused_a_gemm",
        "fused_gdn_decode_post_conv_mtp",
        "fused_kda_decode",
        "fused_kda_chunk",
        "hadacore_transform",
        "kimi_k3_attn_res",
    }
)


@lru_cache(maxsize=1)
def _log_amd_host_view_once() -> None:
    logger.info(
        "Using the AMD ROCm zero-copy host mapping for "
        "_C::get_cuda_view_from_cpu_tensor."
    )


def _unavailable_cuda_view(tensor):
    raise RuntimeError(
        "vLLM empty builds do not provide a mapped CUDA view of CPU memory; "
        "this backend must provide an implementation or avoid mapped CPU buffers"
    )


_CPU_VIEW_OP = "get_cuda_view_from_cpu_tensor"


def _accelerator_view_from_cpu_tensor(tensor):
    """Dispatch ``_C::get_cuda_view_from_cpu_tensor`` to the vendor's mapping.

    vLLM routes UVA input buffers through this operator, which only the native
    CUDA extension provides. AMD/ROCm honours the same contract with a real
    zero-copy mapping. The vendor is resolved per call rather than at
    registration time, because schema registration can run before the platform
    shim is constructed (and in worker subprocesses that register anew).

    Detection goes through DeviceInfo, which reads the vendor straight from
    FlagGems and is therefore answerable before vLLM's platform object exists;
    ``current_platform`` is only a fallback for callers that replace it.
    """
    vendor = None
    try:
        from vllm_fl.utils import DeviceInfo

        vendor = DeviceInfo().vendor_name
    except Exception:
        try:
            from vllm.platforms import current_platform

            vendor = getattr(current_platform, "vendor_name", None)
        except Exception:
            vendor = None

    if vendor == "amd":
        from vllm_fl.dispatch.backends.vendor.amd.impl.uva import (
            get_cuda_view_from_cpu_tensor_amd,
        )

        _log_amd_host_view_once()
        return get_cuda_view_from_cpu_tensor_amd(tensor)

    return _unavailable_cuda_view(tensor)


def _unavailable_weak_ref(tensor):
    raise RuntimeError(
        "CUDA graph weak references require the vllm_fl._C extension; "
        "install the plugin with VLLM_VENDOR=cuda"
    )


# A capable GPU does not supply the absent CUTLASS kernels. Keep upstream
# selection on implementations that an EMPTY wheel actually provides.
_QUERY_OP_IMPLS = [
    ("cutlass_scaled_mm_supports_fp8", lambda cap: False),
    ("cutlass_scaled_mm_supports_block_fp8", lambda cap: False),
    ("cutlass_group_gemm_supported", lambda cap: False),
    ("cutlass_scaled_mm_supports_fp4", lambda cap: False),
    ("weak_ref_tensor", _unavailable_weak_ref),
]


def _apply_repetition_penalties_impl(
    logits: torch.Tensor,
    prompt_mask: torch.Tensor,
    output_mask: torch.Tensor,
    repetition_penalties: torch.Tensor,
) -> None:
    """Pure-torch fallback for _C::apply_repetition_penalties_."""
    rp = repetition_penalties.unsqueeze(dim=1).repeat(1, logits.size(1))
    penalties = torch.where(prompt_mask | output_mask, rp, 1.0)
    scaling = torch.where(logits > 0, 1.0 / penalties, penalties)
    logits.mul_(scaling)


# Ops that need a CUDA dispatch because vLLM calls them directly
# (not routed through FL's call_op) and only has _C kernel + torch fallback
# gated behind is_cuda checks.
_CUDA_FALLBACK_IMPLS = [
    ("apply_repetition_penalties_", _apply_repetition_penalties_impl),
]


def _swigluoai_and_mul_impl(
    out: torch.Tensor,
    input: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> None:
    """Capture-safe native fallback for ``_C::swigluoai_and_mul``.

    Mirrors ``SwigluOAIAndMul.forward_native``: the interleaved even columns
    are the gate, the odd columns are up, both clamped by ``limit``.
    """
    gate = input[..., ::2].to(torch.float32).clamp(max=limit)
    up = input[..., 1::2].to(torch.float32).clamp(min=-limit, max=limit)
    result = (up + 1.0) * gate * torch.sigmoid(gate * alpha)
    out.copy_(result)


def _gather_cache_rows(
    src_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq: torch.Tensor,
    pos: torch.Tensor,
) -> torch.Tensor:
    page_size = src_cache.shape[1]
    block_ids = block_table[seq, pos // page_size].to(torch.long)
    slot = block_ids * page_size + (pos % page_size)
    flat_cache = src_cache.reshape(-1, src_cache.shape[-1])
    return flat_cache[slot]


def _maybe_dequant_cache_rows(
    rows: torch.Tensor,
    scale: torch.Tensor | None,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    if rows.dtype == target_dtype:
        return rows
    if rows.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and scale is not None:
        return (rows.to(torch.float32) * scale.to(torch.float32)).to(target_dtype)
    return rows.to(target_dtype)


def _gather_and_maybe_dequant_cache_impl(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    token_to_seq: torch.Tensor,
    num_tokens: int,
    kv_cache_dtype: str,
    scale: torch.Tensor,
    seq_starts: torch.Tensor | None = None,
) -> None:
    """Vectorized, capture-safe fallback for MLA context cache gather."""
    del kv_cache_dtype
    if num_tokens <= 0:
        return
    device = src_cache.device
    tokens = torch.arange(num_tokens, device=device, dtype=torch.long)
    seq = token_to_seq.reshape(-1)[:num_tokens].to(device=device, dtype=torch.long)
    cu_seq_lens = cu_seq_lens.to(device=device, dtype=torch.long)
    pos = tokens - cu_seq_lens[seq]
    if seq_starts is not None:
        pos = pos + seq_starts.to(device=device, dtype=torch.long)[seq]
    rows = _gather_cache_rows(src_cache, block_table, seq, pos)
    out = dst[:num_tokens]
    rows = _maybe_dequant_cache_rows(rows, scale, out.dtype).reshape(out.shape)
    out.copy_(rows)


def _cp_gather_cache_impl(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    batch_size: int,
    seq_starts: torch.Tensor | None = None,
) -> None:
    """Vectorized, capture-safe fallback for ``_C_cache_ops::cp_gather_cache``."""
    num_tokens = dst.shape[0]
    if num_tokens <= 0 or batch_size <= 0:
        return
    device = src_cache.device
    tokens = torch.arange(num_tokens, device=device, dtype=torch.long)
    cu_seq_lens = cu_seq_lens.to(device=device, dtype=torch.long)
    seq = torch.searchsorted(cu_seq_lens[1:], tokens, right=True)
    seq = seq.clamp(max=batch_size - 1)
    pos = tokens - cu_seq_lens[seq]
    if seq_starts is not None:
        pos = pos + seq_starts.to(device=device, dtype=torch.long)[seq]
    rows = _gather_cache_rows(src_cache, block_table, seq, pos)
    dst.copy_(rows.reshape(dst.shape))


# Ops whose schema exists in the empty build but whose native kernels live in
# vllm._C / _C_cache_ops. CompositeExplicitAutograd makes the fallback work on
# every accelerator dispatch key while native backend kernels still win.
_COMPOSITE_FALLBACK_IMPLS = [
    ("_C", "swigluoai_and_mul", _swigluoai_and_mul_impl),
    (
        "_C_cache_ops",
        "gather_and_maybe_dequant_cache",
        _gather_and_maybe_dequant_cache_impl,
    ),
    ("_C_cache_ops", "cp_gather_cache", _cp_gather_cache_impl),
]


def _is_metax_backend() -> bool:
    """True when vLLM resolved the MetaX (maca) platform.

    On that backend ``mcoplib._C`` already owns ``torch.ops._C``.  Importing
    vLLM's own ``vllm._C`` .so would dlopen a second copy of the same operator
    names and raise a duplicate-registration ``c10::Error``, so every
    ``import vllm._C`` below is gated on this check.
    """
    # Non-reentrant by construction: this function is reached from the
    # ``vllm.platform_plugins`` entry point (vllm_fl:register) while
    # vllm.platforms is still resolving ``current_platform``.  A plain
    # ``from vllm.platforms import current_platform`` here would re-enter that
    # resolution, recursing until RecursionError and leaving vLLM with
    # UnspecifiedPlatform.  Consult only an *already resolved* platform and
    # otherwise fall back to a hardware/environment probe.
    import importlib.util
    import sys

    resolved = getattr(sys.modules.get("vllm.platforms"), "_current_platform", None)
    if resolved is not None:
        # Look the hook up on the class: ``Platform.__getattr__`` logs a
        # "does not have this attribute" warning via ``vllm.distributed``, which
        # is a circular import while the plugin is still registering.
        is_metax = getattr(type(resolved), "is_metax", None)
        if callable(is_metax):
            try:
                return bool(is_metax(resolved))
            except Exception:
                pass
    if os.environ.get("GEMS_VENDOR", "").strip().lower() == "metax":
        return True
    try:
        return importlib.util.find_spec("mcoplib") is not None
    except Exception:
        return False


def _C_ops_present() -> bool:
    """True when a native vllm._C already owns the ops this module defines.

    Only the CUDA fallback set answers that question. The query set does not:
    ``vllm_fl._C`` -- the plugin's own native extension, imported by
    ``_patch_custom_ops`` on the line before this module runs -- registers
    ``weak_ref_tensor`` into the same ``_C`` namespace. Counting it reports
    "a backend owns _C" on every empty-wheel backend that ships a native
    plugin, and the schemas for the ops vLLM actually calls (``silu_and_mul``,
    ``rms_norm``, ...) then never get defined.
    """
    ops = getattr(torch.ops, "_C", None)
    if ops is None:
        return False
    return any(hasattr(ops, name) for name, _ in _CUDA_FALLBACK_IMPLS)


def _has_composite_kernel(name: str) -> bool:
    return any(
        torch._C._dispatch_has_kernel_for_dispatch_key(name, key)
        for key in (
            "CompositeImplicitAutograd",
            "CompositeExplicitAutograd",
            "CompositeExplicitAutogradNonFunctional",
        )
    )


def register_op_schemas():
    """Register missing vLLM schemas in their upstream namespaces."""
    if getattr(register_op_schemas, "_libs", None) is not None:
        return

    is_metax = _is_metax_backend()
    if is_metax:
        # mcoplib predates the vLLM 0.32 schemas. Load its native registrations
        # first, then fill only the gaps below. Importing vllm._C here would
        # register the vendor's existing operators twice and can abort Python.
        # FlagOS images can omit mcoplib and provide only FlagGems kernels.
        # If the package exists, do not continue when its extension fails to
        # load: a successful later import would duplicate our new schemas.
        if importlib.util.find_spec("mcoplib") is not None:
            importlib.import_module("mcoplib._C")
    elif _C_ops_present():
        logger.debug(
            "Skipping vllm._C import: _C ops are already provided by the active backend"
        )
        return
    else:
        try:
            importlib.import_module("vllm._C")
            return
        except (ImportError, OSError):
            pass

    # Pre-load mcoplib._C (MetaX) so its TORCH_LIBRARY registrations land
    # before our FRAGMENT definitions.  The hasattr check below will then
    # skip any ops already registered by mcoplib, avoiding c10::Error.
    if not is_metax and importlib.util.find_spec("mcoplib") is not None:
        try:
            import mcoplib._C  # noqa: F401
        except ImportError:
            logger.warning("Failed to import mcoplib._C")

    from vllm_fl.ops._C_ops_schemas import SCHEMAS as schemas

    if not schemas:
        logger.warning("No op schemas found; torch.compile may not work.")
        return

    libs = {}

    for namespace, schema in schemas:
        full_name = schema.split("(")[0]
        op_name = full_name.split(".")[0]
        if namespace == "_C" and op_name in _OPTIONAL_NATIVE_ONLY_OPS:
            continue
        if namespace not in libs:
            libs[namespace] = torch.library.Library(namespace, "FRAGMENT")
        lib = libs[namespace]
        ops = getattr(torch.ops, namespace)
        overload = full_name.split(".")[1] if "." in full_name else "default"
        if hasattr(ops, op_name) and hasattr(getattr(ops, op_name), overload):
            continue
        try:
            lib.define(schema)
        except Exception as e:
            raise RuntimeError(
                f"Failed to register the vLLM 0.32 schema {namespace}::{full_name}"
            ) from e

    c_lib = libs.get("_C")
    if c_lib is not None:
        query_ops = _QUERY_OP_IMPLS
        if is_metax:
            # Runner V2 treats an explicit CPU kernel as native UVA support.
            # The empty MetaX wheel only needs an error for callers that bypass it.
            query_ops = [*query_ops, (_CPU_VIEW_OP, _unavailable_cuda_view)]
        for name, fn in query_ops:
            if not hasattr(torch.ops._C, name):
                continue
            # Native query/weak-reference kernels retain ownership even if a
            # vendor registered them under a different dispatch key.
            qualified_name = f"_C::{name}"
            has_native = _has_composite_kernel(qualified_name) or (
                torch._C._dispatch_has_kernel_for_any_dispatch_key(
                    qualified_name, torch._C._dispatch_keyset_full()
                )
            )
            if not has_native:
                c_lib.impl(name, fn, "CompositeImplicitAutograd")

        if not is_metax:
            # A pinned CPU tensor dispatches to the AMD host-mapping fallback on CPU.
            with suppress(RuntimeError):
                c_lib.impl(_CPU_VIEW_OP, _accelerator_view_from_cpu_tensor, "CPU")

        for name, fn in _CUDA_FALLBACK_IMPLS:
            if not hasattr(torch.ops._C, name):
                continue
            # torch.library.impl replaces an existing kernel (with a warning)
            # rather than necessarily raising. Check explicit and composite
            # registrations before installing the MACA-compatible fallback.
            qualified_name = f"_C::{name}"
            has_native = _has_composite_kernel(qualified_name) or (
                torch._C._dispatch_has_kernel_for_dispatch_key(qualified_name, "CUDA")
            )
            if not has_native:
                c_lib.impl(name, fn, "CUDA")

    for namespace, name, fn in _COMPOSITE_FALLBACK_IMPLS:
        lib = libs.get(namespace)
        if lib is None:
            continue
        ops = getattr(torch.ops, namespace, None)
        if ops is None or not hasattr(ops, name):
            continue
        qualified_name = f"{namespace}::{name}"
        has_native = _has_composite_kernel(qualified_name) or (
            torch._C._dispatch_has_kernel_for_any_dispatch_key(
                qualified_name, torch._C._dispatch_keyset_full()
            )
        )
        if not has_native:
            lib.impl(name, fn, "CompositeExplicitAutograd")

    # Library registrations are removed when the Library is garbage-collected.
    register_op_schemas._libs = libs
