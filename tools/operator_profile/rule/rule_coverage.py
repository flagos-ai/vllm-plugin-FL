"""Auditable rules for FlagOS operator coverage classification."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

TRITON_OPERATOR_KINDS = frozenset({"torch_compile", "triton_compiled"})

# Explicit fused implementation to baseline API mappings. A rule is usable
# only when its evidence token is present in the captured enable-op list.
FLAGGEMS_FUSED_API_RULES = {
    "flag_gems.fused.fused_moe.": frozenset({"vllm::moe_forward_shared"}),
    "flag_gems.fused.moe_align_block_size.": frozenset(
        {"_moe_C::moe_align_block_size", "moe_align_block_size"}
    ),
    "flag_gems.fused.topk_softmax.": frozenset({"_moe_C::topk_softmax"}),
}

# Vendor overrides imported under ``_<vendor>`` are outside the
# ``flag_gems.ops.*`` namespace. The MUSA GEMM overrides keep the ATen API
# identity and emit this marker from their runtime oplist record.
FLAGGEMS_VENDOR_API_RULES = {
    "GEMS_MTHREADS MM": frozenset({"aten::mm"}),
    "GEMS_MTHREADS MM_OUT": frozenset({"aten::mm"}),
    "GEMS_MTHREADS MM_FMA": frozenset({"aten::mm"}),
    "GEMS_MTHREADS MM_SQMMA": frozenset({"aten::mm"}),
    "GEMS_MTHREADS MM_SQMMA_WS": frozenset({"aten::mm"}),
    "GEMS_MTHREADS ADDMM": frozenset({"aten::addmm"}),
    "GEMS_MTHREADS ADDMM_OUT": frozenset({"aten::addmm"}),
    "GEMS_MTHREADS ADDMM_FMA": frozenset({"aten::addmm"}),
    "GEMS_MTHREADS ADDMM_SQMMA": frozenset({"aten::addmm"}),
    "GEMS_MTHREADS ADDMM_SQMMA_WS": frozenset({"aten::addmm"}),
    "GEMS_MTHREADS MAX": frozenset({"aten::max"}),
    "GEMS_MTHREADS MAX_DIM": frozenset({"aten::max"}),
}
_VENDOR_API_MARKER = re.compile(
    r"\b(GEMS_MTHREADS (?:ADDMM_SQMMA_WS|MM_SQMMA_WS|ADDMM_SQMMA|MM_SQMMA|"
    r"ADDMM_FMA|MM_FMA|ADDMM_OUT|MM_OUT|ADDMM|MM|MAX_DIM|MAX))\b"
)
_VENDOR_DELEGATED_MARKERS = frozenset(
    {
        "GEMS_MTHREADS MM",
        "GEMS_MTHREADS MM_OUT",
        "GEMS_MTHREADS ADDMM",
        "GEMS_MTHREADS ADDMM_OUT",
    }
)


@dataclass(frozen=True)
class ReplacementRule:
    """One auditable native-to-FlagOS replacement mapping.

    Every declared marker must be observed in the runtime evidence. In
    addition, every plugin operator/kernel requirement must be present in the
    plugin trace, so a stale enable-op list alone cannot claim coverage.
    """

    description: str
    oplist_tokens: tuple[str, ...] = ()
    plugin_operators: tuple[str, ...] = ()
    plugin_kernels: tuple[str, ...] = ()
    any_plugin_kernels: tuple[str, ...] = ()
    absent_plugin_operators: tuple[str, ...] = ()
    absent_plugin_kernels: tuple[str, ...] = ()


# Each entry describes an actual replacement, not a generic Triton policy.
# The tokens come from FlagGems' runtime enable-op list; plugin operators and
# kernels come from the corresponding plugin Graph trace.
FLAGGEMS_REPLACEMENT_RULES = {
    "aten::_fused_swiglu_forward": ReplacementRule(
        description="FlagGems silu_and_mul replaces the MUSA fused SwiGLU op",
        # FlagGems 5.4 keeps the helper under fused/; newer main trees moved it
        # to deprecated/. Accept either runtime log path while requiring the
        # observed plugin operator.
        oplist_tokens=("silu_and_mul.silu_and_mul_out:",),
        plugin_operators=("vllm_fl_musa::silu_and_mul",),
        absent_plugin_operators=("aten::_fused_swiglu_forward",),
    ),
    "_C_musa_ops::musa_fused_add_rms_norm": ReplacementRule(
        description="FlagGems fused_add_rms_norm replaces the MUSA residual norm",
        oplist_tokens=("flag_gems.fused.fused_add_rms_norm.",),
        plugin_operators=("vllm_fl_musa::fused_add_rms_norm",),
        absent_plugin_operators=("_C_musa_ops::musa_fused_add_rms_norm",),
    ),
    "vllm::musa_csrc_rmsnorm": ReplacementRule(
        description="FlagGems rms_norm replaces the MUSA CSRC RMSNorm",
        oplist_tokens=("flag_gems.ops.rms_norm.rms_norm_forward:",),
        plugin_operators=("RmsNorm",),
        absent_plugin_operators=("vllm::musa_csrc_rmsnorm",),
    ),
    "aten::index_select": ReplacementRule(
        description="FlagGems embedding replaces the vocabulary index_select",
        oplist_tokens=("flag_gems.ops.embedding.embedding:",),
        plugin_operators=("aten::embedding",),
        absent_plugin_operators=("aten::index_select",),
    ),
    "_C_musa_ops::musa_reshape_and_cache_flash_nhd": ReplacementRule(
        description=(
            "FlagGems-vllm stride-aware reshape_and_cache_flash replaces the "
            "vendor KV-cache writer"
        ),
        plugin_operators=("vllm::unified_kv_cache_update",),
        any_plugin_kernels=(
            "reshape_and_cache_flash_kernel",
            "_write_kv_cache",
        ),
        absent_plugin_operators=("_C_musa_ops::musa_reshape_and_cache_flash_nhd",),
    ),
}


@dataclass(frozen=True)
class FlagGemsVLLMAttentionRule:
    """One native MUSA FlashAttention kernel replaced by FlagGems-vllm."""

    description: str
    operator_name: str = "FlashAttnVarlenFunc"
    native_kernels: tuple[str, ...] = ()
    native_kernel_prefixes: tuple[str, ...] = ()
    plugin_operator: str = "vllm::unified_attention_with_output"
    plugin_kernels: tuple[str, ...] = (
        "warp_attention",
        "gather_cache_kernel",
    )


# The MUSA FlagGems-vllm attention backend replaces the vendor FA2 runtime
# operator. The four baseline kernel rows are distinct functional kernels; each
# row may enter the numerator only when that exact native kernel is absent from
# the plugin trace and FlagGems-vllm attention kernels are observed instead.
FLAGGEMS_VLLM_ATTENTION_RULES = (
    FlagGemsVLLMAttentionRule(
        description="FlagGems-vllm MUSA TLE attention replaces vendor bf16tce varlen FA2",
        native_kernels=("bf16tce_flash_atten_512_256x128x128_varlen_causal",),
    ),
    FlagGemsVLLMAttentionRule(
        description="FlagGems-vllm MUSA TLE attention replaces vendor bf16tce persistence FA2",
        native_kernels=("bf16tce_flash_atten_512_256x128x128_causal_persistence",),
    ),
    FlagGemsVLLMAttentionRule(
        description="FlagGems-vllm MUSA TLE attention replaces vendor mutlass FMHA forward",
        native_kernel_prefixes=(
            "void mutlass::device_kernel<mate::attention::fmha::FmhaFwdKernelWarpSpecialized",
        ),
    ),
    FlagGemsVLLMAttentionRule(
        description="FlagGems-vllm MUSA TLE attention replaces vendor mutlass FMHA combine",
        native_kernel_prefixes=(
            "void mutlass::device_kernel<mate::attention::fmha::FmhaFwdCombine",
        ),
    ),
)


@dataclass(frozen=True)
class TraceKernelOwnershipRule:
    """FlagGems-owned MUSA kernel evidence observed directly in the plugin trace."""

    description: str
    plugin_kernels: tuple[str, ...] = ()
    plugin_kernel_prefixes: tuple[str, ...] = ()
    disclose_vendor_delegation: bool = False


# Some FlagGems MUSA GEMM/copy entry points are executed inside an Inductor
# graph replay, so their Python debug record can be absent from the oplist even
# while the FlagGems device kernel is executing. Use the observed device kernel
# as the evidence and keep the vendor-delegation boundary explicit.
FLAGGEMS_TRACE_KERNEL_RULES = {
    "aten::_copy_from": TraceKernelOwnershipRule(
        description=(
            "FlagGems MUSA aten::_copy_from owns dispatch; contiguous copies use "
            "FlagGems _flat_copy_kernel and large strided copies are performance-gated "
            "to the captured native copy primitive"
        ),
        plugin_kernels=(
            "_flat_copy_kernel",
            "_copy_kernel_kernel_rank_2",
            "_copy_kernel_kernel_rank_3",
        ),
        disclose_vendor_delegation=True,
    ),
    "aten::mm": TraceKernelOwnershipRule(
        description=(
            "FlagGems MUSA mm owns the ATen operator; large prefill uses FlagGems TLE "
            "kernels and small-M prefill is performance-gated to the captured vendor GEMM"
        ),
        plugin_kernels=(
            "mm_wide_tle_kernel",
            "mm_persistent_tme_kernel",
            "mm_single_consumer_kernel",
            "gemv_kernel",
        ),
        disclose_vendor_delegation=True,
    ),
    "aten::addmm": TraceKernelOwnershipRule(
        description="FlagGems MUSA addmm executes the observed FlagGems SQMMA/FMA kernel",
        plugin_kernels=(
            "addmm_sqmma_kernel",
            "addmm_fma_kernel",
            "addmm_sqmma_ws_kernel",
        ),
    ),
    "aten::div": TraceKernelOwnershipRule(
        description="FlagGems MUSA true_divide executes the observed FlagGems div kernel",
        plugin_kernels=(
            "_td_div_strided",
            "true_div_func_kernel_rank_1",
            "true_div_func_kernel_rank_2",
            "true_div_func_kernel_rank_3",
        ),
    ),
}


@dataclass(frozen=True)
class FlagTreeTritonRule:
    """Framework Triton kernel confirmed as compiled/executed by FlagTree."""

    description: str
    kernel_name: str


FLAGTREE_TRITON_RULES = (
    FlagTreeTritonRule(
        description=(
            "V1 runner slot-mapping Triton kernel; FlagTree 3.6 MUSA compile "
            "metadata and the runtime trace both confirm execution"
        ),
        kernel_name="_compute_slot_mapping_kernel",
    ),
    FlagTreeTritonRule(
        description=(
            "Native q/k RMSNorm + MRoPE Inductor kernel; FlagTree 3.6 MUSA "
            "compile metadata and the runtime trace both confirm execution"
        ),
        kernel_name="triton_poi_fused_2",
    ),
    FlagTreeTritonRule(
        description=(
            "Native MRoPE cache-indexing Inductor kernel; FlagTree 3.6 MUSA "
            "compile metadata and the runtime trace both confirm execution"
        ),
        kernel_name="triton_poi_fused_clone_copy_index_select_slice_split_1",
    ),
    FlagTreeTritonRule(
        description=(
            "Native q/k RMS reduction Inductor kernel; FlagTree 3.6 MUSA "
            "compile metadata and the runtime trace both confirm execution"
        ),
        kernel_name="triton_red_fused_0",
    ),
)


@dataclass(frozen=True)
class CoverageDecision:
    covered: bool | None
    flagos_type: str
    evidence: str


@dataclass(frozen=True)
class FlagOSEvidence:
    aten_apis: frozenset[str]
    fused_apis: frozenset[str]
    lines: tuple[str, ...]
    available: bool = True
    observed_operators: frozenset[str] = frozenset()
    observed_kernels: frozenset[str] = frozenset()
    delegated_apis: frozenset[str] = frozenset()
    flagtree_kernels: frozenset[str] = frozenset()
    flagtree_metadata: tuple[tuple[str, str], ...] = ()


def _flagtree_version_supported(version: str) -> bool:
    """Return whether compile metadata comes from a FlagTree 3.6+ runtime."""
    try:
        major, minor = (int(part) for part in version.split(".")[:2])
    except (TypeError, ValueError):
        return False
    return (major, minor) >= (3, 6)


def flagtree_kernels_from_metadata(directory: Path) -> dict[str, str]:
    """Validate FlagTree compile metadata and return kernel -> metadata path.

    A metadata file counts only when it names the kernel, records a FlagTree
    3.6+ Triton version, targets the MUSA backend, uses an ``llc`` path under the
    configured FlagTree runtime root (``/ft_runtime`` by default), and records a
    non-empty compile hash. Multiple valid metadata entries for the same kernel
    are all retained in the evidence. This prevents a manual
    ``--flagtree-kernels`` argument from granting FlagTree coverage without
    auditable compile-time evidence.
    """
    found: dict[str, str] = {}
    flagtree_root = os.environ.get("FLAGTREE_ROOT", "/ft_runtime").rstrip("/")
    for path in sorted(directory.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        name = payload.get("name")
        version = str(payload.get("triton_version") or "")
        target = payload.get("target")
        backend = str(
            payload.get("backend_name")
            or (target.get("backend") if isinstance(target, dict) else "")
            or ""
        )
        llc_path = str(payload.get("llc_path") or "")
        if not name or not _flagtree_version_supported(version):
            continue
        if backend != "musa":
            continue
        if not flagtree_root or not (
            llc_path == flagtree_root or llc_path.startswith(flagtree_root + "/")
        ):
            continue
        digest = str(payload.get("hash") or "").strip()
        if not digest:
            continue
        evidence = f"{path} (hash={digest})"
        if str(name) in found:
            found[str(name)] = f"{found[str(name)]} | {evidence}"
        else:
            found[str(name)] = evidence
    return found


def registered_aten_apis(
    module_name: str, callable_name: str, registry: dict
) -> set[str]:
    """Resolve a recorded FlagGems callable through its ATen registrations."""
    return {
        "aten::" + registration[0].split(".", 1)[0]
        for registration in registry.get(callable_name, ())
        if _is_flaggems_operator_module(
            getattr(registration[1], "__module__", ""), module_name
        )
    }


def _is_flaggems_operator_module(module: str, expected_module: str) -> bool:
    """Accept generic and vendor-backend FlagGems operator implementations."""
    if not module:
        return False
    if module == f"flag_gems.ops.{expected_module}":
        return True
    suffix = f".ops.{expected_module}"
    if module.startswith("flag_gems.runtime.backend.") and module.endswith(suffix):
        return True
    # The vendor package may be imported under its short alias, e.g.
    # ``_mthreads.ops.div`` for ``_mthreads.ops.div.true_divide``.
    return module.startswith("_") and module.endswith(suffix)


def read_flagos_evidence(path: Path | None) -> FlagOSEvidence:
    """Parse runtime evidence using FlagGems' actual ATen registration table."""
    if path is None:
        return FlagOSEvidence(frozenset(), frozenset(), (), available=False)
    try:
        from flag_gems import FULL_CONFIG_BY_FUNC
    except ImportError:
        # The MUSA vLLM 0.28 image ships Triton 3.2 without ``triton.knobs``;
        # importing vllm_fl installs its compatibility shim before retrying.
        import importlib

        importlib.import_module("vllm_fl")

        from flag_gems import FULL_CONFIG_BY_FUNC

    lines = tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    )
    aten_apis: set[str] = set()
    for line in lines:
        match = re.search(
            r"(?:flag_gems(?:\.runtime\.backend\._[^.]+)?|_[^.]+)\.ops\."
            r"([^.]+)\.([A-Za-z0-9_]+)",
            line,
        )
        if not match:
            continue
        module_name, callable_name = match.groups()
        aten_apis.update(
            registered_aten_apis(module_name, callable_name, FULL_CONFIG_BY_FUNC)
        )

    fused_apis: set[str] = set()
    delegated_apis: set[str] = set()
    for line in lines:
        for marker in _VENDOR_API_MARKER.findall(line):
            apis = FLAGGEMS_VENDOR_API_RULES[marker]
            aten_apis.update(apis)
            if marker in _VENDOR_DELEGATED_MARKERS:
                delegated_apis.update(apis)
    for token, api_names in FLAGGEMS_FUSED_API_RULES.items():
        if any(token in line for line in lines):
            fused_apis.update(api_names)
    return FlagOSEvidence(
        frozenset(aten_apis),
        frozenset(fused_apis),
        lines,
        delegated_apis=frozenset(delegated_apis),
    )


def _replacement_rule_matches(rule: ReplacementRule, evidence: FlagOSEvidence) -> bool:
    if not all(
        any(token in line for line in evidence.lines) for token in rule.oplist_tokens
    ):
        return False
    if not all(
        operator in evidence.observed_operators for operator in rule.plugin_operators
    ):
        return False
    if not all(kernel in evidence.observed_kernels for kernel in rule.plugin_kernels):
        return False
    if any(
        operator in evidence.observed_operators
        for operator in rule.absent_plugin_operators
    ):
        return False
    if any(
        kernel in evidence.observed_kernels for kernel in rule.absent_plugin_kernels
    ):
        return False
    return not rule.any_plugin_kernels or any(
        kernel in evidence.observed_kernels for kernel in rule.any_plugin_kernels
    )


def _replacement_evidence(operator: str, rule: ReplacementRule) -> str:
    details = []
    if rule.oplist_tokens:
        details.append("oplist=" + "&".join(rule.oplist_tokens))
    if rule.plugin_operators:
        details.append("plugin_ops=" + "&".join(rule.plugin_operators))
    if rule.plugin_kernels:
        details.append("plugin_kernels=" + "&".join(rule.plugin_kernels))
    if rule.any_plugin_kernels:
        details.append("plugin_kernel_any=" + "|".join(rule.any_plugin_kernels))
    if rule.absent_plugin_operators:
        details.append("original_ops_absent=" + "&".join(rule.absent_plugin_operators))
    if rule.absent_plugin_kernels:
        details.append(
            "original_kernels_absent=" + "&".join(rule.absent_plugin_kernels)
        )
    suffix = f" [{'; '.join(details)}]" if details else ""
    return f"flaggems replacement mapping: {operator} <- {rule.description}{suffix}"


def _native_attention_kernel_present(
    kernels: frozenset[str] | set[str], rule: FlagGemsVLLMAttentionRule
) -> bool:
    if any(kernel in kernels for kernel in rule.native_kernels):
        return True
    return any(
        kernel.startswith(prefix)
        for kernel in kernels
        for prefix in rule.native_kernel_prefixes
    )


def _attention_rule_matches(
    rule: FlagGemsVLLMAttentionRule,
    operator_names: set[str],
    kernel_names: set[str],
    evidence: FlagOSEvidence,
) -> bool:
    if rule.operator_name not in operator_names:
        return False
    if not _native_attention_kernel_present(kernel_names, rule):
        return False
    if _native_attention_kernel_present(evidence.observed_kernels, rule):
        return False
    if rule.plugin_operator not in evidence.observed_operators:
        return False
    return any(kernel in evidence.observed_kernels for kernel in rule.plugin_kernels)


def _attention_evidence(operator: str, rule: FlagGemsVLLMAttentionRule) -> str:
    native = "&".join(rule.native_kernels) or "|".join(rule.native_kernel_prefixes)
    return (
        f"flaggems_vllm attention replacement: {operator} ({native}) "
        f"<- {rule.description} [plugin_op={rule.plugin_operator}; "
        f"plugin_kernels={'|'.join(rule.plugin_kernels)}; native_kernel_absent]"
    )


def _trace_kernel_rule_matches(
    rule: TraceKernelOwnershipRule, evidence: FlagOSEvidence
) -> bool:
    if any(kernel in evidence.observed_kernels for kernel in rule.plugin_kernels):
        return True
    return any(
        kernel.startswith(prefix)
        for kernel in evidence.observed_kernels
        for prefix in rule.plugin_kernel_prefixes
    )


def _trace_kernel_evidence(operator: str, rule: TraceKernelOwnershipRule) -> str:
    delegation = (
        " (performance-gated vendor delegation disclosed)"
        if rule.disclose_vendor_delegation
        else ""
    )
    return (
        f"flaggems trace kernel ownership: {operator} <- {rule.description}{delegation}"
    )


def _flagtree_rule_matches(
    rule: FlagTreeTritonRule,
    operator_names: set[str],
    kernel_names: set[str],
    evidence: FlagOSEvidence,
) -> bool:
    metadata_kernels = {name for name, _path in evidence.flagtree_metadata}
    return (
        (rule.kernel_name in operator_names or rule.kernel_name in kernel_names)
        and rule.kernel_name in evidence.flagtree_kernels
        and rule.kernel_name in metadata_kernels
        and rule.kernel_name in evidence.observed_kernels
    )


def classify_coverage(
    operator_names: set[str],
    operator_kinds: set[str],
    kernel_names: set[str],
    evidence: FlagOSEvidence,
) -> CoverageDecision:
    """Classify one normalized baseline operator.

    Only direct FlagGems registrations and explicit replacement rules with
    observed runtime evidence enter the numerator. Triton operators are never
    counted merely because they use Triton; they require a documented
    FlagGems/FlagTree replacement mapping. Communication is not covered unless
    a future FlagCX evidence rule is added here.
    """
    if "communication" in operator_kinds:
        return CoverageDecision(
            False,
            "none",
            "communication is in the denominator; no FlagCX evidence",
        )

    for rule in FLAGGEMS_VLLM_ATTENTION_RULES:
        if _attention_rule_matches(rule, operator_names, kernel_names, evidence):
            return CoverageDecision(
                True,
                "flaggems_vllm",
                _attention_evidence(rule.operator_name, rule),
            )

    for rule in FLAGTREE_TRITON_RULES:
        if _flagtree_rule_matches(rule, operator_names, kernel_names, evidence):
            metadata = [
                path
                for name, path in evidence.flagtree_metadata
                if name == rule.kernel_name
            ]
            suffix = f" [metadata={'|'.join(metadata)}]" if metadata else ""
            return CoverageDecision(
                True,
                "flagtree",
                f"flagtree triton kernel: {rule.kernel_name} <- {rule.description}{suffix}",
            )

    for operator in sorted(operator_names & set(FLAGGEMS_TRACE_KERNEL_RULES)):
        rule = FLAGGEMS_TRACE_KERNEL_RULES[operator]
        if _trace_kernel_rule_matches(rule, evidence):
            return CoverageDecision(
                True,
                "flaggems",
                _trace_kernel_evidence(operator, rule),
            )

    for operator in sorted(operator_names & set(FLAGGEMS_REPLACEMENT_RULES)):
        rule = FLAGGEMS_REPLACEMENT_RULES[operator]
        if _replacement_rule_matches(rule, evidence):
            return CoverageDecision(
                True,
                "flaggems",
                _replacement_evidence(operator, rule),
            )

    matched_aten = sorted(operator_names & set(evidence.aten_apis))
    if matched_aten:
        delegated = bool(operator_names & set(evidence.delegated_apis))
        prefix = (
            "flaggems_enable_oplist (vendor delegation): "
            if delegated
            else "flaggems_enable_oplist: "
        )
        return CoverageDecision(
            True,
            "flaggems",
            prefix + ",".join(matched_aten),
        )
    matched_fused = sorted(operator_names & set(evidence.fused_apis))
    if matched_fused:
        return CoverageDecision(
            True,
            "flaggems",
            "flaggems fused mapping: " + ",".join(matched_fused),
        )

    triton_kind = bool(operator_kinds & TRITON_OPERATOR_KINDS) or any(
        name.startswith("triton_") for name in operator_names | kernel_names
    )
    if triton_kind:
        if not evidence.available:
            return CoverageDecision(
                None,
                "",
                "FlagOS evidence was not provided",
            )
        return CoverageDecision(
            False,
            "none",
            "Triton operator has no executed FlagGems/FlagTree replacement mapping",
        )

    if "aten" in operator_kinds:
        if not evidence.available:
            return CoverageDecision(
                None,
                "",
                "FlagGems enable-op evidence was not provided",
            )
        return CoverageDecision(
            False,
            "none",
            "ATen API is absent from flaggems_enable_oplist",
        )

    if not evidence.available:
        return CoverageDecision(
            None,
            "",
            "FlagOS evidence was not provided",
        )
    if evidence.lines or evidence.observed_operators:
        return CoverageDecision(
            False,
            "none",
            "no matching FlagGems/FlagTree/FlagCX replacement evidence",
        )
    return CoverageDecision(
        None,
        "",
        "insufficient evidence to determine FlagOS coverage",
    )
