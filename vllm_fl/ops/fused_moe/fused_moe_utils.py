from functools import lru_cache
from typing import Any

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.fused_moe import try_get_optimal_moe_config
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    _trtllm_bf16_lora_supported,
    backend_to_kernel_cls,
    map_unquantized_backend,
)
from vllm.model_executor.layers.fused_moe.utils import (
    _resize_cache,
    moe_kernel_quantize_input,
)

try:
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        FlashinferMoeBackend,
    )
except ImportError:
    # vLLM 0.28 API compatibility (NOT MetaX-specific): >= 0.28 removed this
    # enum (backend enums moved into fused_moe/oracle/* per quantisation
    # type); the import is a plain version shim that keeps the module
    # importable on any backend.  The shim class is only reached when a user
    # explicitly sets VLLM_FLASHINFER_MOE_BACKEND, a path that is never taken
    # on non-NVIDIA platforms.
    class FlashinferMoeBackend:  # type: ignore[no-redef]
        CUTLASS = "cutlass"
        TENSORRT_LLM = "trtllm"

        def __init__(self, value):
            self.value = str(value).strip().lower()

        def __eq__(self, other):
            o = str(getattr(other, "value", other)).strip().lower()
            return self.value == o or o in self.value

        def __hash__(self):
            return hash(self.value)

        def __str__(self):
            return self.value


from vllm.platforms import current_platform
from vllm.triton_utils import tl

from vllm_fl.dispatch import CachedOp, call_op, resolve_op
from vllm_fl.ops.fused_moe.activation import apply_moe_activation
from vllm_fl.utils import get_oot_blacklist, use_flaggems

_moe_align_block_size = CachedOp("moe_align_block_size")
_invoke_fused_moe_triton_kernel = CachedOp("invoke_fused_moe_triton_kernel")
_moe_sum = CachedOp("moe_sum")

logger = init_logger(__name__)


# The compact-grouped MoE fast path is reached only through the *published*
# FlagGems-vLLM entry point (``flaggems_vllm.fused_experts_impl``); the plugin
# never imports FlagGems' private ``runtime.backend._tsingmicro`` tree. The gate
# is capability-based rather than version-based: any provider that exports the
# symbol is accepted, which keeps the pinned CI provider working even though its
# ``__version__`` predates the release that renamed the export.


def _public_fused_moe_module():
    """Return the module that owns ``flaggems_vllm.fused_experts_impl``.

    The capture-safe MoE meta patch installs helper hooks on that module; both
    the call site and the patch resolve the module through this one function so
    they can never drift onto different implementations.
    """
    try:
        import sys

        import flaggems_vllm

        fn = getattr(flaggems_vllm, "fused_experts_impl", None)
        if fn is None:
            return None
        return sys.modules.get(getattr(fn, "__module__", ""))
    except Exception:
        return None


def _txda_fused_experts_impl(
    *,
    activation: str,
    quant_config: Any,
    per_channel_quant: bool,
    apply_router_weight_on_input: bool,
    expert_map: torch.Tensor | None,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    block_shape: list[int] | None,
    w1_bias: torch.Tensor | None,
    w2_bias: torch.Tensor | None,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    clamp_limit: float | None = None,
    alpha: float | None = None,
    beta: float | None = None,
):
    """Return the TXDA compact-grouped MoE entry point, or ``None``.

    Deciding before any compute keeps this a capability check: the generic
    dispatch path (or an error) is chosen up front instead of falling back
    after a half-applied kernel.

    The predicates mirror ``flag_gems``' own ``_use_compact_grouped_moe``:
    only plain bf16/fp16 (or INT8-w8a16 with scales) plus silu-family
    activations take the compact-grouped GEMM. Everything else returns
    ``None`` so the caller uses the generic implementation.
    """
    from vllm.platforms import current_platform

    if current_platform.device_type != "txda":
        return None
    if not activation.startswith(("silu", "swiglu")):
        return None
    if apply_router_weight_on_input or expert_map is not None:
        return None
    if quant_config.use_fp8_w8a8 or quant_config.use_int8_w8a8:
        return None
    if quant_config.use_int4_w4a16:
        return None
    if block_shape is not None or a1_scale is not None or a2_scale is not None:
        return None
    if w1_bias is not None or w2_bias is not None:
        return None
    if per_channel_quant:
        return None
    if quant_config.use_int8_w8a16:
        if w1_scale is None or w2_scale is None:
            return None
    elif w1_scale is not None or w2_scale is not None:
        return None

    # The provider's fused_experts_impl takes no clamp/alpha/beta arguments
    # (checked against the pinned v0.2.0 signature). ``alpha``/``beta`` default
    # to 1.0/0.0 and are only meaningful for SwiGLU-style activations, so the
    # defaults are safe to ignore; a non-default value or any clamp limit would
    # change the maths, so refuse the fast path instead of dropping them.
    if clamp_limit is not None:
        return None
    if alpha is not None and float(alpha) != 1.0:
        return None
    if beta is not None and float(beta) != 0.0:
        return None

    # Capability check, not a version comparison: the published provider has
    # exported ``fused_experts_impl`` across releases whose ``__version__``
    # strings differ (the pinned CI provider reports ``0.1.0``), so the presence
    # of the symbol is the only reliable signal.
    try:
        import flaggems_vllm
    except Exception:
        return None

    # Only the published provider API is used: this symbol is re-exported by
    # ``flaggems_vllm/__init__.py``. Importing FlagGems' private
    # ``runtime.backend._tsingmicro`` module by path would tie the plugin to an
    # unreleased internal layout.
    fused_experts_impl = getattr(flaggems_vllm, "fused_experts_impl", None)
    if fused_experts_impl is None:
        logger.warning_once(
            "FlagGems-vLLM %s does not export fused_experts_impl; using the "
            "generic MoE path on TXDA.",
            getattr(flaggems_vllm, "__version__", "?"),
        )
        return None
    return fused_experts_impl


def _should_use_fl_triton_experts() -> bool:
    """Return whether the FL FlagGems MoE backend is enabled by policy."""
    return (
        (current_platform.is_cuda() or current_platform.is_out_of_tree())
        and not current_platform.is_cpu()
        and use_flaggems()
        and "fused_moe" not in (get_oot_blacklist() or [])
    )


def _get_priority_backends(moe_config: FusedMoEConfig) -> list[UnquantizedMoeBackend]:
    """
    Get available backends in priority order based on platform and config.

    This function can be extended to become more complex as needed.
    """

    def _move_to_back(
        backends: list[UnquantizedMoeBackend],
        backend: UnquantizedMoeBackend,
    ) -> None:
        backends.append(backends.pop(backends.index(backend)))

    if current_platform.is_rocm():
        _AVAILABLE_BACKENDS = [
            UnquantizedMoeBackend.AITER,
            UnquantizedMoeBackend.TRITON,
            UnquantizedMoeBackend.BATCHED_TRITON,
        ]
    elif current_platform.is_cuda():
        _AVAILABLE_BACKENDS = [
            UnquantizedMoeBackend.FLASHINFER_TRTLLM,
            UnquantizedMoeBackend.FLASHINFER_CUTLASS,
            UnquantizedMoeBackend.TRITON,
            UnquantizedMoeBackend.BATCHED_TRITON,
        ]

        # Match the v0.28.0 oracle: FlashInfer unquantized kernels are slower
        # than Triton on Hopper.
        if current_platform.is_device_capability_family(90):
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_TRTLLM)
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_CUTLASS)

        # HACK: Qwen3.5 has crash with FLASHINFER_CUTLASS BF16 if DEP.
        # Updating the oracle querying logic is out of the scope of this
        # PR. Need to fix the kernel or update structure in follow up.
        if moe_config.moe_parallel_config.dp_size > 1:
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_CUTLASS)

        if moe_config.activation == MoEActivation.SWIGLUOAI:
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_TRTLLM)
            _move_to_back(_AVAILABLE_BACKENDS, UnquantizedMoeBackend.FLASHINFER_CUTLASS)

    elif current_platform.is_xpu():
        _AVAILABLE_BACKENDS = [UnquantizedMoeBackend.XPU]
    elif current_platform.is_cpu():
        _AVAILABLE_BACKENDS = [UnquantizedMoeBackend.CPU]
    elif getattr(current_platform, "vendor_name", "") in ("enflame", "gcu"):
        # Enflame GCU reports vendor_name="enflame", device_type="gcu" and
        # answers False to is_cuda()/is_rocm()/is_xpu()/is_cpu(), so without
        # this branch USE_FLAGGEMS=0 (or VLLM_FL_PREFER=vendor) leaves
        # _AVAILABLE_BACKENDS unbound and vLLM dies with UnboundLocalError
        # while building the MoE layers.  The Triton candidates are the
        # generic ones; the vllm_fl dispatch layer still routes to the
        # vendor/reference implementation it actually has registered.
        _AVAILABLE_BACKENDS = [
            UnquantizedMoeBackend.TRITON,
            UnquantizedMoeBackend.BATCHED_TRITON,
        ]
    elif getattr(current_platform, "vendor_name", "") in ("iluvatar", "hygon"):
        # TODO(corex): remove when PlatformFL is_cuda()/is_cuda_alike() is
        # true. CoreX reports device_type=cuda but is_cuda()=False, so
        # VLLM_FL_PREFER=vendor / USE_FLAGGEMS=0 hit UnboundLocalError here.
        # Hygon DCUs report is_cuda()=False as well, so they hit the same
        # UnboundLocalError whenever FlagGems is disabled.
        _AVAILABLE_BACKENDS = [
            UnquantizedMoeBackend.TRITON,
            UnquantizedMoeBackend.BATCHED_TRITON,
        ]
    elif getattr(current_platform, "vendor_name", "") == "metax":
        raise NotImplementedError(
            "MetaX requires the FlagGems unquantized MoE backend: enable "
            "USE_FLAGGEMS=1 with the FL FlagOS preference and allow fused_moe "
            "in the OOT policy. No native MoE fallback is validated."
        )
    return _AVAILABLE_BACKENDS


## Adopt from select_unquantized_moe_backend
def select_unquantized_moe_backend_oot(
    moe_config: FusedMoEConfig,
) -> tuple[UnquantizedMoeBackend, type[mk.FusedMoEExperts] | None]:
    """
    Select the primary Unquantized MoE backend.
    Note: Shape-specific fallbacks may still occur at runtime.
    """

    if current_platform.is_tpu():
        return UnquantizedMoeBackend.TPU, None

    if current_platform.device_type == "npu":
        parallel = moe_config.moe_parallel_config
        if (
            moe_config.is_lora_enabled
            or parallel.use_ep
            or parallel.dp_size != 1
            or parallel.use_batched_activation_format
        ):
            raise NotImplementedError(
                "Ascend grouped MoE currently requires non-EP, DP1 without LoRA"
            )
        if moe_config.moe_backend not in ("auto", "triton"):
            raise NotImplementedError("Unsupported explicit Ascend MoE backend")
        return UnquantizedMoeBackend.TRITON, TritonExpertsFL

    if getattr(current_platform, "vendor_name", None) == "evas":
        from vllm_fl.dispatch.backends.vendor.evas.impl.moe.moe_experts import (
            EvasUnquantizedExperts,
        )
        from vllm_fl.utils import is_oot_enabled

        if not is_oot_enabled() or "fused_moe" in (get_oot_blacklist() or []):
            raise RuntimeError("EVAS unquantized MoE requires fused_moe OOT support")
        if moe_config.moe_backend not in ("auto", "triton"):
            raise ValueError("Unsupported explicit EVAS unquantized MoE backend")
        if moe_config.is_lora_enabled:
            raise NotImplementedError("EVAS unquantized MoE does not support LoRA")
        if moe_config.moe_parallel_config.use_batched_activation_format:
            raise ValueError("EVAS unquantized MoE requires standard activations")
        return UnquantizedMoeBackend.TRITON, EvasUnquantizedExperts

    # Accelerator OOT platforms use the FL Triton experts when FlagGems is
    # enabled. CPU must continue into the v0.28 architecture-aware oracle.
    if _should_use_fl_triton_experts():
        return UnquantizedMoeBackend.TRITON, TritonExpertsFL

    if moe_config.is_lora_enabled:
        if _trtllm_bf16_lora_supported(moe_config):
            from vllm.model_executor.layers.fused_moe.experts.trtllm_lora_moe import (
                TrtLlmBf16LoRAExperts,
            )

            logger.info_once(
                "Using TrtLlmBf16LoRAExperts Unquantized MoE LoRA backend "
                "(TrtLlmBf16LoRAExperts)."
            )
            return UnquantizedMoeBackend.FLASHINFER_TRTLLM, TrtLlmBf16LoRAExperts
        logger.info_once("Using TRITON Unquantized MoE LoRA backend")
        return UnquantizedMoeBackend.TRITON, backend_to_kernel_cls(
            UnquantizedMoeBackend.TRITON
        )[0]

    # NOTE: the kernels are selected in the following order.
    AVAILABLE_BACKENDS = _get_priority_backends(moe_config)

    # NOTE(rob): We need to peak into the P/F selection to determine
    # if we are using the batched or standard expert format, which
    # if not ideal. Once we unify TP + DP/EP, we can select P/F first.
    activation_format = (
        mk.FusedMoEActivationFormat.BatchedExperts
        if moe_config.moe_parallel_config.use_batched_activation_format
        or moe_config.moe_backend == "batched_triton"
        else mk.FusedMoEActivationFormat.Standard
    )

    def _make_log_backend(backend: UnquantizedMoeBackend) -> str:
        available_strs = [b.value for b in AVAILABLE_BACKENDS]
        return (
            f"Using {backend.value} Unquantized MoE backend out "
            f"of potential backends: {available_strs}."
        )

    def _make_log_unsupported(
        backend: UnquantizedMoeBackend, reason: str | None
    ) -> str:
        if reason:
            return (
                f"Unquantized MoE backend {backend.value} does not support the "
                f"deployment configuration since {reason}."
            )
        return (
            f"Unquantized MoE backend '{backend.value}' does not support the "
            "deployment configuration."
        )

    def _return_or_raise(
        backend: UnquantizedMoeBackend,
        config: FusedMoEConfig,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[UnquantizedMoeBackend, type[mk.FusedMoEExperts] | None]:
        reason = None
        for k_cls in backend_to_kernel_cls(backend):
            supported, reason = k_cls.is_supported_config(
                k_cls, config, None, None, activation_format
            )
            if supported:
                logger.info_once(_make_log_backend(backend))
                return backend, k_cls
        raise ValueError(_make_log_unsupported(backend, reason))

    runner_backend = moe_config.moe_backend
    if runner_backend not in ("auto", "humming"):
        requested_backend = map_unquantized_backend(runner_backend)
        if (
            activation_format == mk.FusedMoEActivationFormat.BatchedExperts
            and requested_backend == UnquantizedMoeBackend.TRITON
        ):
            requested_backend = UnquantizedMoeBackend.BATCHED_TRITON

        return _return_or_raise(requested_backend, moe_config, activation_format)

    # Handle explicit AITER FP8 configuration.
    if envs.is_set("VLLM_ROCM_USE_AITER") or envs.is_set("VLLM_ROCM_USE_AITER_MOE"):
        skip_aiter_moe = (
            not envs.VLLM_ROCM_USE_AITER
            or not envs.VLLM_ROCM_USE_AITER_MOE
            or rocm_aiter_ops.is_rdna_aiter_enabled()
        )
        if skip_aiter_moe:
            if UnquantizedMoeBackend.AITER in AVAILABLE_BACKENDS:
                AVAILABLE_BACKENDS.remove(UnquantizedMoeBackend.AITER)
        else:
            backend = UnquantizedMoeBackend.AITER
            return _return_or_raise(backend, moe_config, activation_format)

    for backend in AVAILABLE_BACKENDS:
        for k_cls in backend_to_kernel_cls(backend):
            supported, reason = k_cls.is_supported_config(
                k_cls, moe_config, None, None, activation_format
            )
            if supported:
                logger.info_once(_make_log_backend(backend))
                return backend, k_cls

            logger.debug_once(_make_log_unsupported(backend, reason))

    raise NotImplementedError(
        "No Unquantized MoE backend supports the deployment configuration."
    )


def _prepare_expert_assignment(
    topk_ids: torch.Tensor,
    config: dict[str, Any],
    num_tokens: int,
    top_k_num: int,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    *,
    use_int8_w8a16: bool = False,
    use_int4_w4a16: bool = False,
    block_shape: list[int] | None = None,
    ignore_invalid_experts: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Prepare expert assignments for the aligned and low-latency Triton paths."""
    # SPARSITY_FACTOR is a heuristic margin ensuring tokens_in_chunk * top_k
    # activates only a small fraction of total experts
    # Skips moe_align_block_size and activates the `sorted_token_ids is None`
    # path of the fused_moe_kernel kernel
    naive_block_assignment = (
        expert_map is None
        and num_tokens * top_k_num * 4 <= global_num_experts
        and not (
            (use_int8_w8a16 or use_int4_w4a16)
            and block_shape is not None
            and block_shape[1] > 0
        )
    )

    if naive_block_assignment:
        expert_ids = topk_ids.view(-1)
        if getattr(current_platform, "vendor_name", None) == "metax":
            # The GEMM's naive path recognizes -1 as a skipped route. Normalize
            # every out-of-range ID without changing the router's own tensor.
            expert_ids = torch.where(
                (expert_ids >= 0) & (expert_ids < global_num_experts), expert_ids, -1
            )
        return (
            None,
            expert_ids,
            torch.full(
                (1,),
                topk_ids.numel() * config["BLOCK_SIZE_M"],
                dtype=torch.int32,
                device=topk_ids.device,
            ),
        )

    return _moe_align_block_size(
        topk_ids,
        config["BLOCK_SIZE_M"],
        global_num_experts,
        expert_map,
        ignore_invalid_experts=ignore_invalid_experts,
    )


@lru_cache(maxsize=8)
def _metax_moe_device_name(device_index):
    return torch.cuda.get_device_name(device_index)


def _is_metax_plain_silu(activation, activation_config) -> bool:
    """Whether the call uses plain SiLU with default activation settings.

    The fused FlagGems call does not forward ``activation_config``, so any
    clamp/alpha/beta/situ setting must keep the step-by-step fallback.
    """
    if activation != MoEActivation.SILU:
        return False
    if activation_config is None:
        return True
    if getattr(activation_config, "clamp_limit", None) is not None:
        return False
    alpha = getattr(activation_config, "alpha", 1.0)
    beta = getattr(activation_config, "beta", 0.0)
    if alpha is not None and float(alpha) != 1.0:
        return False
    if beta is not None and float(beta) != 0.0:
        return False
    if getattr(activation_config, "activation_situ_beta", None) is not None:
        return False
    return getattr(activation_config, "activation_situ_linear_beta", None) is None


def _metax_fused_moe_supports_invalid_route_masking() -> bool:
    """Whether the installed FlagGems-vllm masks invalid routes in fused MoE.

    FlagGems-vllm #1982 adds ``topk_ids``/``num_experts`` masking to the MetaX
    fused ``moe_sum`` helper. Older builds leave skipped GEMM2 cache slots
    unwritten and can feed them into the reduction, so keep the step-by-step
    fallback until the provider exposes the masking parameters.
    """
    import inspect

    module = _public_fused_moe_module()
    if module is None or "_metax" not in getattr(module, "__name__", ""):
        return False
    moe_sum_fn = getattr(module, "moe_sum", None)
    if moe_sum_fn is None:
        return False
    try:
        parameters = inspect.signature(moe_sum_fn).parameters
    except (TypeError, ValueError):
        return False
    return {"topk_ids", "num_experts"} <= set(parameters)


def _fused_experts_impl_accepts_inplace(fused_experts_impl) -> bool:
    """Whether the public ``fused_experts_impl`` accepts the ``inplace`` kwarg.

    FlagGems-vllm main (#1982) removed ``inplace`` from the public
    ``fused_experts_impl`` signature, while the release/v0.3.0 backport (#1995)
    still accepts it with a default of ``False``. Probe the resolved public
    entry so both builds are called with a compatible parameter set instead of
    raising ``TypeError``.
    """
    import inspect

    try:
        parameters = inspect.signature(fused_experts_impl).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "inplace" or parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _is_metax_fast_path_supported(
    quant_config, expert_map, activation, activation_config
) -> bool:
    """Whether an unquantized MetaX call can take the fused FlagGems MoE path."""
    return (
        _is_metax_plain_silu(activation, activation_config)
        and quant_config.quant_dtype is None
        and quant_config.weight_quant_dtype is None
        and not (
            quant_config.use_fp8_w8a8
            or quant_config.use_int8_w8a8
            or quant_config.use_int8_w8a16
            or quant_config.use_int4_w4a16
        )
        and expert_map is None
    )


class TritonExpertsFL(TritonExperts):
    _qwen38_silu_out = None

    def __init__(self, moe_config, quant_config):
        super().__init__(moe_config, quant_config)
        if (
            getattr(current_platform, "vendor_name", None) == "metax"
            and getattr(moe_config, "device", None) is not None
        ):
            from vllm_fl.dispatch.backends.vendor.metax.impl.qwen3_8_flash_next.mctlass_moe import (
                direct_outputs_supported,
                silu_activation_out,
            )

            device = torch.device(moe_config.device)
            if (
                device.type == "cuda"
                and _is_metax_plain_silu(moe_config.activation, self.activation_config)
                and direct_outputs_supported(
                    moe_config, quant_config, _metax_moe_device_name(device.index)
                )
            ):
                import flaggems_vllm

                self._qwen38_silu_out = silu_activation_out
                self._qwen38_clear_invalid = getattr(
                    flaggems_vllm, "zero_invalid_expert_outputs", None
                )

    def workspace_shapes(
        self,
        M,
        N,
        K,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        workspace13, workspace2, output = super().workspace_shapes(
            M,
            N,
            K,
            topk,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
            activation,
        )
        if current_platform.device_type in ("npu", "txda"):
            # Reserve prefill capacity before capture fixes workspace
            # addresses and locks the shared workspace against growth.
            # ``model_runner.capture_model`` calls ``lock_workspace()`` after
            # capturing, so the workspace is frozen at ``M`` from the decode
            # (capture) batch. A larger prefill batch — e.g. 16 concurrent
            # requests x ~20 prompt tokens with ``--max-num-batched-tokens
            # 512`` — then trips "Workspace is locked but allocation ...
            # requires X MB, current size is Y MB". Sizing by the configured
            # per-step token budget keeps every batch shape within the frozen
            # buffer. TXDA shares the NPU constraint, so it opts in here too.
            max_tokens = max(M, self.moe_config.max_num_tokens)
            workspace13 = (max_tokens, *workspace13[1:])
            workspace2 = (max_tokens, *workspace2[1:])
        return workspace13, workspace2, output

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        if (
            hidden_states.device.type == "npu"
            and self._lora_context is None
            and self.quant_config.quant_dtype is None
            and self.quant_config.weight_quant_dtype is None
        ):
            # v0.28 modular experts bypass the legacy fused_experts_impl patch.
            # Generic Triton MoE kernels are not usable on Ascend 910C.
            output.copy_(
                call_op(
                    "grouped_moe_experts",
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation=activation.value,
                    expert_map=expert_map,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    w1_bias=self.w1_bias,
                    w2_bias=self.w2_bias,
                    clamp_limit=self.activation_config.clamp_limit,
                )
            )
            return

        # vLLM 0.24 routes unquantized MoE through this modular Experts API.
        # Reuse the Kunlunxin implementation migrated from the known-good
        # plugin instead of entering the generic Triton two-GEMM pipeline.
        if (
            self._lora_context is None
            and getattr(current_platform, "vendor_name", None) == "kunlunxin"
        ):
            # Resolve directly so unsupported arguments propagate the original
            # provider error without disabling it for later valid requests.
            fused_experts = resolve_op("fused_experts")
            output.copy_(
                fused_experts(
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    inplace=False,
                    activation=activation.value,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
                    use_int8_w8a8=self.quant_config.use_int8_w8a8,
                    use_int8_w8a16=self.quant_config.use_int8_w8a16,
                    use_int4_w4a16=self.quant_config.use_int4_w4a16,
                    per_channel_quant=self.per_act_token_quant,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                    w1_scale=self.w1_scale,
                    w2_scale=self.w2_scale,
                    a1_scale=a1q_scale,
                    a2_scale=a2_scale,
                    block_shape=self.block_shape,
                    w1_bias=self.w1_bias,
                    w2_bias=self.w2_bias,
                )
            )
            return

        # Fast path (no LoRA): single fused FlagGems call. CUDA vendors use it
        # directly; unquantized MetaX with plain SiLU and a fixed FlagGems-vllm
        # build uses the MetaX fused backend, which also avoids the
        # step-by-step unfused numerical trajectory.
        # Qwen's two-stage path owns the output buffers and GEMM selection.
        can_fuse = self._lora_context is None and self._qwen38_silu_out is None
        metax_fast_path = (
            can_fuse
            and getattr(current_platform, "vendor_name", None) == "metax"
            and _is_metax_fast_path_supported(
                self.quant_config,
                expert_map,
                activation,
                self.activation_config,
            )
            and _metax_fused_moe_supports_invalid_route_masking()
        )
        if can_fuse and (current_platform.is_cuda() or metax_fast_path):
            from flaggems_vllm import fused_experts_impl

            # Forward ``inplace=False`` only when the resolved public entry
            # still exposes it: main (#1982) dropped the argument while the
            # release/v0.3.0 backport (#1995) keeps its ``False`` default.
            inplace_kwargs = (
                {"inplace": False}
                if _fused_experts_impl_accepts_inplace(fused_experts_impl)
                else {}
            )
            output.copy_(
                fused_experts_impl(
                    hidden_states,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation=activation.value,
                    apply_router_weight_on_input=apply_router_weight_on_input,
                    use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
                    use_int8_w8a8=self.quant_config.use_int8_w8a8,
                    use_int8_w8a16=self.quant_config.use_int8_w8a16,
                    use_int4_w4a16=self.quant_config.use_int4_w4a16,
                    per_channel_quant=self.per_act_token_quant,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                    w1_scale=self.w1_scale,
                    w2_scale=self.w2_scale,
                    a1_scale=a1q_scale,
                    a2_scale=a2_scale,
                    block_shape=self.block_shape,
                    w1_bias=self.w1_bias,
                    w2_bias=self.w2_bias,
                    **inplace_kwargs,
                )
            )
            return

        # TXDA fast path: a single fused FlagGems call using the TX81-native
        # compact-grouped MoE. The generic Triton fused_moe_kernel (tl.dot)
        # produces wrong values on TXDA, so the dispatch reference fallback is
        # unusable; this routes through FlagGems' TX81 fused_experts_impl,
        # which selects _moe_compact_grouped_gemm for bf16+silu.
        if self._lora_context is None and current_platform.device_type == "txda":
            txda_fused_experts_impl = _txda_fused_experts_impl(
                activation=activation.value,
                quant_config=self.quant_config,
                per_channel_quant=self.per_act_token_quant,
                apply_router_weight_on_input=apply_router_weight_on_input,
                expert_map=expert_map,
                a1_scale=a1q_scale,
                a2_scale=a2_scale,
                block_shape=self.block_shape,
                w1_bias=self.w1_bias,
                w2_bias=self.w2_bias,
                w1_scale=self.w1_scale,
                w2_scale=self.w2_scale,
                clamp_limit=self.activation_config.clamp_limit,
                alpha=self.activation_config.alpha,
                beta=self.activation_config.beta,
            )
            if txda_fused_experts_impl is not None:
                # The on-device meta builder needs the expert count; the weight
                # The on-device meta builder needs the expert count; the weight
                # shape is not visible to it, so publish it here. The builder
                # lives in the module that owns the public
                # ``flaggems_vllm.fused_experts_impl`` symbol; resolve it from
                # that symbol so the plugin never hardcodes the provider's
                # internal layout.
                _fx_mod = _public_fused_moe_module()
                _publish = (
                    getattr(_fx_mod, "_fl_txda_set_num_experts", None)
                    if _fx_mod is not None
                    else None
                )
                if _publish is not None and global_num_experts > 0:
                    _publish(global_num_experts)
                # clamp/alpha/beta are not part of the provider signature; the
                # gate above rejects those configurations instead of dropping
                # them here.
                output.copy_(
                    txda_fused_experts_impl(
                        hidden_states,
                        w1,
                        w2,
                        topk_weights,
                        topk_ids,
                        inplace=False,
                        activation=activation.value,
                        apply_router_weight_on_input=apply_router_weight_on_input,
                        use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
                        use_int8_w8a8=self.quant_config.use_int8_w8a8,
                        use_int8_w8a16=self.quant_config.use_int8_w8a16,
                        use_int4_w4a16=self.quant_config.use_int4_w4a16,
                        per_channel_quant=self.per_act_token_quant,
                        global_num_experts=global_num_experts,
                        expert_map=expert_map,
                        w1_scale=self.w1_scale,
                        w2_scale=self.w2_scale,
                        a1_scale=a1q_scale,
                        a2_scale=a2_scale,
                        block_shape=self.block_shape,
                        w1_bias=self.w1_bias,
                        w2_bias=self.w2_bias,
                    )
                )
                return
            # The gate rejected this configuration. Falling through is not an
            # option on TXDA: the generic Triton ``fused_moe_kernel`` uses
            # ``tl.dot``, which this same method documents as producing wrong
            # values here. Reject before any compute instead of running a
            # known-bad kernel (or the unusable reference fallback). There is
            # deliberately no environment switch to bypass this: the generic
            # path is known to compute wrong values on TXDA, so forcing it
            # would turn a clear error into silent corruption.
            raise ValueError(
                "TXDA MoE has no verified kernel for this configuration "
                f"(activation={activation.value!r}, "
                f"quant={self.quant_config.quant_dtype!r}, "
                f"per_channel_quant={self.per_act_token_quant}, "
                f"block_shape={self.block_shape}, "
                f"apply_router_weight_on_input="
                f"{apply_router_weight_on_input}, "
                "expert_map="
                f"{'yes' if expert_map is not None else 'no'}). "
                "The FlagGems compact-grouped TXDA path requires "
                "silu-family activation, no expert map, no "
                "router-weight-on-input and plain bf16/fp16 or "
                "INT8-w8a16 with scales. Adjust the model or quantization "
                "to a supported combination."
            )

        # LoRA path: step-by-step pipeline (call_op dispatch) so LoRA
        # adapters can be injected between GEMM1/activation/GEMM2.
        # Check constraints.
        if self.quant_config.use_int4_w4a16:
            assert hidden_states.size(-1) // 2 == w1.size(2), "Hidden size mismatch"
        else:
            assert hidden_states.size(-1) == w1.size(2), (
                f"Hidden size mismatch {hidden_states.size(-1)} != {w1.size(2)}"
            )

        assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
        assert hidden_states.dim() == 2
        assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
        assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
        assert hidden_states.dtype in [
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.int8,
        ]

        E, num_tokens, N, K, top_k_num = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )

        if global_num_experts == -1:
            global_num_experts = E

        config = try_get_optimal_moe_config(
            w1.size(),
            w2.size(),
            top_k_num,
            self.quant_config.config_name(hidden_states.dtype),
            num_tokens,
            block_shape=self.block_shape,
        )

        config_gemm1, config_gemm2 = config, config
        closed_moe_eligible = False
        runtime_platform = current_platform
        if self._qwen38_silu_out is not None:
            from vllm_fl.dispatch.backends.vendor.metax.impl.qwen3_8_flash_next.moe_launch import (
                select_stage_configs,
            )

            config_gemm1, config_gemm2, _ = select_stage_configs(
                config,
                num_tokens=num_tokens,
                w1_shape=w1.shape,
                w2_shape=w2.shape,
                topk=top_k_num,
                dtype=(
                    hidden_states.dtype
                    if w1.dtype == w2.dtype == hidden_states.dtype
                    else None
                ),
                vendor=runtime_platform.vendor_name,
                device_name=_metax_moe_device_name(hidden_states.device.index),
                activation=activation.value,
                quantized=(
                    self.quant_dtype is not None
                    or self.quant_config.use_fp8_w8a8
                    or self.quant_config.use_int8_w8a8
                    or self.quant_config.use_int8_w8a16
                    or self.quant_config.use_int4_w4a16
                    or self.activation_config.clamp_limit is not None
                ),
                has_lora=self._lora_context is not None,
                has_bias=self.w1_bias is not None or self.w2_bias is not None,
            )

            from vllm_fl.dispatch.backends.vendor.metax.impl.qwen3_8_flash_next.mctlass_moe import (
                moe_eligible,
            )

            closed_moe_eligible = moe_eligible(
                hidden_states,
                w1,
                w2,
                top_k_num,
                _metax_moe_device_name(hidden_states.device.index),
                activation.value,
                self.quant_dtype is not None
                or self.quant_config.use_fp8_w8a8
                or self.quant_config.use_int8_w8a8
                or self.quant_config.use_int8_w8a16
                or self.quant_config.use_int4_w4a16
                or self.activation_config.clamp_limit is not None,
                self._lora_context is not None,
                self.w1_bias is not None or self.w2_bias is not None,
                expert_map,
                global_num_experts,
                apply_router_weight_on_input,
            )

        if hidden_states.dtype == torch.bfloat16:
            compute_type = tl.bfloat16
        elif hidden_states.dtype == torch.float16:
            compute_type = tl.float16
        elif hidden_states.dtype == torch.float32:
            compute_type = tl.float32
        elif (
            hidden_states.dtype == torch.float8_e4m3fn
            or hidden_states.dtype == torch.float8_e4m3fnuz
            or hidden_states.dtype == torch.int8
        ):
            compute_type = tl.bfloat16
        else:
            raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

        # Note that the output tensor might be in workspace1
        intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
        cache2_dim = self.adjust_N_for_activation(N, activation)
        intermediate_cache2 = _resize_cache(
            workspace13, (num_tokens * top_k_num, cache2_dim)
        )
        intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))

        closed_gemm1 = closed_gemm2 = None
        if closed_moe_eligible:
            from vllm_fl.dispatch.backends.vendor.metax.impl.qwen3_8_flash_next.mctlass_moe import (
                prepare_moe_stages,
            )

            closed_gemm1, closed_gemm2 = prepare_moe_stages(
                hidden_states,
                w1,
                w2,
                intermediate_cache1,
                intermediate_cache2,
                intermediate_cache3,
                eligible=True,
            )
            if closed_gemm1 is not None:
                config_gemm1 = dict(config_gemm1, BLOCK_SIZE_M=closed_gemm1.block_m)
            if closed_gemm2 is not None:
                config_gemm2 = dict(config_gemm2, BLOCK_SIZE_M=closed_gemm2.block_m)

        sorted_token_ids, expert_ids, num_tokens_post_padded = (
            _prepare_expert_assignment(
                topk_ids,
                config_gemm1,
                num_tokens,
                top_k_num,
                global_num_experts,
                expert_map,
                use_int8_w8a16=self.quant_config.use_int8_w8a16,
                use_int4_w4a16=self.quant_config.use_int4_w4a16,
                block_shape=self.block_shape,
            )
        )

        if closed_gemm1 is not None:
            closed_gemm1.run(
                hidden_states,
                w1,
                intermediate_cache1,
                (sorted_token_ids, expert_ids, num_tokens_post_padded),
            )
        else:
            _invoke_fused_moe_triton_kernel(
                hidden_states,
                w1,
                intermediate_cache1,
                a1q_scale,
                self.w1_scale,
                None,  # topk_weights
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                False,  # mul_routed_weights
                top_k_num,
                config_gemm1,
                compute_type=compute_type,
                use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
                use_int8_w8a8=self.quant_config.use_int8_w8a8,
                use_int8_w8a16=self.quant_config.use_int8_w8a16,
                use_int4_w4a16=self.quant_config.use_int4_w4a16,
                per_channel_quant=self.per_act_token_quant,
                block_shape=self.block_shape,
                B_bias=self.w1_bias,
            )

        # LoRA w13: applied to intermediate_cache1 before activation, using
        # hidden_states as the lora_a input.  moe_lora_align_block_size is
        # called once here and results reused for the w2 LoRA below.
        sorted_token_ids_lora = None
        expert_ids_lora = None
        num_tokens_post_padded_lora = None
        token_lora_mapping = None
        lora_context = self._lora_context
        if lora_context is not None:
            (
                sorted_token_ids_lora,
                expert_ids_lora,
                num_tokens_post_padded_lora,
                token_lora_mapping,
            ) = self.apply_w13_lora(
                lora_context,
                y=intermediate_cache1,
                x=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                expert_map=expert_map,
                w1=w1,
                w2=w2,
                num_tokens=num_tokens,
                top_k_num=top_k_num,
            )

        if (
            self._qwen38_silu_out is not None
            and self._lora_context is None
            and activation == MoEActivation.SILU
            and self.activation_config.clamp_limit is None
        ):
            self._qwen38_silu_out(intermediate_cache1.view(-1, N), intermediate_cache2)
        else:
            apply_moe_activation(
                activation,
                intermediate_cache2,
                intermediate_cache1.view(-1, N),
                activation_config=self.activation_config,
                topk_ids=topk_ids,
                expert_map=expert_map,
            )

        a2q_scale: torch.Tensor | None = None

        qintermediate_cache2, a2q_scale = moe_kernel_quantize_input(
            intermediate_cache2,
            a2_scale,
            self.quant_dtype,
            self.per_act_token_quant,
            self.block_shape,
            quantization_emulation=self.quantization_emulation,
        )

        if config_gemm2["BLOCK_SIZE_M"] != config_gemm1["BLOCK_SIZE_M"]:
            sorted_token_ids, expert_ids, num_tokens_post_padded = (
                _prepare_expert_assignment(
                    topk_ids,
                    config_gemm2,
                    num_tokens,
                    top_k_num,
                    global_num_experts,
                    expert_map,
                    use_int8_w8a16=self.quant_config.use_int8_w8a16,
                    use_int4_w4a16=self.quant_config.use_int4_w4a16,
                    block_shape=self.block_shape,
                )
            )
        if closed_gemm2 is not None:
            closed_gemm2.run(
                qintermediate_cache2,
                w2,
                intermediate_cache3,
                (sorted_token_ids, expert_ids, num_tokens_post_padded),
                topk_weights,
            )
        else:
            _invoke_fused_moe_triton_kernel(
                qintermediate_cache2,
                w2,
                intermediate_cache3,
                a2q_scale,
                self.w2_scale,
                topk_weights,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                not apply_router_weight_on_input,
                1,
                config_gemm2,
                compute_type=compute_type,
                use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
                use_int8_w8a8=self.quant_config.use_int8_w8a8,
                use_int8_w8a16=self.quant_config.use_int8_w8a16,
                use_int4_w4a16=self.quant_config.use_int4_w4a16,
                per_channel_quant=self.per_act_token_quant,
                block_shape=self.block_shape,
                B_bias=self.w2_bias,
            )

        # LoRA w2: applied to intermediate_cache3 before moe_sum, using the
        # unquantized intermediate_cache2 as the lora_a input.  Reuses the
        # sorted_token_ids_lora computed above.
        if lora_context is not None:
            self.apply_w2_lora(
                lora_context,
                y=intermediate_cache3,
                x=intermediate_cache2,
                topk_weights=topk_weights,
                sorted_token_ids_lora=sorted_token_ids_lora,
                expert_ids_lora=expert_ids_lora,
                num_tokens_post_padded_lora=num_tokens_post_padded_lora,
                token_lora_mapping=token_lora_mapping,
                num_tokens=num_tokens,
                w1=w1,
                w2=w2,
                top_k_num=top_k_num,
            )

        # separate function is required for MoE + LoRA
        if getattr(current_platform, "vendor_name", None) == "metax":
            zero_invalid_expert_outputs = getattr(self, "_qwen38_clear_invalid", None)
            if zero_invalid_expert_outputs is None:
                from vllm_fl.dispatch.backends.vendor.metax.impl.moe_align_block_size import (
                    zero_invalid_expert_outputs,
                )

            zero_invalid_expert_outputs(
                intermediate_cache3, topk_ids, global_num_experts, expert_map
            )
        self.moe_sum(intermediate_cache3, output)

    def moe_sum(self, input: torch.Tensor, output: torch.Tensor) -> None:
        _moe_sum(input, output)
