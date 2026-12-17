# Copyright (c) 2025 BAAI. All rights reserved.
# Adapted from https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/platforms/cuda.py
# Below is the original copyright:
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Import custom ops and trigger registration on both legacy and stable-ABI
# vLLM wheels. Keep the attempts independent: official vLLM 0.28 wheels have
# only the stable-ABI module, so failure of the legacy import must not skip it.
import importlib
import os
from contextlib import suppress
from typing import TYPE_CHECKING, TypeVar

import torch
from typing_extensions import ParamSpec

for _extension in (
    "vllm._C",
    "vllm._C_stable_libtorch",
    "vllm._moe_C_stable_libtorch",
    "vllm._qutlass_C",
):
    # Non-CUDA platforms may not ship either extension.
    with suppress(ImportError, OSError):
        importlib.import_module(_extension)

from vllm.logger import init_logger
from vllm.platforms import Platform, PlatformEnum
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.cache import CacheDType
    from vllm.v1.attention.backends.mla.prefill.selector import (
        MLAPrefillSelectorConfig,
    )
    from vllm.v1.attention.selector import AttentionSelectorConfig
else:
    VllmConfig = None
    CacheDType = None

from vllm_fl.utils import (
    DeviceInfo,
    _env_vendor_name,
    get_device_control_env_var,
    get_device_type,
)

logger = init_logger(__name__)

# EVAS segmented LPUGraph policy. The graph mode and capture sizes come from
# the user's compilation config; these two constants only narrow them to what
# the recorded gate has validated.
#   * The validated graph topologies use TP1 or TP4 with PP=DP=1.
#   * 8 is the largest decode bucket the 0.5 gate exercises; the shared TaskMem
#     descriptor pool is finite, so larger buckets stay uncompiled.
_EVAS_GRAPH_TP_SIZES = (1, 4)
_EVAS_MAX_CUDAGRAPH_SIZE = 8


def _metax_uses_v2_runner() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    return config is not None and config.use_v2_model_runner


def _vllm_c_available() -> bool:
    """True when this build ships upstream's CUDA IR kernels (``vllm._C``)."""
    try:
        return importlib.util.find_spec("vllm._C") is not None
    except (ImportError, ValueError):
        return False


def _configure_sunrise_compilation_defaults(vllm_config: "VllmConfig") -> None:
    """Choose native PTPU decode graphs before vLLM finalizes capture sizes."""
    from vllm.config import CompilationMode, CUDAGraphMode
    from vllm.envs import VLLM_USE_BREAKABLE_CUDAGRAPH

    model = vllm_config.model_config
    compilation = vllm_config.compilation_config
    if model is None:
        return
    if model.enforce_eager:
        compilation.mode = CompilationMode.NONE
        compilation.cudagraph_mode = CUDAGraphMode.NONE
        return

    if compilation.mode not in (None, CompilationMode.NONE):
        raise NotImplementedError(
            "Sunrise/PTPU supports compilation mode NONE with native Runner V2 "
            "graphs; Dynamo/VLLM_COMPILE/Inductor model compilation is unsupported. "
            "Set compilation_config.mode=0."
        )
    if compilation.mode is None and compilation.backend not in ("", "eager"):
        raise NotImplementedError(
            "Sunrise/PTPU model compilation backend is unsupported. Use "
            "compilation_config.mode=0 for native PTPU execution."
        )
    compilation.mode = CompilationMode.NONE
    if not compilation.backend:
        compilation.backend = "eager"
    if compilation.cudagraph_mode is None:
        compilation.cudagraph_mode = (
            CUDAGraphMode.NONE
            if vllm_config.optimization_level == 0
            else CUDAGraphMode.FULL_DECODE_ONLY
        )
    if compilation.cudagraph_mode not in (
        CUDAGraphMode.NONE,
        CUDAGraphMode.FULL_DECODE_ONLY,
    ):
        raise NotImplementedError(
            "Sunrise/PTPU graphs support NONE or FULL_DECODE_ONLY; mixed FULL, "
            "PIECEWISE and FULL_AND_PIECEWISE are unsupported."
        )
    if compilation.cudagraph_mode == CUDAGraphMode.NONE:
        return
    if VLLM_USE_BREAKABLE_CUDAGRAPH:
        raise NotImplementedError(
            "Sunrise/PTPU FULL_DECODE_ONLY requires VLLM_USE_BREAKABLE_CUDAGRAPH=0."
        )
    if vllm_config.parallel_config.use_ubatching:
        raise NotImplementedError("Sunrise/PTPU graphs do not support ubatching")
    if getattr(compilation, "cudagraph_mm_encoder", False):
        raise NotImplementedError("Sunrise/PTPU encoder graphs are unsupported")
    if compilation.use_inductor_graph_partition:
        raise NotImplementedError(
            "Sunrise/PTPU graphs do not support Inductor partitioning"
        )


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _safe_device_type(device_info, vendor: str) -> str:
    """Resolve device_type so an empty runtime probe can never abort import."""
    detected = device_info.device_type
    if detected:
        return detected
    if not vendor:
        return ""
    try:
        return get_device_type(vendor)
    except ValueError:
        logger.warning("[vllm_fl] vendor %r is not in VENDOR_DEVICE_MAP", vendor)
        return ""


dist_backend_dict = {
    "npu": "hccl",
    "cuda": "nccl",
    "musa": "mccl",
    "gcu": "eccl",
    "txda": "tccl",
    "lpu": "zccl",
}


def _use_flagcx(vendor_name: str) -> bool:
    if "FLAGCX_PATH" in os.environ:
        return True
    if vendor_name != "kunlunxin":
        return False
    try:
        from flagcx.api import FLAGCXLibrary
    except (ImportError, OSError):
        return False
    return callable(FLAGCXLibrary)


class PlatformFL(Platform):
    _enum = PlatformEnum.OOT
    device_info = DeviceInfo()
    # The runtime probe (FlagGems DeviceDetector) reports nothing on some
    # runtimes, e.g. CI containers where vendor detection is not wired up.
    # GEMS_VENDOR is the vendor override FlagGems itself honours, so consult it
    # before giving up: an empty vendor makes get_device_type() raise while this
    # class body is evaluated, which aborts the module import and makes vLLM
    # silently fall back to UnspecifiedPlatform (device_type "", no
    # vendor_name) instead of ever using this plugin.
    vendor_name = device_info.vendor_name or _env_vendor_name()
    # Resolve device_type once and reuse the result below. An empty probe must
    # never overwrite the static VENDOR_DEVICE_MAP entry resolved here.
    device_type = _safe_device_type(device_info, vendor_name)
    # cuda_alike (nvidia/metax): device_name = vendor_name (not used in torch.device)
    # non-cuda_alike (iluvatar/ascend): device_name = device_type (used in torch.device)
    device_name = (
        vendor_name
        if (device_type == "cuda" and vendor_name not in ("iluvatar", "hygon", "amd"))
        else device_type
    )
    dispatch_key = device_info.dispatch_key
    torch_device_fn = device_info.torch_device_fn
    ray_device_key: str = "GPU"
    # Backend for vLLM's standalone ``@torch.compile`` call sites. A few layers
    # compile themselves through ``current_platform.simple_compile_backend`` --
    # ``get_masked_input_and_mask`` in
    # ``vllm/model_executor/layers/vocab_parallel_embedding.py`` is the one an
    # ordinary model hits. Those decorators read the attribute directly, so they
    # bypass ``get_compile_backend()`` and still run Inductor even when the
    # engine reports "Inductor compilation was disabled by user settings" under
    # ``CompilationMode.NONE``. On AMD that fails inside ``warmup_kernels`` with
    # ``ValueError: Expected a cuda device, but got: cpu`` from Inductor's
    # ``preserve_rng_state``. Dynamo tracing itself is fine, so use the eager
    # backend there: the traced graph is kept and only Inductor codegen is
    # dropped. The torch-ptpu stack also lacks a PTPU Inductor code generator.
    simple_compile_backend: str = (
        "eager"
        if device_type in ("npu", "ptpu", "txda", "lpu") or vendor_name == "amd"
        else "inductor"
    )
    device_control_env_var: str = (
        "ASCEND_RT_VISIBLE_DEVICES"
        if device_type == "npu"
        else "MUSA_VISIBLE_DEVICES"
        if device_type == "musa"
        else "CUDA_VISIBLE_DEVICES"
    )
    ray_noset_device_env_vars: list[str] = [
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
    ]
    dist_backend: str = (
        "flagcx"
        if _use_flagcx(device_info.vendor_name)
        else dist_backend_dict.get(device_name, "nccl")
    )
    # Dispatched per vendor via VENDOR_DEVICE_MAP so a logical device ID can be
    # translated into the ordinal visible to this process. Leaving the
    # base-class placeholder makes that translation a silent no-op, which picks
    # the wrong GPU whenever a launcher isolates devices per worker (Ray
    # multi-node in particular).
    device_control_env_var: str = get_device_control_env_var(device_info.vendor_name)

    # Emitted while the class body is evaluated, i.e. as soon as vLLM resolves
    # this platform plugin. If a later CI run still reports UnspecifiedPlatform,
    # this line proves whether PlatformFL was built at all and with which
    # vendor/device_type, instead of leaving it to inference from current_platform.
    logger.info(
        "[vllm_fl] PlatformFL resolved: vendor_name=%r device_type=%r "
        "device_name=%r detector=%s GEMS_VENDOR=%r",
        vendor_name,
        device_type,
        device_name,
        type(device_info.device).__name__,
        _env_vendor_name(),
    )
    if not vendor_name or not device_type:
        logger.error(
            "[vllm_fl] No vendor/device_type resolved (FlagGems detector empty "
            "and GEMS_VENDOR unset). Set GEMS_VENDOR to the accelerator vendor; "
            "the platform plugin cannot bind a vendor backend otherwise."
        )

    def is_cuda_alike(self) -> bool:
        """Stateless version of [torch.cuda.is_available][]."""
        if self.vendor_name == "iluvatar":
            return False
        if self.device_type == "musa":
            return True
        if self.vendor_name == "hygon":
            return False
        if self.vendor_name in ("gcu", "enflame"):
            return True
        return self.device_type == "cuda"

    def is_cuda(self) -> bool:
        """Stateless version of [torch.cuda.is_available][]."""
        return self.device_type == "cuda" and self.vendor_name == "nvidia"

    def is_rocm(self) -> bool:
        """Report AMD ROCm so vLLM's own ROCm handling applies.

        ``PlatformFL`` registers as ``PlatformEnum.OOT``, so the base
        implementation answers False for every vendor. vLLM gates a great deal
        of behaviour on ``is_rocm()`` -- including skipping the TileLang JIT hook,
        whose symbols are broken on ROCm and abort the process inside
        ``tvm_ffi`` -- so AMD must answer truthfully here.
        """
        return self.vendor_name == "amd"

    def is_sleep_mode_available(self) -> bool:
        return self.vendor_name == "nvidia"

    def is_musa(self) -> bool:
        return hasattr(torch, "musa") and torch.musa.is_available()

    def is_gcu(self) -> bool:
        return hasattr(torch, "gcu") and torch.gcu.is_available()

    @property
    def supported_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def check_if_supports_dtype(cls, torch_dtype: torch.dtype):
        """
        Check if the dtype is supported by the current platform.
        """
        if (
            cls.vendor_name == "nvidia"
            and torch_dtype == torch.bfloat16
            and not cls.has_device_capability(80)
        ):
            capability = cls.get_device_capability()
            gpu_name = cls.get_device_name()
            compute_str = (
                "does not have a compute capability"
                if capability is None
                else f"has compute capability {capability.as_version_str()}"
            )
            raise ValueError(
                "Bfloat16 is only supported on GPUs with compute capability "
                f"of at least 8.0. Your {gpu_name} GPU {compute_str}."
            )

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        cls.torch_device_fn.empty_cache()
        cls.torch_device_fn.reset_peak_memory_stats(device)
        return cls.torch_device_fn.max_memory_allocated(device)

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """
        Set the device for the current platform.
        """
        cls.torch_device_fn.set_device(device)
        if cls.vendor_name == "nvidia":
            # Force CUDA context initialization, matching vLLM v0.28.0.
            _ = torch.zeros(1, device=device)

    @classmethod
    def empty_cache(cls) -> None:
        cls.torch_device_fn.empty_cache()

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return cls.device_name

    ### TODO(lms): change pin_memory depend device
    @classmethod
    def is_pin_memory_available(cls):
        return cls.device_type in ["cuda", "xpu", "npu", "musa", "gcu", "lpu"]

    @classmethod
    def import_kernels(cls) -> None:
        """Import device-specific kernels."""
        logger.info(f"current vendor_name is: {cls.vendor_name}")

        if cls.vendor_name == "metax":
            try:
                import mcoplib._C  # noqa: F401
            except ImportError:
                logger.warning("Failed to import mcoplib._C")

            try:
                import mcoplib._moe_C  # noqa: F401
            except ImportError:
                logger.warning("Failed to import mcoplib._moe_C")

            try:
                import vllm_fl.dispatch.backends.vendor.metax.patches  # noqa: F401
            except Exception as e:
                logger.warning(f"Failed to import maca patches: {e}")
        else:
            super().import_kernels()

        if cls.device_type == "musa":
            try:
                from vllm_fl.dispatch.backends.vendor.musa.patch import (
                    apply_musa_patches,
                )

                apply_musa_patches()
            except Exception as e:
                logger.warning(f"Failed to apply MUSA patches: {e}")

        if cls.device_type == "txda":
            # Torch-level patches only (stream handling, device guard).
            # Model-level patches live in vendor/txda/register_ops.py to avoid
            # circular imports while `import vllm` is still in progress.
            #
            # The installer rolls every patch back on failure, so surfacing the
            # error is the safe behaviour: continuing without the patches
            # produces wrong results (a stale current_stream silently drops
            # collectives out of graph capture), which is worse than failing
            # to start.
            from vllm_fl.dispatch.backends.vendor.txda.patch import (
                apply_txda_patches,
            )

            apply_txda_patches()

    @classmethod
    def import_ir_kernels(cls) -> None:
        """Import executable IR providers for the active device."""
        if cls.device_type == "ptpu":
            # The empty wheel has no CUDA vllm_c providers. Native IR ops use
            # real PyTorch operations and retain enabled FlagGems dispatch.
            import vllm.ir.ops  # noqa: F401

            return
        import vllm.kernels  # noqa: F401

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: "VllmConfig") -> None:
        """Install vendor defaults before vLLM resolves compilation and graphs.

        MetaX keeps explicit eager, optimization-level and graph settings.
        Sunrise and Kunlunxin use native decode graphs without torch.compile.
        """
        if cls.device_type == "ptpu":
            _configure_sunrise_compilation_defaults(vllm_config)
            return
        if cls.device_type == "cuda" and cls.vendor_name == "kunlunxin":
            from vllm.config.compilation import CompilationMode

            # Resolve native kernel defaults before vLLM enables compile-only
            # custom-op and IR behavior. Native decode graphs do not need it.
            vllm_config.compilation_config.mode = CompilationMode.NONE
            return
        if cls.device_type == "lpu":
            from vllm.config.compilation import CompilationMode

            # EVAS uses native segmented LPUGraph decode capture without
            # Dynamo/Inductor compilation.
            vllm_config.compilation_config.mode = CompilationMode.NONE
            return
        if cls.vendor_name != "metax":
            return

        # import_kernels() applies the patches while vLLM may still be
        # initialising, so one of them can hit a circular import. Retry the
        # leftovers here, before any model layer is built.
        from vllm_fl.dispatch.backends.vendor.metax.patches import ensure_patches

        failed_patches = ensure_patches()
        if failed_patches:
            logger.warning("metax patches not applied: %s", sorted(failed_patches))

        compilation_config = getattr(vllm_config, "compilation_config", None)
        if compilation_config is None:
            return

        from vllm.config import CUDAGraphMode
        from vllm.config.compilation import CompilationMode

        if compilation_config.mode == CompilationMode.NONE:
            # Explicit eager / no-graph run.
            return
        if compilation_config.cudagraph_mode is not None:
            # Explicit -cc.cudagraph_mode=... ; do not override.
            return

        # PIECEWISE only: use_inductor_graph_partition is rejected by
        # torch 2.8.0+metax, so graph partitioning stays off.
        compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
        if not getattr(compilation_config, "cudagraph_capture_sizes", None):
            compilation_config.cudagraph_capture_sizes = [
                1,
                2,
                4,
                8,
                16,
                32,
                64,
                128,
                256,
            ]
        if hasattr(compilation_config, "cudagraph_mm_encoder"):
            compilation_config.cudagraph_mm_encoder = False
        pass_config = getattr(compilation_config, "pass_config", None)
        if pass_config is not None:
            pass_config.fuse_rope_kvcache_cat_mla = False

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        if cls.device_type == "ptpu" and vllm_config.is_mm_encoder_only:
            raise NotImplementedError(
                "Sunrise does not support encoder-only execution on PTPU."
            )
        if cls.device_type == "gcu":
            model_config = getattr(vllm_config, "model_config", None)
            speculative_config = getattr(vllm_config, "speculative_config", None)
            if (
                getattr(model_config, "is_hybrid", False)
                and speculative_config is not None
                and getattr(vllm_config.cache_config, "mamba_cache_mode", None)
                == "align"
            ):
                # vLLM's speculative align path fuses Mamba state copies on
                # device, bypassing the GCU address translation in
                # do_mamba_copy_block. Reject it before allocating cache state.
                raise ValueError(
                    "Enflame does not support speculative decoding for hybrid "
                    "models with mamba_cache_mode='align': the fused Mamba state "
                    "copy kernels do not translate GCU addresses. Disable "
                    "speculative decoding for this configuration."
                )
        if cls.vendor_name in ("gcu", "enflame"):
            # vLLM may load a compiled artifact before invoking Inductor, so
            # invalidate its cache as well as Torch's dtype-corrupted artifacts.
            from vllm_fl.dispatch.backends.vendor.gcu.compilation_config import (
                configure_codegen_cache,
            )

            configure_codegen_cache(vllm_config.compilation_config)
            from vllm_fl.attention.utils import patch_mm_encoder_attention

            # Install before CustomOp caches even a disabled encoder's native
            # method during construction; backend selection happens later.
            patch_mm_encoder_attention()

        model_config = vllm_config.model_config
        if (
            cls.vendor_name == "kunlunxin"
            and getattr(vllm_config, "speculative_config", None) is not None
            and (
                getattr(model_config, "is_hybrid", False)
                or getattr(model_config, "is_attention_free", False)
            )
            and vllm_config.cache_config.mamba_cache_mode == "align"
        ):
            raise ValueError(
                "Kunlunxin does not support speculative decoding with Mamba "
                "cache mode 'align'. Disable speculative decoding or use "
                "--no-enable-prefix-caching."
            )
        parallel_config = vllm_config.parallel_config
        if cls.device_type == "txda":
            if getattr(vllm_config, "speculative_config", None) is not None:
                raise ValueError(
                    "Tsingmicro TXDA does not support speculative decoding; "
                    "the fused speculative Mamba state-copy path is unsupported. "
                    "Remove --speculative-config to use the FL/V1 runner."
                )
            parallel_config.disable_custom_all_reduce = True
            if any(
                getattr(parallel_config, field, 1) > 1
                for field in (
                    "prefill_context_parallel_size",
                    "decode_context_parallel_size",
                )
            ):
                raise ValueError(
                    "Tsingmicro TXDA SDPA does not support context parallelism; "
                    "prefill_context_parallel_size and decode_context_parallel_size "
                    "must both be 1."
                )
            world_size = getattr(parallel_config, "world_size_across_dp", None)
            if world_size is None:
                world_size = 1
                for field in (
                    "tensor_parallel_size",
                    "pipeline_parallel_size",
                    "data_parallel_size",
                ):
                    world_size *= getattr(parallel_config, field, 1)
            if world_size > 1 and cls.dist_backend != "flagcx":
                raise ValueError(
                    "Tsingmicro TXDA multi-device execution requires FlagCX. "
                    "Set FLAGCX_PATH to a valid TXDA FlagCX repository containing "
                    "plugin/interservice/flagcx_wrapper.py and build/lib/libflagcx.so."
                )
        if cls.device_type == "npu" and model_config is not None:
            from vllm_fl.dispatch.backends.vendor.ascend.patches.ascend_glm_dsa import (
                prepare_glm_dsa_dense_fallback,
            )

            if prepare_glm_dsa_dense_fallback(model_config):
                logger.warning_once(
                    "Ascend uses dense attention for GLM DSA because sparse MLA "
                    "is not available; max_model_len is limited to index_topk."
                )
                # VllmConfig validates parallelism before the platform hook.
                # Revalidate after changing MLA/KV-head semantics so DCP and TP
                # constraints are checked against the dense architecture.
                model_config.verify_with_parallel_config(parallel_config)
        if cls.device_type == "ptpu":
            parallel_config.worker_cls = "vllm_fl.worker.sunrise_worker.SunriseWorker"
        elif cls.device_type == "gcu":
            # gcu300 (S60) keeps the vendored WorkerGCU; gcu400 (L600) keeps
            # the pre-merge V1 WorkerFL path (the vendored WorkerGCU relies on
            # vLLM's event-based async output pipeline, which hangs on L600).
            from vllm_fl.dispatch.backends.vendor.gcu.impl.device_arch import (
                get_gcu_arch,
            )

            arch = get_gcu_arch()
            if arch == "gcu300":
                parallel_config.worker_cls = (
                    "vllm_fl.dispatch.backends.vendor.gcu.worker.worker.WorkerGCU"
                )
            elif arch == "gcu400":
                parallel_config.worker_cls = "vllm_fl.worker.worker.WorkerFL"
            else:
                # Never silently treat an unavailable probe as L600. Fail
                # loudly and ask the launcher to pin the SoC explicitly.
                raise RuntimeError(
                    "GCU architecture probe failed/unknown (%r). Set "
                    "VLLM_FL_GCU_FORCE_ARCH=gcu300 or gcu400 to select the "
                    "worker explicitly." % (arch,)
                )
        elif cls.vendor_name == "iluvatar":
            parallel_config.worker_cls = "vllm_fl.dispatch.backends.vendor.iluvatar.worker.worker.IluvatarWorkerFL"
        else:
            parallel_config.worker_cls = "vllm_fl.worker.worker.WorkerFL"

        scheduler_config = vllm_config.scheduler_config
        if (
            model_config is not None
            and model_config.is_mm_prefix_lm
            and scheduler_config.is_multimodal_model
            and not scheduler_config.disable_chunked_mm_input
        ):
            logger.warning_once(
                "Forcing --disable_chunked_mm_input for models with "
                "multimodal-bidirectional attention."
            )
            scheduler_config.disable_chunked_mm_input = True

        cache_config = vllm_config.cache_config
        if cache_config and cache_config.block_size is None:
            # Ascend NPU requires block_size to be a multiple of 128
            # CUDA can use smaller block sizes like 16
            if cls.device_type == "npu":
                cache_config.block_size = 128
                logger.info("Setting kv cache block size to 128 for Ascend NPU.")
            elif cls.vendor_name == "kunlunxin":
                cache_config.block_size = 128
                logger.info("Setting kv cache block size to 128 for Kunlunxin.")
            elif cls.device_type == "musa":
                cache_config.block_size = 64
                logger.info("Setting kv cache block size to 64 for MUSA.")
            elif cls.device_type == "lpu":
                cache_config.block_size = 128
                logger.info("Setting kv cache block size to 128 for EVAS.")
            else:
                cache_config.block_size = 16
        if cls.device_type == "npu":
            from vllm_fl.dispatch.backends.vendor.ascend.patch import refresh_block_size

            refresh_block_size(vllm_config)

        # TODO(lucas): handle this more gracefully
        # Note: model_config may be None during testing
        # Note: block_size is initialized in
        # HybridAttentionMambaModelConfig.verify_and_update_config
        # for models with both attention and mamba,
        # and doesn't need to be reinitialized here
        if (
            model_config is not None
            and model_config.use_mla
            and cache_config.block_size is not None
            and cache_config.block_size % 64 != 0
        ):
            cache_config.block_size = 64
            logger.info("Forcing kv cache block size to 64 for FlagOSMLA backend.")

        # lazy import to avoid circular import
        from vllm.config import CUDAGraphMode
        from vllm.config.compilation import CompilationMode

        compilation_config = vllm_config.compilation_config
        if (
            cls.vendor_name in ("gcu", "enflame")
            and getattr(compilation_config, "backend", None) == "inductor"
            and getattr(compilation_config, "mode", CompilationMode.NONE)
            != CompilationMode.NONE
        ):
            # TorchGCU's range header uses xloop, whose enclosing loop is only
            # emitted by its standalone kernel generator. Inductor combo
            # kernels reuse that header without defining xloop.
            compilation_config.inductor_compile_config.update(
                combo_kernels=False,
                benchmark_combo_kernel=False,
            )
        if compilation_config.compile_sizes is None:
            compilation_config.compile_sizes = []

        if cls.device_type == "musa":
            # vLLM enables horizontal fusion on accelerator backends with Torch 2.9.
            # MUSA combo-kernel autotuning can exhaust device memory before the
            # model's normal profile forward executes. Keep Inductor and graph
            # capture, but compile these nodes separately on MUSA.
            compilation_config.inductor_compile_config["combo_kernels"] = False
            compilation_config.inductor_compile_config["benchmark_combo_kernel"] = False

        if cls.device_type == "txda":
            if compilation_config.mode != CompilationMode.NONE:
                raise ValueError(
                    "Tsingmicro TXDA supports eager execution only; compilation "
                    "must be disabled. Use --enforce-eager."
                )

        if getattr(cls, "vendor_name", None) == "iluvatar":
            from vllm_fl.dispatch.backends.vendor.iluvatar.compilation import (
                configure_compilation,
            )

            configure_compilation(compilation_config, model_config)

        if cls.device_type == "npu":
            from vllm_fl.dispatch.backends.vendor.ascend.patches.compilation import (
                _configure_ascend_compilation,
            )

            _configure_ascend_compilation(vllm_config)

        if (
            cls.device_type == "musa"
            and compilation_config.cudagraph_mode.has_full_cudagraphs()
        ):
            logger.info(
                "MUSA: Downgrading cudagraph_mode from %s to PIECEWISE because "
                "FULL cudagraphs require musaStreamCaptureModeThreadLocal which "
                "is not yet supported by torch_musa. PIECEWISE graphs still "
                "provide graph capture benefits for non-TP-communication regions.",
                compilation_config.cudagraph_mode,
            )
            compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE

        if (
            cls.device_type == "musa"
            and compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        ):
            from vllm_fl.dispatch.backends.vendor.musa.graph_config import (
                limit_cudagraph_capture_sizes,
            )

            thinned = limit_cudagraph_capture_sizes(compilation_config)
            if thinned is not None:
                logger.info(
                    "MUSA: limiting cudagraph capture to %d batch sizes %s "
                    "(torch_musa does not share the graph pool across captures)",
                    len(thinned),
                    thinned,
                )

        if (
            parallel_config.all2all_backend == "deepep_high_throughput"
            and parallel_config.data_parallel_size > 1
            and compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        ):
            # TODO: Piecewise Cuda graph might be enabled
            # if torch compile cache key issue fixed
            # See https://github.com/vllm-project/vllm/pull/25093
            logger.info(
                "WideEP: Disabling CUDA Graphs since DeepEP high-throughput "
                "kernels are optimized for prefill and are incompatible with "
                "CUDA Graphs. "
                "In order to use CUDA Graphs for decode-optimized workloads, "
                "use --all2all-backend with another option, such as "
                "deepep_low_latency, pplx, or allgather_reducescatter."
            )
            compilation_config.cudagraph_mode = CUDAGraphMode.NONE

        # Test stand-ins may omit async_scheduling; None means "not resolved
        # yet", i.e. the default: enabled.
        _async_scheduling = getattr(scheduler_config, "async_scheduling", False)
        if cls.vendor_name == "kunlunxin" and _async_scheduling is not False:
            # P800: async scheduling overlaps the CPU->GPU input copies of the
            # next step with the current step's compute. With CUDA graphs that
            # overlap faults on the first real request inside
            # synchronize_input_prep() with an illegal memory access (host side:
            # KL_XID_KERNEL_EXCEPTION). vLLM leaves the flag disabled by default
            # on this platform; honour an explicit --async-scheduling by
            # turning it off rather than shipping a known-faulting combination.
            logger.warning_once(
                "Kunlunxin: disabling async scheduling; the overlap faults "
                "with CUDA graphs on P800."
            )
            scheduler_config.async_scheduling = False

        if cls.device_type == "cuda" and cls.vendor_name == "kunlunxin":
            # P800 uses native decode graphs. Inductor and PIECEWISE capture
            # can fault on the first real request on this runtime.
            compilation_config.mode = CompilationMode.NONE
            compilation_config.cudagraph_mm_encoder = False
            if kernel_config := getattr(vllm_config, "kernel_config", None):
                # The upstream slot-mapping JIT warmup registers a Triton
                # kernel that the vendor replaces with a Torch implementation.
                kernel_config.enable_jit_warmup = False

            graph_mode = compilation_config.cudagraph_mode
            if graph_mode != CUDAGraphMode.NONE:
                # Capture a bounded set of decode descriptors. Each descriptor
                # has a private graph pool; uncaptured sizes run eagerly.
                sizes = [
                    size
                    for size in compilation_config.cudagraph_capture_sizes or ()
                    if size <= 8
                ]
                if graph_mode.has_full_cudagraphs() and sizes:
                    compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
                    compilation_config.cudagraph_capture_sizes = sizes
                    compilation_config.max_cudagraph_capture_size = max(sizes)
                    logger.info("Kunlunxin: capturing decode graph sizes %s", sizes)
                else:
                    if graph_mode.has_full_cudagraphs():
                        logger.warning(
                            "Kunlunxin graph capture disabled because none of the "
                            "requested sizes %s fit the supported range of 1 to 8. "
                            "Falling back to eager execution.",
                            compilation_config.cudagraph_capture_sizes,
                        )
                    compilation_config.cudagraph_mode = CUDAGraphMode.NONE
                    compilation_config.cudagraph_capture_sizes = []
                    compilation_config.max_cudagraph_capture_size = 0

        if cls.device_type == "lpu":
            if _async_scheduling is not False:
                # EVAS LPU: async scheduling overlaps the next step's
                # CPU->LPU input copies with the current step's compute.
                # On this driver the overlap races the small-pool allocator
                # and the static graph input buffers, so turn it off rather
                # than shipping a known race. An explicit
                # ``--no-async-scheduling`` is already honoured.
                logger.warning_once(
                    "EVAS: disabling async scheduling; step overlap races "
                    "LPU static graph buffers and small-pool allocations."
                )
                scheduler_config.async_scheduling = False

            # EVAS collectives run through the zccl (flashevo xccl) backend;
            # vLLM's custom all-reduce assumes CUDA P2P/NVLink kernels.
            parallel_config.disable_custom_all_reduce = True
            if getattr(parallel_config, "enable_batch_sharded_sampling", False):
                logger.warning_once(
                    "EVAS: disabling enable_batch_sharded_sampling because "
                    "BatchSharder relies on all_to_all_single, which is not "
                    "validated on the EVAS collective backend."
                )
                parallel_config.enable_batch_sharded_sampling = False

            compilation_config.mode = CompilationMode.NONE
            compilation_config.cudagraph_mm_encoder = False

            tp = getattr(parallel_config, "tensor_parallel_size", 1)
            pp = getattr(parallel_config, "pipeline_parallel_size", 1)
            dp = getattr(parallel_config, "data_parallel_size", 1)
            graph_mode = compilation_config.cudagraph_mode
            if graph_mode != CUDAGraphMode.NONE and (
                tp not in _EVAS_GRAPH_TP_SIZES or pp != 1 or dp != 1
            ):
                logger.info(
                    "EVAS: disabling LPUGraph for TP=%d PP=%d DP=%d. "
                    "Validated topologies use TP1 or TP4 with PP=DP=1.",
                    tp,
                    pp,
                    dp,
                )
                compilation_config.cudagraph_mode = CUDAGraphMode.NONE
                compilation_config.cudagraph_capture_sizes = []
                compilation_config.max_cudagraph_capture_size = 0
                graph_mode = CUDAGraphMode.NONE

            if graph_mode != CUDAGraphMode.NONE:
                candidates = sorted(
                    {
                        size
                        for size in compilation_config.cudagraph_capture_sizes or ()
                        if 0 < size <= _EVAS_MAX_CUDAGRAPH_SIZE
                    }
                )
                max_num_seqs = getattr(scheduler_config, "max_num_seqs", None)
                if max_num_seqs:
                    upper = min(int(max_num_seqs), _EVAS_MAX_CUDAGRAPH_SIZE)
                    candidates = [s for s in candidates if s <= upper]
                # EVAS SDK 0.2.6 has a fixed device TaskMem descriptor pool
                # shared across uploaded LPUGraphs (~7k-8k nodes total).
                # Dense models and compact MoE models (<=48 layers, e.g.
                # Qwen3.6-35B-A3B with EP=2 fused MoE + packed GDN decode)
                # fit two full buckets ([min, max], e.g. [1, 8]); deeper MoE
                # models (>48 layers or unknown depth) capture one bucket
                # ([max], e.g. [8]) instead of overflowing TaskMem.
                is_moe_model = bool(
                    model_config is not None and getattr(model_config, "is_moe", False)
                )
                num_layers = None
                if model_config is not None:
                    for cfg_attr in ("hf_text_config", "hf_config"):
                        sub_cfg = getattr(model_config, cfg_attr, None)
                        layers = getattr(sub_cfg, "num_hidden_layers", None)
                        if isinstance(layers, int) and layers > 0:
                            num_layers = layers
                            break
                is_deep_moe = is_moe_model and (num_layers is None or num_layers > 48)
                if is_deep_moe and len(candidates) > 1:
                    sizes = [candidates[-1]]
                elif len(candidates) > 2:
                    sizes = [candidates[0], candidates[-1]]
                else:
                    sizes = candidates
                if graph_mode.has_full_cudagraphs() and sizes:
                    compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
                    compilation_config.cudagraph_capture_sizes = sizes
                    compilation_config.max_cudagraph_capture_size = max(sizes)
                    logger.info(
                        "EVAS: capturing segmented LPUGraph decode sizes %s",
                        sizes,
                    )
                else:
                    if graph_mode.has_full_cudagraphs():
                        logger.warning(
                            "EVAS LPUGraph capture disabled because none of the "
                            "requested sizes %s fit the supported range 1..%d. "
                            "Falling back to eager execution.",
                            compilation_config.cudagraph_capture_sizes,
                            _EVAS_MAX_CUDAGRAPH_SIZE,
                        )
                    compilation_config.cudagraph_mode = CUDAGraphMode.NONE
                    compilation_config.cudagraph_capture_sizes = []
                    compilation_config.max_cudagraph_capture_size = 0

        # --------------------------------------------------------
        # maca specific config updates
        if cls.vendor_name == "metax":
            if model_config is not None:
                model_config.disable_cascade_attn = True
            if attention_config := vllm_config.attention_config:
                attention_config.use_trtllm_attention = False
                if attention_config.mla_prefill_backend is None:
                    from vllm.v1.attention.backends.mla.prefill.registry import (
                        MLAPrefillBackendEnum,
                    )

                    attention_config.mla_prefill_backend = (
                        MLAPrefillBackendEnum.FLASH_ATTN
                    )

            # Graph defaults (PIECEWISE, capture sizes, no mm-encoder graph)
            # are installed in apply_config_platform_defaults so that explicit
            # --enforce-eager / cudagraph_mode=NONE keep winning.

        # GCU relies on ECCL for collectives; custom all-reduce kernels are
        # not available.
        if cls.vendor_name in ("gcu", "enflame"):
            parallel_config.disable_custom_all_reduce = True
            # GCU-specific compilation defaults (hybrid+MoE capture coverage)
            # live in the vendor backend; nothing here affects other vendors.
            from vllm_fl.dispatch.backends.vendor.gcu.impl.platform_config import (
                adjust_compilation_config_for_gcu,
            )

            adjust_compilation_config_for_gcu(model_config, compilation_config)

        if (
            cls.device_type == "musa"
            and cls.dist_backend == "mccl"
            and parallel_config.tensor_parallel_size > 1
            and compilation_config.mode == CompilationMode.VLLM_COMPILE
            and compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
            and not compilation_config.use_inductor_graph_partition
        ):
            # This platform hook runs before vLLM initializes default split ops.
            # Use its public initializer to retain attention/KV boundaries and
            # any fusion-driven graph-mode changes before adding the TP boundary.
            effective_dp_size = (
                parallel_config.data_parallel_size
                if model_config is None or model_config.is_moe
                else 1
            )
            compilation_config.set_splitting_ops_for_v1(
                all2all_backend=parallel_config.all2all_backend,
                data_parallel_size=effective_dp_size,
            )
            if (
                compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
                and "vllm::all_reduce" not in compilation_config.splitting_ops
            ):
                compilation_config.splitting_ops.append("vllm::all_reduce")
            # vLLM 0.32 lowers TP collectives to `_c10d_functional` ops, not the
            # `vllm::all_reduce` wrapper. torch_musa's MCCL cannot submit or poll
            # those while a graph is recording, so split them out too; they then
            # run eagerly between the captured regions.
            if compilation_config.cudagraph_mode.has_piecewise_cudagraphs():
                from vllm_fl.dispatch.backends.vendor.musa.graph_config import (
                    append_collective_splitting_ops,
                )

                if append_collective_splitting_ops(compilation_config.splitting_ops):
                    logger.info(
                        "MUSA: excluding c10d collectives from cudagraphs "
                        "(MCCL is not capture-safe); splitting_ops=%s",
                        compilation_config.splitting_ops,
                    )

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum | None",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        """Get the attention backend class path using the dispatch mechanism."""
        from vllm_fl.dispatch import call_op

        use_mla = attn_selector_config.use_mla
        use_sparse = attn_selector_config.use_sparse
        if cls.vendor_name == "amd" and use_sparse:
            raise NotImplementedError("Sparse MLA is unsupported by the AMD backend")

        backend_path = call_op(
            "attention_backend", use_mla=use_mla, use_sparse=use_sparse
        )

        logger.info_once(
            "Using attention backend via dispatch (use_mla=%s, use_sparse=%s): %s",
            use_mla,
            use_sparse,
            backend_path,
            scope="local",
        )
        logger.info(
            "Using attention backend via dispatch (use_mla=%s): %s",
            use_mla,
            backend_path,
        )
        return backend_path

    @classmethod
    def get_mla_prefill_backend_cls(
        cls, mla_selector_config: "MLAPrefillSelectorConfig"
    ):
        """Select the MLA prefill backend for this platform.

        Upstream only registers CUDA-oriented MLA prefill backends
        (FLASH_ATTN / FLASHINFER / TRTLLM_RAGGED / TOKENSPEED_MLA), so MUSA
        fails dense MLA layer construction with ``No valid MLA prefill backend
        found``. MUSA supplies vLLM's device-agnostic dense PyTorch
        implementation instead (``F.scaled_dot_product_attention`` rejects the
        MLA qk/v dimension pair on torch_musa 2.9.1); MLA decode still uses the
        upstream TRITON_MLA backend.
        """
        if cls.device_type == "musa":
            from vllm_fl.dispatch.backends.vendor.musa.mla_prefill import (
                MusaSDPAMLAPrefillBackend,
            )

            return MusaSDPAMLAPrefillBackend
        return super().get_mla_prefill_backend_cls(mla_selector_config)

    @classmethod
    def get_supported_vit_attn_backends(cls) -> list["AttentionBackendEnum"]:
        if cls.vendor_name == "amd":
            # AMD defers ViT backend selection to vLLM's ROCm platform, so it
            # must accept everything that platform can return (notably the
            # Triton flash-attention backend used on RDNA).
            try:
                from vllm.platforms.rocm import RocmPlatform
            except ImportError:
                logger.warning(
                    "[vllm_fl] RocmPlatform unavailable; defaulting AMD ViT "
                    "supported backends to TORCH_SDPA."
                )
                return [AttentionBackendEnum.TORCH_SDPA]
            return RocmPlatform.get_supported_vit_attn_backends()
        return [
            AttentionBackendEnum.TORCH_SDPA,
            AttentionBackendEnum.FLASH_ATTN,
        ]

    @classmethod
    def get_vit_attn_backend(
        cls,
        head_size: int,
        dtype: torch.dtype,
        backend: "AttentionBackendEnum | None" = None,
    ) -> "AttentionBackendEnum":
        from vllm_fl.attention.utils import patch_mm_encoder_attention

        patch_mm_encoder_attention()
        if backend is not None:
            assert backend in cls.get_supported_vit_attn_backends(), (
                f"Backend {backend} is not supported for vit attention. "
                f"Supported backends are: {cls.get_supported_vit_attn_backends()}"
            )
            if (
                cls.vendor_name in ("gcu", "enflame")
                and backend == AttentionBackendEnum.FLASH_ATTN
            ):
                from vllm_fl.dispatch.backends.vendor.gcu.impl.attention import (
                    AttentionGCUBackend,
                )

                if not (
                    head_size > 0
                    and AttentionGCUBackend.supports_head_size(head_size)
                    and AttentionGCUBackend.supports_dtype(dtype)
                ):
                    raise ValueError(
                        "Enflame vision FlashAttention requires FP16/BF16 and "
                        "a positive head size divisible by 8 and at most 256; "
                        f"got head_size={head_size}, dtype={dtype}."
                    )
            logger.info_once(f"Using backend {backend} for vit attention")
            return backend

        if cls.vendor_name in ("gcu", "enflame"):
            from vllm_fl.dispatch.backends.vendor.gcu.impl.attention import (
                AttentionGCUBackend,
            )

            if (
                head_size > 0
                and AttentionGCUBackend.supports_head_size(head_size)
                and AttentionGCUBackend.supports_dtype(dtype)
            ):
                return AttentionBackendEnum.FLASH_ATTN
            return AttentionBackendEnum.TORCH_SDPA

        if cls.vendor_name == "amd":
            # Do not let the capability probe below pick FLASH_ATTN: on ROCm
            # that backend is Composable Kernel's FMHA, which is built for CDNA
            # and segfaults on RDNA (observed on gfx1100 inside
            # ck_tile::FmhaFwdKernel via mha_varlen_fwd while profiling a
            # Qwen3.6 vision encoder). vLLM's own ROCm platform already splits
            # the architectures -- Composable Kernel on CDNA, Triton flash
            # attention on gfx11xx/gfx12xx -- so defer to it and inherit any
            # upstream fix.
            try:
                from vllm.platforms.rocm import RocmPlatform
            except ImportError:
                logger.warning(
                    "[vllm_fl] RocmPlatform unavailable; defaulting AMD ViT "
                    "attn backend to TORCH_SDPA."
                )
                return AttentionBackendEnum.TORCH_SDPA
            return RocmPlatform.get_vit_attn_backend(head_size, dtype, backend)

        # Try FlashAttention first
        if (cc := cls.get_device_capability()) and cc.major >= 8:
            try:
                backend_class = AttentionBackendEnum.FLASH_ATTN.get_class()
                if backend_class.supports_head_size(
                    head_size
                ) and backend_class.supports_dtype(dtype):
                    return AttentionBackendEnum.FLASH_ATTN
            except ImportError:
                pass

        return AttentionBackendEnum.TORCH_SDPA

    @classmethod
    def get_punica_wrapper(cls) -> str:
        # TODO(lms): support fl PunicaWrapper
        return "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        if cls.dist_backend == "flagcx":
            if cls.vendor_name == "metax" and _metax_uses_v2_runner():
                return "vllm_fl.distributed.metax_communicator.MetaxCommunicatorFL"
            if cls.device_type == "cuda" and cls.vendor_name == "iluvatar":
                return (
                    "vllm_fl.dispatch.backends.vendor.iluvatar.communicator."
                    "IluvatarCommunicatorFL"
                )
            if cls.vendor_name == "amd":
                return "vllm_fl.distributed.cuda_flagcx_communicator.CudaFlagcxCommunicatorFL"
            logger.info("Using CommunicatorFL for communication.")
            return "vllm_fl.distributed.communicator.CommunicatorFL"  # noqa
        elif cls.vendor_name == "evas":
            logger.info("Using CommunicatorFL for EVAS communication.")
            return "vllm_fl.distributed.communicator.CommunicatorFL"  # noqa
        else:
            logger.info("Using CudaCommunicator for communication.")
            return "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator"  # noqa

    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:
        if cls.device_type == "musa":
            return "vllm_fl.dispatch.backends.vendor.musa.graph.MUSAGraphWrapper"
        if getattr(cls, "vendor_name", None) == "evas":
            return "vllm_fl.dispatch.backends.vendor.evas.graph.LPUGraphWrapper"
        if getattr(cls, "vendor_name", None) == "metax":
            return "vllm_fl.compilation.graph.make_metax_graph_wrapper"
        if getattr(cls, "vendor_name", None) == "amd":
            from vllm.config import get_current_vllm_config_or_none

            config = get_current_vllm_config_or_none()
            if config is not None and config.use_v2_model_runner:
                # V2's graph profiler manages the upstream wrapper registry.
                return "vllm.compilation.cuda_graph.CUDAGraphWrapper"
        return "vllm_fl.compilation.graph.GraphWrapper"

    @classmethod
    def get_compile_backend(cls) -> str:
        if cls.device_type in ("npu", "musa"):
            # Trace and split through Dynamo, then capture the FX modules with
            # the platform graph wrapper. MUSA Inductor code generation can take
            # hours for a single range before native graph capture starts.
            return "eager"
        return super().get_compile_backend()

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        return cls.vendor_name in [
            "nvidia",
            "ascend",
            "metax",
            "hygon",
            "mthreads",
            "iluvatar",
            "thead",
            "gcu",
            "enflame",
            "kunlunxin",
            "amd",
            "sunrise",
            "tsingmicro",
            "evas",
        ]

    @classmethod
    def insert_blocks_to_device(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from src_cache to dst_cache device ."""
        _src_cache = src_cache[:, src_block_indices]
        dst_cache[:, dst_block_indices] = _src_cache.to(dst_cache.device)

    @classmethod
    def swap_out_blocks_to_host(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from device to host (CPU)."""
        _src_cache = src_cache[:, src_block_indices]
        dst_cache[:, dst_block_indices] = _src_cache.cpu()

    @classmethod
    def _align_hybrid_block_size(cls, vllm_config, backend_cls) -> None:
        if cls.vendor_name == "ascend":
            from vllm_fl.kv_cache.ascend.hybrid import (
                align_hybrid_block_size,
                uses_dense_hybrid_cache,
            )

            if uses_dense_hybrid_cache(vllm_config.model_config):
                align_hybrid_block_size(vllm_config)
                return
        super()._align_hybrid_block_size(vllm_config, backend_cls)

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    ### NOTE(lms): will effect compile result
    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True

    @classmethod
    def use_custom_allreduce(cls) -> bool:
        # AMD (ROCm) uses RCCL and EVAS uses the zccl/flashevo backend for
        # collectives; vLLM's custom all-reduce assumes NVIDIA NVLink topology
        # and is not supported on these platforms.
        return (
            cls.vendor_name not in ("hygon", "amd", "evas")
            and cls.dist_backend != "flagcx"
        )

    @classmethod
    def pre_register_and_update(cls, parser=None) -> None:
        if cls.device_name == "npu":
            # Upstream breakable graph wrappers are CUDA-specific. Ascend uses
            # vLLM's piecewise GraphWrapper path until those wrappers are made
            # accelerator-agnostic.
            if os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH") not in (None, "0"):
                logger.warning_once(
                    "Ascend ignores VLLM_USE_BREAKABLE_CUDAGRAPH=%s because "
                    "the breakable graph wrapper still requires CUDA; forcing 0.",
                    os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"],
                )
            os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "0"
            importlib.import_module("vllm_fl.dispatch.backends.vendor.ascend")
        if cls.vendor_name == "iluvatar":
            # Patches are applied at module import time in iluvatar.py.
            # Also call chained-or patch here explicitly from the main process,
            # so the vllm source file is rewritten before Worker subprocesses start.
            from vllm_fl.dispatch.backends.vendor.iluvatar.iluvatar import (
                patch_triton_chained_or_for_iluvatar,
            )

            patch_triton_chained_or_for_iluvatar()
            from vllm_fl.dispatch.backends.vendor.iluvatar.moe_router import (
                patch_moe_router,
            )

            patch_moe_router()

        if cls.vendor_name == "amd":
            cls._disable_rocm_native_kernels()

    @classmethod
    def _disable_rocm_native_kernels(cls) -> None:
        """Turn off ROCm paths that need kernels an empty build does not ship.

        Reporting ``is_rocm()`` lets vLLM apply its ROCm handling, but some of
        those paths call into the native ``vllm._rocm_C`` extension, which an
        empty install (``VLLM_TARGET_DEVICE=empty``) does not provide. Skinny
        GEMM is the one reached by an ordinary dense model: vLLM defaults
        ``VLLM_ROCM_USE_SKINNY_GEMM`` to True and then calls
        ``ops.wvSplitK``/``ops.LLMM1``. Without the extension those raise
        ``AttributeError``, so default them off here and let the operator keep
        an explicit override.
        """
        import importlib.util

        if importlib.util.find_spec("vllm._rocm_C") is not None:
            return

        if os.environ.get("VLLM_ROCM_USE_SKINNY_GEMM") is None:
            os.environ["VLLM_ROCM_USE_SKINNY_GEMM"] = "0"
            logger.info_once(
                "AMD: disabling VLLM_ROCM_USE_SKINNY_GEMM because the native "
                "vllm._rocm_C extension is not present in this empty build; "
                "dense GEMMs use the Torch path. Set the variable explicitly "
                "to override."
            )

    @classmethod
    def supports_fp8(cls) -> bool:
        if cls.vendor_name == "nvidia":
            return cls.has_device_capability(89)
        return False

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        if cls.device_type == "cuda" and cls.vendor_name == "iluvatar":
            # Iluvatar is CUDA-compatible but has no NVML library.
            # Return a synthetic UUID based on device index.
            return f"ILUVATAR-{device_id}"
        if cls.device_type == "cuda":
            import pynvml

            pynvml.nvmlInit()
            physical_device_id = cls.visible_device_id_to_physical_device_id(device_id)
            handle = pynvml.nvmlDeviceGetHandleByIndex(physical_device_id)
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            pynvml.nvmlShutdown()
            return uuid
        elif cls.device_type == "npu":
            if os.getenv("ASCEND_RT_VISIBLE_DEVICES") is not None:
                npu_visible_devices = os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")
                return "NPU-" + npu_visible_devices[device_id]
            return f"NPU-{device_id}"
        else:
            return f"{cls.device_type}-{device_id}"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return cls.torch_device_fn.get_device_properties(device_id).total_memory

    @classmethod
    def use_custom_op_collectives(cls) -> bool:
        # Retain the registered collective routes for TXDA and native MCCL.
        # FlagCX's ctypes calls must stay behind vLLM's opaque collective op
        # when Dynamo traces a MetaX model. Keep the normal MCCL route intact.
        return (
            cls.device_type == "txda"
            or cls.vendor_name in ("nvidia", "thead", "iluvatar", "enflame")
            or (cls.device_type == "musa" and cls.dist_backend == "mccl")
            or (cls.vendor_name in ("amd", "metax") and cls.dist_backend == "flagcx")
        )

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        return cls.torch_device_fn.get_device_properties(
            device_id
        ).multi_processor_count

    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        # TODO(yxa): For NPU/Ascend devices, return None (no capability version like CUDA)
        if cls.device_type == "npu":
            return None
        if cls.device_type == "musa":
            major, minor = torch.musa.get_device_capability(device_id)
            return DeviceCapability(major=major, minor=minor)
        # TODO: For PTPU/Sunrise devices, return None
        if cls.device_type == "ptpu":
            return None
        # Non-CUDA devices (e.g. txda/tsingmicro) have no CUDA-style capability
        if cls.device_type == "txda":
            return None
        if cls.device_type == "gcu":
            gcu = getattr(torch, "gcu", None)
            if gcu is None:
                return None
            major, minor = gcu.get_device_capability(device_id)
            return DeviceCapability(major=major, minor=minor)
        major, minor = cls.torch_device_fn.get_device_capability(device_id)
        return DeviceCapability(major=major, minor=minor)

    @classmethod
    def check_runner_kv_caches_multi_layer(cls) -> None:
        """The FL V1 runner follows the target CUDA runner's KV-cache layout."""
        return None

    @classmethod
    def support_deep_gemm(cls) -> bool:
        """Currently, only Hopper and Blackwell GPUs are supported."""
        if cls.device_type == "cuda" and cls.vendor_name == "nvidia":
            return (
                cls.is_device_capability(90)
                or cls.is_device_capability_family(100)
                or cls.is_device_capability_family(120)
            )
        return False

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config: "VllmConfig"):
        """Match CUDA's IR-op defaults without hardcoding CUDA APIs.

        The ``using_inductor`` rule mirrors ``CudaPlatform`` on the vLLM this
        plugin targets, 0.32: native while codegen is active, otherwise
        ``vllm_c`` where available.

        Empty-mode installs (``VLLM_TARGET_DEVICE=empty``, used by every
        non-CUDA backend) register ``native`` only, while vLLM asserts that
        every requested provider is a registered implementation. Ask the IR-op
        registry directly rather than assuming ``vllm_c`` is present: an
        importable ``vllm._C`` is not sufficient, since a ROCm base image can
        provide the module while the empty reinstall leaves the IR ops with
        ``native`` alone.
        """
        from vllm.config.compilation import CompilationMode
        from vllm.config.kernel import IrOpPriorityConfig

        if cls.device_type == "ptpu" or cls.vendor_name == "kunlunxin":
            # The PTPU and P800 empty wheels have no vllm_c IR providers.
            return IrOpPriorityConfig.with_default(["native"])

        cc = vllm_config.compilation_config
        using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
        if cls.vendor_name == "metax":
            from dataclasses import fields

            from vllm.ir import ops as ir_ops  # noqa: F401 - populate IR registry
            from vllm.ir.op import IrOp

            preferred = ["native"] if using_inductor else ["vllm_c", "native"]
            # An empty wheel's _C schemas do not register IR implementations.
            # Filter each op separately, including defaults such as sparse GELU.
            return IrOpPriorityConfig(
                **{
                    field.name: [
                        provider
                        for provider in preferred
                        if provider in IrOp.registry[field.name].impls
                    ]
                    for field in fields(IrOpPriorityConfig)
                }
            )

        default = ["native"]
        # GCU and NPU wheels register native IR implementations without vllm_c.
        if not using_inductor and cls.device_type not in {"gcu", "npu"}:
            has_vllm_c = (
                cls._vllm_c_is_registered_provider()
                if cls.vendor_name == "amd"
                else _vllm_c_available()
            )
            if has_vllm_c:
                default = ["vllm_c", "native"]
        return IrOpPriorityConfig.with_default(
            default,
            rms_norm=default,
            fused_add_rms_norm=default,
        )

    @staticmethod
    def _vllm_c_is_registered_provider() -> bool:
        """Return True when every IR op has a ``vllm_c`` implementation.

        vLLM asserts that each provider named in ``ir_op_priority`` is a
        registered implementation, so the question is not whether ``vllm._C``
        imports but whether the IR ops actually gained a ``vllm_c`` entry. The
        two diverge on a ROCm base image reinstalled in empty mode: the module
        is importable while the ops are registered as ``native`` only, and
        requesting ``vllm_c`` then aborts worker startup with
        ``AssertionError: All providers in priority must be registered
        implementations.``

        Every field of ``IrOpPriorityConfig`` is checked, because
        ``with_default`` applies the default list to all of them -- including
        ops such as ``gelu_and_mul_sparse`` that this platform does not name
        explicitly. Enumerating the config's fields keeps that in step if
        upstream adds more.
        """
        try:
            from dataclasses import fields

            from vllm.config.kernel import IrOpPriorityConfig
            from vllm.ir import op as ir_op, ops as ir_ops
        except ImportError:
            return False

        try:
            op_names = [f.name for f in fields(IrOpPriorityConfig)]
        except TypeError:
            return False
        if not op_names:
            return False

        for name in op_names:
            candidate = getattr(ir_ops, name, None)
            if not isinstance(candidate, ir_op.IrOp):
                # An op the registry does not expose cannot carry vllm_c.
                return False
            try:
                if "vllm_c" not in candidate.impls:
                    return False
            except Exception:
                return False
        return True

    @classmethod
    def is_arch_support_pdl(cls) -> bool:
        if cls.vendor_name != "nvidia":
            return False
        try:
            device = cls.torch_device_fn.current_device()
            major, _ = cls.torch_device_fn.get_device_capability(device)
        except Exception:
            return False
        return major >= 9

    @classmethod
    def is_fully_connected(cls, physical_device_ids: list[int]) -> bool:
        try:
            import pynvml

            pynvml.nvmlInit()
            """
            query if the set of gpus are fully connected by nvlink (1 hop)
            """
            handles = [
                pynvml.nvmlDeviceGetHandleByIndex(i) for i in physical_device_ids
            ]
            for i, handle in enumerate(handles):
                for j, peer_handle in enumerate(handles):
                    if i < j:
                        try:
                            p2p_status = pynvml.nvmlDeviceGetP2PStatus(
                                handle,
                                peer_handle,
                                pynvml.NVML_P2P_CAPS_INDEX_NVLINK,
                            )
                            if p2p_status != pynvml.NVML_P2P_STATUS_OK:
                                return False
                        except pynvml.NVMLError:
                            logger.exception(
                                "NVLink detection failed. This is normal if"
                                " your machine has no NVLink equipped."
                            )
                            return False
            return True
        except:
            return False

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        """Set RNG seed across all devices for the current platform."""
        # torch_ptpu.ptpu doesn't have manual_seed_all, implement it manually
        if hasattr(cls.torch_device_fn, "manual_seed_all"):
            cls.torch_device_fn.manual_seed_all(seed)
        else:
            # Fallback for devices without manual_seed_all (e.g., ptpu)
            torch.manual_seed(seed)
            if hasattr(cls.torch_device_fn, "device_count") and hasattr(
                cls.torch_device_fn, "_get_or_create_default_generator"
            ):
                # Set seed for each device's default generator
                for device_id in range(cls.torch_device_fn.device_count()):
                    generator = cls.torch_device_fn._get_or_create_default_generator(
                        device_id
                    )
                    generator.manual_seed(seed)

    @classmethod
    def is_integrated_gpu(cls, device_id: int = 0) -> bool:
        """Returns whether the GPU is an integrated (UMA) device."""
        return False
