# Copyright (c) 2025 BAAI. All rights reserved.

import importlib
import logging
import os
import sys
from threading import Lock


def _patch_flag_gems_triton_import_compat():
    """Allow newer FlagGems to load with the Kunlunxin Triton runtime.

    FlagGems 5.4 registers ``_dirichlet_grad`` at import time and asks Triton
    to resolve ``tl.map_elementwise`` while computing the JIT cache key.  The
    Kunlunxin Triton runtime does not expose that builtin.  vLLM does not use
    this operator and the Kunlunxin dispatch config blacklists it, so provide
    only an import-time sentinel.  If it is ever invoked, fail explicitly
    instead of silently producing an incorrect result.
    """
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return
    if not hasattr(tl, "map_elementwise"):

        def _unsupported_map_elementwise(*args, **kwargs):
            raise NotImplementedError(
                "triton.language.map_elementwise is unavailable on Kunlunxin; "
                "the FlagGems _dirichlet_grad operator must remain blacklisted"
            )

        _unsupported_map_elementwise.__name__ = "map_elementwise"
        _unsupported_map_elementwise.__module__ = "triton.language"
        _unsupported_map_elementwise.__triton_builtin__ = True
        tl.map_elementwise = _unsupported_map_elementwise

    try:
        importlib.import_module("triton.knobs")
    except ModuleNotFoundError as exc:
        if exc.name != "triton.knobs":
            raise
        import types

        knobs = types.ModuleType("triton.knobs")
        knobs.autotuning = types.SimpleNamespace(adjust_block_size=True)
        sys.modules[knobs.__name__] = knobs
        triton.knobs = knobs


_patch_flag_gems_triton_import_compat()

# torch.float4_e2m1fn_x2 exists only in CUDA builds of PyTorch 2.7+.
# vllm.ir.tolerances references it at module level, so we inject a sentinel
# before any vllm.ir import can happen.
if "torch" in sys.modules:
    _torch = sys.modules["torch"]
    if not hasattr(_torch, "float4_e2m1fn_x2"):
        _torch.float4_e2m1fn_x2 = _torch.uint8
else:
    import torch as _torch

    if not hasattr(_torch, "float4_e2m1fn_x2"):
        _torch.float4_e2m1fn_x2 = _torch.uint8
del _torch

from . import version as version  # PyTorch-style: vllm_fl.version.git_version
from vllm_fl.utils import get_op_config as _get_op_config

logger = logging.getLogger(__name__)


def _arm_cpu_platform() -> str | None:
    """Return vLLM's CPU platform on AArch64 hosts, if available."""
    import platform

    if platform.machine().lower() not in {"aarch64", "arm64"}:
        return None
    from vllm.platforms import cpu_platform_plugin

    return cpu_platform_plugin()


def __getattr__(name):
    if name == "distributed":
        import importlib

        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _register_flagcx_connector():
    from vllm.distributed.kv_transfer.kv_connector.factory import (
        KVConnectorFactory,
    )

    for _alias in ("FlagCXConnector", "FlagcxConnector"):
        if _alias not in KVConnectorFactory._registry:
            KVConnectorFactory.register_connector(
                _alias,
                "vllm_fl.distributed.kv_transfer.flagcx_connector",
                "FlagCXConnector",
            )


def _patch_flash_attn_import():
    """Stub vllm.vllm_flash_attn if CUDA flash attention C extensions are missing."""
    import sys

    if "vllm.vllm_flash_attn" in sys.modules:
        return
    try:
        import vllm.vllm_flash_attn  # noqa: F401
    except ImportError:
        import types

        # ``vllm_flash_attn.__init__`` imports ``flash_attn_interface`` before
        # checking whether the CUDA FA extensions are available.  When that
        # final check raises, Python removes the parent package but leaves the
        # successfully imported interface module cached.  Reusing that orphan
        # later makes its missing relative C extension look like a circular
        # import and emits one error per model layer.  Drop the failed probe's
        # child before installing the non-CUDA fallback package.
        sys.modules.pop("vllm.vllm_flash_attn.flash_attn_interface", None)
        stub = types.ModuleType("vllm.vllm_flash_attn")
        stub.FA2_AVAILABLE = False
        stub.FA3_AVAILABLE = False
        stub.fa_version_unsupported_reason = lambda *a, **kw: (
            "flash_attn C extensions not available"
        )
        stub.flash_attn_varlen_func = None
        stub.compile_flash_attn_varlen_func_from_specs = None
        stub.get_scheduler_metadata = None
        stub.is_fa_version_supported = lambda *a, **kw: False
        sys.modules["vllm.vllm_flash_attn"] = stub


def _is_metax_backend() -> bool:
    """True when this process runs on the MetaX (maca) backend."""
    from vllm_fl.ops._C_ops_registry import _is_metax_backend as _impl

    return _impl()


def _patch_custom_ops():
    """Register fallback schemas when neither vLLM extension ABI is present."""
    # Load MetaX's native ops before filling gaps in the 0.32 empty wheel.
    # Probing vllm._C on top of mcoplib can duplicate native registrations.
    if _is_metax_backend():
        from vllm_fl.ops._C_ops_registry import register_op_schemas

        register_op_schemas()
        logger.debug(
            "[vllm_fl] MetaX backend owns torch.ops._C; skipping vllm._C import"
        )
        return
    for module_name in ("vllm._C", "vllm._C_stable_libtorch"):
        try:
            importlib.import_module(module_name)
            return
        except (ImportError, OSError):
            continue

    try:
        import vllm_fl._C  # noqa: F401
    except (ImportError, OSError) as e:
        logger.debug("Failed to import vllm_fl._C: %s", e)

    from vllm_fl.ops._C_ops_registry import register_op_schemas

    register_op_schemas()


def _init_vendor_device():
    """Apply compatibility hooks that must run before vLLM model imports."""
    if os.environ.get("GEMS_VENDOR", "").lower() == "sunrise":
        from vllm_fl.patches.sunrise_compiler import (
            install_sunrise_libdevice_compat,
        )

        install_sunrise_libdevice_compat()
    _install_metax_compat()

    from vllm_fl.utils import DeviceInfo

    vendor_name = DeviceInfo().vendor_name
    if vendor_name == "sunrise":
        from vllm_fl.patches.sunrise_compiler import (
            install_sunrise_libdevice_compat,
        )

        install_sunrise_libdevice_compat()
    elif vendor_name == "mthreads":
        # The parent process also calls accelerator cleanup when engine startup
        # fails before workers initialize their model/kernel compatibility hooks.
        from vllm_fl.dispatch.backends.vendor.musa.patch import (
            patch_accelerator_missing_attrs,
        )

        if not patch_accelerator_missing_attrs():
            raise RuntimeError("Failed to initialize MUSA accelerator allocator APIs")
    elif vendor_name == "kunlunxin":
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches.patch_fla_utils import (
            _patch_xpu_get_device,
        )

        _patch_xpu_get_device()
    elif vendor_name == "hygon":
        from vllm_fl.dispatch.backends.vendor.hygon.patch import (
            apply_hygon_patches,
        )

        apply_hygon_patches()

    if vendor_name == "amd":
        # vLLM's bundled triton_kernels import AMD architecture predicates that
        # FlagTree's target_info does not define. Without them every path that
        # touches those kernels fails to import, which takes out MoE models
        # while dense ones still serve. Must precede the model layer imports.
        from vllm_fl.patches.flagtree_target_info import (
            apply_flagtree_target_info,
        )

        apply_flagtree_target_info()


def _install_metax_compat():
    """Apply the MetaX vLLM 0.28 compatibility shims before any kernel runs.

    These shims used to be installed as ``.pth`` hooks in ``site-packages`` so
    that they ran at interpreter start-up. Every one of them either arms a
    ``sys.meta_path`` hook for a lazily imported module or rebinds a module
    that is already imported, so the plugin entry point runs early enough and
    a plain ``pip install`` is sufficient.
    """
    try:
        from vllm_fl.dispatch.backends.vendor.metax.shims import install, metax_active

        if metax_active():
            install()
    except Exception as exc:  # pragma: no cover - never block registration
        logger.warning("[vllm_fl] MetaX compatibility shims not installed: %s", exc)


_kunlunxin_fla_alias_lock = Lock()


def _install_kunlunxin_fla_alias() -> None:
    # Importing the alias can re-enter platform registration.
    if not _kunlunxin_fla_alias_lock.acquire(blocking=False):
        return
    try:
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches.patch_fla_utils import (
            _fix_platform_vars,
        )
        from vllm_fl.patches.fla_module_relocation import install

        install()
        _fix_platform_vars()
    except Exception as exc:
        logger.debug("Kunlunxin FLA module alias unavailable: %s", exc)
    finally:
        _kunlunxin_fla_alias_lock.release()


def register():
    """Register the FL platform."""
    _init_vendor_device()

    # PlatformFL is accelerator-shaped. For the standard FlagGems ARM target,
    # preserve vLLM's stock CPU platform and install kernels in register_model().
    arm_cpu_platform = _arm_cpu_platform()
    if arm_cpu_platform is not None:
        logger.info("[vllm_fl] ARM64 CPU target -> vLLM CPU platform")
        return arm_cpu_platform

    from vllm_fl.utils import DeviceInfo

    vendor_name = DeviceInfo().vendor_name
    if vendor_name == "kunlunxin":
        # vLLM's padding-aware route calls the CUDA-only _moe_C op.
        os.environ["VLLM_MOE_SKIP_PADDING"] = "0"

    if vendor_name != "nvidia":
        # Other accelerators still use EMPTY wheels. NVIDIA uses upstream's
        # native CUDA extensions and must not replace failed imports with stubs.
        _patch_custom_ops()
        _patch_flash_attn_import()

    # Note: FlagCX connector registration is deferred to register_model()
    # to avoid circular imports during VllmConfig.__post_init__ in spawned
    # subprocesses.

    multiproc_method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD")
    if multiproc_method is None:
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    _get_op_config()

    if vendor_name == "kunlunxin":
        _install_kunlunxin_fla_alias()

    if vendor_name == "tsingmicro":
        # Only TXDA still requires the legacy runner. MUSA, Ascend, Enflame and
        # GCU preserve upstream runner selection: MUSA runs the upstream V2
        # runner through the torch.cuda -> torch.musa shim (see
        # docs/usage/musa.md), and Enflame/GCU were adapted to V2 in their own
        # 0.32 changes.
        os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    if vendor_name == "nvidia":
        return "vllm_fl.nvidia_platform.NvidiaPlatformFL"

    return "vllm_fl.platform.PlatformFL"


def register_quant_linear():
    from vllm.platforms import current_platform

    # vllm.model_executor.kernels.linear triggers cutlass_scaled_mm_supports_fp8
    # at module level, which requires torch.ops._C — not available on these
    # platforms.
    if current_platform.device_type in {"musa", "gcu", "ptpu"}:
        return
    from vllm_fl.quantization.quant_linear import add_oot_quant_kernel

    add_oot_quant_kernel()


def register_router():
    from vllm.platforms import current_platform

    # fused_moe import chain triggers cutlass_scaled_mm_supports_fp8 on MUSA
    if current_platform.device_type == "musa":
        return
    from vllm_fl.utils import is_oot_enabled

    if not is_oot_enabled():
        return
    from vllm_fl.ops.fused_moe.router import replace_router_with_fl

    replace_router_with_fl()


def _register_gdn_packed_decode_patch() -> bool:
    """Install the packed GDN fix when this vLLM build provides it.

    Vendor images may omit vLLM's FLA package or route GDN through a different
    implementation. Keep the compatibility hook capability-based: any build
    carrying the vulnerable kernel is patched, while builds without the
    required module or symbol remain untouched.
    """
    try:
        patch_module = importlib.import_module("vllm_fl.patches.gdn_packed_decode")
        patch_fn = patch_module.patch_vllm_packed_gdn_beta
    except (ImportError, AttributeError) as exc:
        logger.debug("Packed GDN decode patch is unavailable: %s", exc)
        return False

    return patch_fn()


def register_model():
    """Register FL runtime extensions after vLLM model discovery."""

    from vllm.platforms import current_platform

    if current_platform.device_type == "cpu" and _arm_cpu_platform() is not None:
        from vllm_fl.patches.arm_cpu_gdn import (
            apply_arm_cpu_gdn_state_indices_patch,
        )

        apply_arm_cpu_gdn_state_indices_patch()

        # FlagGems owns the generic Triton operator. This plugin owns vLLM's
        # checkpoint metadata and kernel-lifecycle integration.
        try:
            import flag_gems
        except ModuleNotFoundError as error:
            if error.name != "flag_gems":
                raise
            logger.warning(
                "[vllm_fl] FlagGems is not installed; ARM packed W4A8 "
                "integration is disabled and other vLLM paths are unchanged"
            )
            return
        if flag_gems.vendor_name != "arm":
            logger.warning(
                "[vllm_fl] FlagGems selected vendor %r, not 'arm'; ARM CPU "
                "runtime integration was not installed",
                flag_gems.vendor_name,
            )
            return

        from vllm_fl.quantization.arm_cpu_w4a8 import (
            install_arm_cpu_packed_w4a8,
        )

        install_arm_cpu_packed_w4a8()
        return

    _register_flagcx_connector()

    # Register OOT quant kernels so kernel selection can find them
    register_quant_linear()
    register_router()

    from vllm_fl.utils import DeviceInfo

    vendor_name = DeviceInfo().vendor_name
    if vendor_name == "hygon":
        # DeepSeek-V3.2 prerequisite patches for the HCU empty build: DSA
        # indexer, MLA cache/query ops, and the sparse MLA prefill kernel.
        # Install each independently so one missing optional dependency cannot
        # disable the others or pin the platform; failures stay retryable.
        for patch_module, patch_fn in (
            (
                "vllm_fl.dispatch.backends.vendor.hygon.patches.dsa_indexer",
                "install_dsa_indexer_patches",
            ),
            (
                "vllm_fl.dispatch.backends.vendor.hygon.patches.mla_cache_ops",
                "register_mla_cache_ops",
            ),
            (
                "vllm_fl.dispatch.backends.vendor.hygon.patches.sparse_mla",
                "install_sparse_mla_patches",
            ),
        ):
            try:
                module = importlib.import_module(patch_module)
                getattr(module, patch_fn)()
            except Exception as exc:
                logger.warning(
                    "[vllm_fl] Hygon patch %s not installed: %s",
                    patch_fn,
                    exc,
                )

    if vendor_name == "iluvatar":
        from vllm_fl.dispatch.backends.vendor.iluvatar.shutdown import (
            install_worker_cleanup,
        )

        install_worker_cleanup()

    if vendor_name != "nvidia":
        # NVIDIA's native vLLM 0.32 already preserves packed GDN beta precision.
        _register_gdn_packed_decode_patch()

    if vendor_name == "nvidia":
        from vllm_fl.patches.minicpmo_audio import patch_minicpmo_audio_budget

        # General plugins run before encoder budgets are built in the engine
        # frontend and spawned workers, for both upstream model runners.
        patch_minicpmo_audio_budget()

    if vendor_name == "ascend":
        # Import registers the ModelSlim quantization config before model
        # configuration resolution in worker processes.
        from vllm.model_executor.models import ModelRegistry

        from vllm_fl.quantization import modelslim_w8a8  # noqa: F401

        # Reuse vLLM's DeepSeek-V4 model and loader with an Ascend-only
        # attention/cache adapter for the torch_npu empty build.
        ModelRegistry.register_model(
            "DeepseekV4ForCausalLM",
            "vllm_fl.models.deepseek_v4:DeepseekV4ForCausalLM",
        )
        ModelRegistry.register_model(
            "GlmMoeDsaForCausalLM",
            "vllm_fl.models.glm_moe_dsa:GlmMoeDsaForCausalLM",
        )

    if vendor_name == "evas":
        from vllm_fl.dispatch.backends.vendor.evas.patches import apply_evas_patches

        apply_evas_patches()
