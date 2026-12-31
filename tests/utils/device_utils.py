# Copyright (c) 2025 BAAI. All rights reserved.

"""
Backend-agnostic device utilities for tests.

Provides a unified interface for device detection, selection, and test skipping
across multiple chip backends (NVIDIA CUDA, Huawei Ascend, Tianshu, etc.).

The backend can be explicitly set via the FL_BACKEND environment variable,
or auto-detected from available hardware.
"""

import os
from importlib.util import find_spec

import pytest
import torch

_BACKEND = os.environ.get("FL_BACKEND", "").lower()

_PLATFORM_VISIBLE_DEVICE_ENV: dict[str, str] = {
    "cuda": "CUDA_VISIBLE_DEVICES",
    "nvidia": "CUDA_VISIBLE_DEVICES",
    "iluvatar": "CUDA_VISIBLE_DEVICES",
    "hygon": "CUDA_VISIBLE_DEVICES",
    "kunlunxin": "CUDA_VISIBLE_DEVICES",
    "thead": "CUDA_VISIBLE_DEVICES",
    "metax": "MACA_VISIBLE_DEVICES",
    "ascend": "ASCEND_RT_VISIBLE_DEVICES",
    "enflame": "TOPS_VISIBLE_DEVICES",
    "musa": "MTHREADS_VISIBLE_DEVICES",
    "sunrise": "TANG_VISIBLE_DEVICES",
    "evas": "EV_SET_DEVICES",
}


def get_visible_device_env_var() -> str:
    """Return the device-visibility variable for the active test platform."""
    platform = os.environ.get("FL_TEST_PLATFORM", "").lower()
    if platform in _PLATFORM_VISIBLE_DEVICE_ENV:
        return _PLATFORM_VISIBLE_DEVICE_ENV[platform]
    backend = get_backend()
    if backend in ("ascend", "sunrise"):
        return _PLATFORM_VISIBLE_DEVICE_ENV[backend]
    return "CUDA_VISIBLE_DEVICES"


def _evas_runtime():
    """Return the LPU runtime; importing torch_lpu attaches ``torch.lpu``."""
    try:
        import torch_lpu  # noqa: F401 -- the import is what attaches torch.lpu
    except (ImportError, OSError):
        return None
    return getattr(torch, "lpu", None)


def _txda_runtime():
    """Return the optional TXDA runtime, including its PrivateUse1 registration."""
    try:
        import torch_txda  # noqa: F401
    except ImportError:
        return None
    return getattr(torch, "txda", None)


def _is_metax_backend() -> bool:
    """Detect the MetaX (MACA) runtime.

    MACA ships a CUDA-shaped torch fork, so ``torch.cuda.is_available()`` is
    True there and a plain CUDA probe would report "nvidia". That makes
    NVIDIA-only baseline tests run on MetaX; detect the vendor from the torch
    build instead. Probing the environment here (``GEMS_VENDOR``) would also
    match inside the MetaX CI container, where the torch-independent CPU tests
    load this module with a fake torch.
    """
    version = str(getattr(torch, "__version__", "")).lower()
    return "metax" in version or "maca" in version


def _gcu_runtime():
    """Load an installed GCU SDK without hiding driver/import failures."""
    if find_spec("torch_gcu") is None:
        return None
    import torch_gcu  # noqa: F401

    return torch.gcu


def _get_sunrise_runtime():
    """Load the vendor extension before selecting a PTPU device."""
    runtime = getattr(torch, "ptpu", None)
    if runtime is None:
        try:
            import torch_ptpu  # noqa: F401
        except ImportError:
            return None
        runtime = getattr(torch, "ptpu", None)
    return runtime


def get_backend() -> str:
    """Detect current backend from env or hardware.

    Priority:
        1. FL_BACKEND environment variable (set by CI workflow)
        2. Auto-detect from available hardware
    """
    if _BACKEND in ("enflame", "gcu"):
        runtime = _gcu_runtime()
        return "enflame" if runtime is not None and runtime.is_available() else "cpu"
    if _BACKEND:
        return {"txda": "tsingmicro", "iluvatar": "tianshu"}.get(_BACKEND, _BACKEND)
    evas = _evas_runtime()
    if evas is not None and evas.is_available():
        return "evas"
    if _is_metax_backend():
        return "metax"
    # Check TXDA before CUDA: transfer_to_txda may expose CUDA-style aliases.
    txda = _txda_runtime()
    if txda is not None and txda.is_available():
        return "tsingmicro"
    # TorchGCU exposes CUDA-compatible aliases. Identify its native runtime
    # first so NVIDIA-only tests cannot run on GCU through those aliases.
    runtime = _gcu_runtime()
    if runtime is not None and runtime.is_available():
        return "enflame"
    if torch.cuda.is_available():
        # CUDA API aliases remain distinct hardware test backends.
        vendor = os.environ.get("GEMS_VENDOR", "").lower()
        return {
            "hygon": "hygon",
            "iluvatar": "tianshu",
            "kunlunxin": "kunlunxin",
            "tianshu": "tianshu",
            "thead": "thead",
            "mthreads": "musa",
        }.get(vendor, "nvidia")
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            return "ascend"
    except ImportError:
        pass  # torch_npu not installed; ascend backend not available
    try:
        import torch_musa  # noqa: F401

        if torch.musa.is_available():
            return "musa"
    except ImportError:
        pass  # torch_musa not installed; musa backend not available
    sunrise = _get_sunrise_runtime()
    if sunrise is not None and sunrise.is_available():
        return "sunrise"
    return "cpu"


def is_accelerator_available() -> bool:
    """Check if any accelerator (GPU/NPU) is available."""
    backend = get_backend()
    if backend == "hygon":
        return torch.cuda.is_available()
    if backend == "tsingmicro":
        txda = _txda_runtime()
        return txda is not None and txda.is_available()
    if backend == "sunrise":
        sunrise = _get_sunrise_runtime()
        return sunrise is not None and sunrise.is_available()
    if backend == "evas":
        lpu = _evas_runtime()
        return lpu is not None and lpu.is_available()
    return backend not in ("cpu", "")


def get_device(index: int = 0) -> torch.device:
    """Get torch device for current backend."""
    backend = get_backend()
    if backend in ("nvidia", "hygon", "kunlunxin", "tianshu", "metax", "thead"):
        return torch.device(f"cuda:{index}")
    elif backend == "ascend":
        return torch.device(f"npu:{index}")
    elif backend == "musa":
        import torch_musa  # noqa: F401

        return torch.device(f"musa:{index}")
    elif backend == "tsingmicro":
        _txda_runtime()
        return torch.device(f"txda:{index}")
    elif backend == "enflame":
        return torch.device(f"gcu:{index}")
    elif backend == "sunrise":
        if _get_sunrise_runtime() is None:
            raise RuntimeError("Sunrise selected but torch_ptpu/PTPU is unavailable")
        return torch.device(f"ptpu:{index}")
    elif backend == "evas":
        return torch.device(f"lpu:{index}")
    return torch.device("cpu")


def get_device_count() -> int:
    """Get the number of available accelerators."""
    if os.environ.get("FL_TEST_PLATFORM", "").lower() == "musa":
        try:
            import torch_musa  # noqa: F401

            if getattr(torch, "musa", None) and torch.musa.is_available():
                return torch.musa.device_count()
        except ImportError:
            # The optional MUSA backend is absent on other platforms.
            pass
        return 0

    backend = get_backend()
    if backend in ("nvidia", "hygon", "kunlunxin", "tianshu", "metax", "thead"):
        return torch.cuda.device_count()
    elif backend == "tsingmicro":
        txda = _txda_runtime()
        return txda.device_count() if txda is not None else 0
    elif backend == "ascend":
        try:
            import torch_npu  # noqa: F401

            return torch.npu.device_count()
        except ImportError:
            return 0
    elif backend == "musa":
        try:
            import torch_musa  # noqa: F401

            return torch.musa.device_count()
        except ImportError:
            return 0
    elif backend == "enflame":
        return torch.gcu.device_count()
    elif backend == "sunrise":
        sunrise = _get_sunrise_runtime()
        if sunrise is not None and sunrise.is_available():
            return sunrise.device_count()
    elif backend == "evas":
        lpu = _evas_runtime()
        if lpu is not None and lpu.is_available():
            return lpu.device_count()
    return 0


def get_model_base_path() -> str:
    """Get base path for test models from env or default."""
    return os.environ.get("FL_MODEL_BASE_PATH", "/data/models")


def skip_if_no_accelerator(fn):
    return pytest.mark.skipif(
        not is_accelerator_available(), reason="Accelerator not available"
    )(fn)


def skip_if_not_multi_accelerator(fn):
    return pytest.mark.skipif(
        not is_accelerator_available() or get_device_count() < 2,
        reason="Multiple accelerators not available",
    )(fn)


def skip_if_not_nvidia(fn):
    return pytest.mark.skipif(get_backend() != "nvidia", reason="NVIDIA-specific test")(
        fn
    )
