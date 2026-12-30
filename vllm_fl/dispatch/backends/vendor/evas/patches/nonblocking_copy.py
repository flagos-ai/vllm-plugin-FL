# Copyright (c) 2026 BAAI. All rights reserved.
"""Force blocking CPU->LPU H2D copies and verify small metadata transfers.

H2D copies with ``non_blocking=True`` from a pinned or temporary CPU source
can race with subsequent device kernels or LPUGraph replay on LPU.  Forcing
blocking CPU->LPU ``Tensor.copy_`` and ``Tensor.to`` transfers plus read-back
verification on small integer/bool metadata buffers eliminates silent stale
``input_ids`` / ``positions`` / ``slot_mapping`` / ``query_start_loc`` reads.
"""

from __future__ import annotations

import os

from ._patch_utils import is_patched, mark_patched, record_binding

_COPY_VERIFY_ATTEMPTS = 8
_ENV_VERIFY_STRICT = "VLLM_FL_H2D_VERIFY_STRICT"
_VERIFIED_METADATA_MAX_NUMEL = 65536


def _verify_strict() -> bool:
    return os.environ.get(_ENV_VERIFY_STRICT, "1") != "0"


def _is_lpu_stream_capturing(torch_mod) -> bool:
    lpu = getattr(torch_mod, "lpu", None)
    fn = getattr(lpu, "is_current_stream_capturing", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001
        return False


def _is_verifiable_metadata_copy(dst, src, torch_mod) -> bool:
    """Return whether ``dst`` is a small metadata copy readable back on the host.

    Graph capture is excluded because read-back issues a D2H copy, which is
    not allowed while a capture is open.
    """
    return (
        dst.dtype in (torch_mod.int32, torch_mod.int64, torch_mod.bool)
        and 0 < dst.numel() <= _VERIFIED_METADATA_MAX_NUMEL
        and not _is_lpu_stream_capturing(torch_mod)
    )


def _target_is_lpu(args, kwargs, torch_mod) -> bool:
    dev = kwargs.get("device", None)
    if dev is None and args:
        first = args[0]
        if isinstance(first, torch_mod.Tensor):
            dev = first.device
        elif isinstance(first, (torch_mod.device, str)):
            dev = first
    if dev is None:
        return False
    if isinstance(dev, torch_mod.device):
        return dev.type == "lpu"
    if isinstance(dev, str):
        return dev == "lpu" or dev.startswith("lpu:")
    return False


def patch_nonblocking_copy() -> None:
    """Wrap CPU->LPU ``Tensor.copy_``, ``Tensor.to``, and ``CpuGpuBuffer.copy_to_gpu``."""
    import torch

    from vllm.logger import init_logger

    logger = init_logger(__name__)

    if not is_patched(torch, "_lpu_nonblocking_copy_patched"):
        _orig_copy_ = torch.Tensor.copy_
        _orig_to = torch.Tensor.to

        def _verify_h2d_metadata(dst, src, label: str):
            expected = (
                src
                if src.dtype == dst.dtype and src.shape == dst.shape
                else src.to(dtype=dst.dtype).expand_as(dst)
            )
            for attempt in range(_COPY_VERIFY_ATTEMPTS + 1):
                if torch.equal(dst.cpu(), expected):
                    if attempt:
                        logger.warning(
                            "[lpu-copy] %s %s (%s) H2D landed after %d retries",
                            label,
                            tuple(dst.shape),
                            dst.dtype,
                            attempt,
                        )
                    return dst
                if attempt == _COPY_VERIFY_ATTEMPTS:
                    break
                _orig_copy_(dst, expected, False)
            logger.error(
                "[lpu-copy] %s %s (%s) H2D never verified after %d attempts; "
                "the buffer holds stale bytes",
                label,
                tuple(dst.shape),
                dst.dtype,
                _COPY_VERIFY_ATTEMPTS,
            )
            if _verify_strict():
                raise RuntimeError(
                    f"[lpu-copy] {label} {tuple(dst.shape)} ({dst.dtype}) "
                    f"H2D never verified after {_COPY_VERIFY_ATTEMPTS} "
                    "blocking re-copies; refusing to continue with stale "
                    f"device bytes ({_ENV_VERIFY_STRICT}=0 disables strict mode)"
                )
            return dst

        def _lpu_copy_(self, *args, **kwargs):
            src = args[0] if args else kwargs.get("src", kwargs.get("other"))
            src_device = getattr(src, "device", None) if src is not None else None
            is_h2d = (
                self.device.type == "lpu"
                and src_device is not None
                and src_device.type == "cpu"
            )
            non_blocking = kwargs.get("non_blocking", False)
            if len(args) >= 2:
                non_blocking = args[1]
            if non_blocking and is_h2d:
                if len(args) >= 2:
                    args = (args[0], False) + args[2:]
                else:
                    kwargs["non_blocking"] = False
            res = _orig_copy_(self, *args, **kwargs)
            if is_h2d and _is_verifiable_metadata_copy(self, src, torch):
                _verify_h2d_metadata(self, src, "Tensor.copy_")
            return res

        def _lpu_to(self, *args, **kwargs):
            if self.device.type != "cpu" or not _target_is_lpu(args, kwargs, torch):
                return _orig_to(self, *args, **kwargs)
            if kwargs.get("non_blocking"):
                kwargs = dict(kwargs)
                kwargs["non_blocking"] = False
            if len(args) >= 2 and isinstance(args[1], bool) and args[1]:
                args = args[:1] + (False,) + args[2:]
            elif len(args) >= 3 and isinstance(args[2], bool) and args[2]:
                args = args[:2] + (False,) + args[3:]
            res = _orig_to(self, *args, **kwargs)
            if res.device.type == "lpu" and _is_verifiable_metadata_copy(
                res, self, torch
            ):
                _verify_h2d_metadata(res, self, "Tensor.to")
            return res

        record_binding(torch.Tensor, "copy_")
        torch.Tensor.copy_ = _lpu_copy_
        record_binding(torch.Tensor, "to")
        torch.Tensor.to = _lpu_to
        mark_patched(torch, "_lpu_nonblocking_copy_patched")

    if not is_patched(torch, "_lpu_verified_copy_to_gpu_patched"):
        try:
            from vllm.v1.utils import CpuGpuBuffer
        except ImportError:
            return
        _orig_copy_to_gpu = CpuGpuBuffer.copy_to_gpu

        def _verified_copy_to_gpu(self, n: int | None = None):
            res = _orig_copy_to_gpu(self, n)
            if self.gpu.device.type != "lpu":
                return res
            if _is_lpu_stream_capturing(torch):
                # Read-back issues a D2H copy, forbidden during graph capture.
                return res
            cpu_view = self.cpu if n is None else self.cpu[:n]
            gpu_view = self.gpu if n is None else self.gpu[:n]
            if is_patched(
                torch, "_lpu_nonblocking_copy_patched"
            ) and _is_verifiable_metadata_copy(gpu_view, cpu_view, torch):
                # Tensor.copy_ already read back and verified this transfer.
                return res
            for attempt in range(_COPY_VERIFY_ATTEMPTS + 1):
                if torch.equal(gpu_view.cpu(), cpu_view):
                    if attempt:
                        logger.warning(
                            "[lpu-copy] CpuGpuBuffer %s H2D landed after %d retries",
                            tuple(self.gpu.shape),
                            attempt,
                        )
                    return res
                if attempt == _COPY_VERIFY_ATTEMPTS:
                    break
                res = gpu_view.copy_(cpu_view, non_blocking=False)
            logger.error(
                "[lpu-copy] CpuGpuBuffer %s H2D never verified after %d attempts",
                tuple(self.gpu.shape),
                _COPY_VERIFY_ATTEMPTS,
            )
            if _verify_strict():
                raise RuntimeError(
                    f"[lpu-copy] CpuGpuBuffer {tuple(self.gpu.shape)} H2D never "
                    f"verified after {_COPY_VERIFY_ATTEMPTS} blocking re-copies"
                )
            return res

        record_binding(CpuGpuBuffer, "copy_to_gpu")
        CpuGpuBuffer.copy_to_gpu = _verified_copy_to_gpu  # type: ignore[method-assign]
        mark_patched(torch, "_lpu_verified_copy_to_gpu_patched")
