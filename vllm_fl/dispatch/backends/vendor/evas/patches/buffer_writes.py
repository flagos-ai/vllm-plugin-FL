# Copyright (c) 2026 BAAI. All rights reserved.
"""Torch staged writes for the V2 block tables on LPU.

``_apply_write_kernel`` resolves each write's target through ``_load_ptr``,
which loads an int64 pointer-table entry as a scalar; the EVAS compiler
rejects int64 scalar memory loads.  The staged writes are request-scale, so
they are applied with torch instead.  The contract mirrors the Kunlunxin
backend's compat module (same vLLM version) and the TXDA native block tables:
an entry lands at ``index * stride(0) + start`` of the target tensor, and the
fused writer just applies every tensor's staged entries in turn.

Restore condition: reinstall the upstream kernels once the EVAS Triton backend
lowers int64 scalar loads, and re-run the contract probe.
"""

from __future__ import annotations

from ._patch_utils import record_binding

_PATCHED = False


def _apply_write(self) -> None:
    """Write the staged entries into ``self.gpu`` and clear them."""
    if not self._staged_write_indices:
        return
    flat = self.gpu.reshape(-1)
    stride = self.gpu.stride(0) if self.gpu.dim() else 1
    prev = 0
    for index, start, cu in zip(
        self._staged_write_indices,
        self._staged_write_starts,
        self._staged_write_cu_lens,
    ):
        values = self._staged_write_contents[prev:cu]
        prev = cu
        if not values:
            continue
        offset = index * stride + start
        end = offset + len(values)
        if offset < 0 or end > flat.numel():
            raise ValueError(
                f"staged write [{start}, {start + len(values)}) of row {index} "
                f"lands outside the {flat.numel()} element tensor"
            )
        flat[offset:end] = flat.new_tensor(values)
    self.clear_staged_writes()


def _fused_apply(self, tensors, output_ptrs, output_strides) -> None:
    """Apply every tensor's staged writes; the fused kernel is equivalent."""
    for tensor in tensors:
        tensor.apply_write()


def patch_buffer_writes() -> None:
    """Swap the Triton staged-write paths for the torch contract."""
    if _PATCHED:
        return
    from vllm.v1.worker.gpu import buffer_utils

    if buffer_utils.StagedWriteTensor.apply_write is _apply_write:
        globals()["_PATCHED"] = True
        return
    record_binding(buffer_utils.StagedWriteTensor, "apply_write")
    buffer_utils.StagedWriteTensor.apply_write = _apply_write
    record_binding(buffer_utils.FusedStagedWriter, "apply")
    buffer_utils.FusedStagedWriter.apply = _fused_apply
    globals()["_PATCHED"] = True
