# SPDX-License-Identifier: Apache-2.0
"""Profile and borrow disjoint scratch views for HY4 paged prefill."""

import torch

# Cap the FP32 tile data AND the two statistics at the archived 32 MiB.
DIRECT_WAVE = (32 * 1024**2) // (32 * 8 * (512 + 2) * 4)
SPATIAL_WAVE = 64


def _borrow(specs, device):
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    # Standalone operator checks run outside the V1 worker.
    if not is_workspace_manager_initialized():
        return [
            torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs
        ]
    # Final disables DBO. Obtain every view after the decode prefix and
    # finish consuming it on this stream before the next layer borrows.
    buffers = current_workspace_manager().get_simultaneous(*specs)
    if buffers[0].device != device:
        raise RuntimeError("HY4 prefill workspace is on the wrong device")
    return buffers


def direct_workspace(rows, active_rows, device):
    wave = min(active_rows, DIRECT_WAVE)
    specs = (
        ((rows, 2048), torch.int32),
        ((rows,), torch.int32),
        ((wave, 32, 8, 512), torch.float32),
        ((wave, 32, 8, 2), torch.float32),
    )
    return _borrow(specs, device)


def _spatial_specs(rows, packs, width):
    # A pack covers up to four queries from one request. The bitmap and
    # tile counts use global pack indices; scores and hit counts use the wave.
    wave = min(SPATIAL_WAVE, packs)
    return (
        ((rows,), torch.int32),
        ((packs, width // 32), torch.int32),
        ((wave, 4, width), torch.int32),
        ((wave, 32, width), torch.float32),
        ((packs, width // 128), torch.uint8),
    )


def union_workspace(rows, packs, width, device):
    # Mixed long decode and short prefill use physical TopK addresses. With
    # at most 2048 rows and width <= 2048, these buffers fit in the existing
    # 4096-wide spatial reservation. Only prefill rows are packed and scored.
    wave = min(packs, SPATIAL_WAVE)
    specs = (
        ((rows,), torch.int32),
        ((packs, width // 32), torch.int32),
        ((rows, 2048), torch.int32),
        ((wave, 32, width), torch.float32),
        ((packs, width // 128), torch.uint8),
    )
    buffers = _borrow(specs, device)
    buffers[1].zero_()
    return buffers


def spatial_workspace(rows, packs, width, device):
    buffers = _borrow(_spatial_specs(rows, packs, width), device)
    # _mark_counted_pages atomically ORs the bitmap. The previous layer
    # may have used these exact bytes for a different shape or operation.
    buffers[1].zero_()
    return buffers


def reserve_prefill_workspace(rows, max_length, device):
    if rows < 2 or max_length <= 2048:
        return
    if max_length > 4096:
        direct_workspace(rows, rows, device)
    # Every prefill request has n >= 2, so ceil(n / 4) <= n // 2.
    # Profile separately: the two paths never hold scratch simultaneously.
    _borrow(_spatial_specs(rows, rows // 2, 4096), device)
