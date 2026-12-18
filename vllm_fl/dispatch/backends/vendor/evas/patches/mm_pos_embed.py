# Copyright (c) 2026 BAAI. All rights reserved.
"""Device-side position-embedding interpolation for the multimodal encoder.

``Qwen3_VisionTransformer.fast_pos_embed_interpolate`` prepares one
position-embedding slice per image grid. On the LPU neither upstream path
works:

* the Triton kernel computes the index arithmetic in the ``int64`` domain and
  the ``int64``-operand ``floor`` lowers to EmitC, a dialect the Evas compiler
  does not translate (``float32`` ``floor`` compiles fine, so the gap is the
  integer domain, not ``floor`` itself);
* the eager implementation clamps ``int64`` index tensors, a dtype the device
  ``clamp`` rejects (``unsupported dtypes: [Long]``).

Both gaps sit in the index arithmetic only. This patch runs the whole
interpolation on the device with three substitutions that keep the arithmetic
identical:

* ``linspace`` must be called with float endpoints (``0.0, float(cap)``); the
  integer endpoints upstream passes are what the device op rejects. The device
  result is bitwise-identical to the host one (probed); ``arange*scale`` is
  not, so it is deliberately not used here;
* the ceil-bound clamp runs on the ``float32`` indices before the cast, since
  the device ``clamp`` rejects ``int64``;
* the four weight corners are summed with explicit adds, because the device
  ``sum(dim=0)`` is wrong at image-scale shapes (a (4, 4096, 1152) reduce
  gives a 77 percent mismatch in bf16 and fp32 while dim 1/2 stay exact).

Retire this patch once the ``int64`` floor lowering and the ``int64`` clamp
work on the device: the upstream implementation can then run in full on the
device. Keep the explicit corner adds even after that: they are exact, and
``sum(dim=0)`` is still a separate open issue.
"""

from __future__ import annotations

import logging

import torch

from ._patch_utils import is_patched, mark_patched, record_binding

logger = logging.getLogger(__name__)

_APPLIED = False


def _linspace_fp32(n: int, cap: int, device: torch.device) -> torch.Tensor:
    """``torch.linspace`` with float endpoints; integer endpoints are what the
    device op rejects. Bitwise-identical to the host result (probed)."""
    return torch.linspace(0.0, float(cap), n, dtype=torch.float32, device=device)


def _device_indices_and_weights(
    h: int,
    w: int,
    num_grid_per_side: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream index arithmetic, fully on the device."""
    cap = num_grid_per_side - 1
    h_idxs = _linspace_fp32(h, cap, device)
    w_idxs = _linspace_fp32(w, cap, device)

    # Clamp in the float domain: the device clamp rejects int64.
    h_ceil = torch.clamp(h_idxs + 1.0, max=float(cap)).to(torch.long)
    w_ceil = torch.clamp(w_idxs + 1.0, max=float(cap)).to(torch.long)
    h_floor = h_idxs.to(torch.long)
    w_floor = w_idxs.to(torch.long)

    dh = h_idxs - h_floor
    dw = w_idxs - w_floor

    dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
    h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
    h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

    w11 = dh_grid * dw_grid
    w10 = dh_grid - w11
    w01 = dw_grid - w11
    w00 = 1 - dh_grid - w01

    h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
    w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
    h_grid_idx = h_grid * num_grid_per_side

    indices = (h_grid_idx + w_grid).reshape(4, -1)
    weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
    return indices, weights.to(dtype=dtype)


# The index/weight tables are fully determined by (h, w, grid, dtype, device):
# image grids repeat across requests, and recomputing them costs ~1.8 ms per
# call in device launches. Keep a small process-local cache instead.
_INDEX_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_INDEX_CACHE_MAX = 16


def _cached_indices_and_weights(
    h: int,
    w: int,
    num_grid_per_side: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (h, w, num_grid_per_side, str(dtype), str(device))
    hit = _INDEX_CACHE.get(key)
    if hit is not None:
        return hit
    indices, weights = _device_indices_and_weights(
        h, w, num_grid_per_side, dtype, device
    )
    if len(_INDEX_CACHE) >= _INDEX_CACHE_MAX:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[key] = (indices, weights)
    return indices, weights


def pos_embed_interpolate_device(
    embed_weight: torch.Tensor,
    t: int,
    h: int,
    w: int,
    num_grid_per_side: int,
    m_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Same contract as ``pos_embed_interpolate_native``; math on the device."""
    assert h % m_size == 0 and w % m_size == 0, (
        f"h={h} and w={w} must be divisible by m_size={m_size}"
    )
    hidden_dim = embed_weight.shape[1]
    device = embed_weight.device

    indices, weights = _cached_indices_and_weights(
        h, w, num_grid_per_side, dtype, device
    )

    embeds = embed_weight[indices]
    embeds *= weights
    # The device sum over dim 0 is wrong at image-scale shapes (a 4 x 4096 x
    # 1152 reduce gives a 77 percent mismatch in bf16 and fp32, while dim 1 and
    # dim 2 stay exact). Sum the four corners explicitly until that reduce is
    # fixed; the adds are exact on the device.
    combined = embeds[0] + embeds[1] + embeds[2] + embeds[3]

    combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
    combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
    repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
    return repeated.to(dtype=dtype)


def _install_qwen3_vl(module) -> bool:
    """Wrap ``fast_pos_embed_interpolate`` on a qwen3_vl-like module."""
    if not hasattr(module, "pos_embed_interpolate_native"):
        return False
    cls = getattr(module, "Qwen3_VisionTransformer", None)
    if cls is None:
        return False
    original = cls.fast_pos_embed_interpolate
    if is_patched(original, "_lpu_device_pos_embed"):
        return True

    def fast_pos_embed_interpolate(self, grid_thw):
        weight = self.pos_embed.weight
        outputs = [
            pos_embed_interpolate_device(
                weight,
                t,
                h,
                w,
                self.num_grid_per_side,
                self.spatial_merge_size,
                self.dtype,
            )
            for t, h, w in grid_thw
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    mark_patched(fast_pos_embed_interpolate, "_lpu_device_pos_embed")
    record_binding(cls, "fast_pos_embed_interpolate")
    cls.fast_pos_embed_interpolate = fast_pos_embed_interpolate
    return True


def patch_mm_pos_embed_host() -> bool:
    """Route the vision position-embedding interpolation through the hybrid path."""
    global _APPLIED
    if _APPLIED:
        return True
    from vllm.platforms import current_platform

    if current_platform.device_type != "lpu":
        return False
    from vllm.model_executor.models import qwen3_vl

    if not _install_qwen3_vl(qwen3_vl):
        logger.debug(
            "mm_pos_embed: qwen3_vl layout changed, keeping the upstream interpolation"
        )
        return False
    _APPLIED = True
    return True
