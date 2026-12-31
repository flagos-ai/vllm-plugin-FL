# Copyright (c) 2026 BAAI. All rights reserved.
"""Close the rope gaps the evas kernel cannot close itself.

The kernel's 32-bit position load and the double-die descriptor kept by a 3-D
slice are repaired here; GPT-J takes the pure twin, whose branch is correct.
"""

from __future__ import annotations

import torch

from ..local.double_die import is_double_die_enabled
from ._patch_utils import is_patched, mark_patched, rebind, record_binding

_PATCHED_ATTR = "_lpu_rope_operands_patched"
_INTERLEAVED_ATTR = "_lpu_interleaved_rope_patched"


def _materialize(tensor: torch.Tensor) -> torch.Tensor:
    """A private ``split_dim=0`` copy with a descriptor matching its shape."""
    fresh = torch.ops.lpu.empty_with_format(
        list(tensor.shape), dtype=tensor.dtype, device=tensor.device, split_dim=0
    )
    fresh.copy_(tensor)
    return fresh


def _shard_parts(tensor: torch.Tensor):
    """The pair ``unzip`` builds from the tensor's descriptor, or ``None``.

    ``unzip`` sizes the parts from the tensor's own split dimension and
    rejects a split size of one, so a non-zero split dimension or a one-element
    leading dimension is "not this helper's business" rather than a failure.
    """
    try:
        if tensor.split_dim() != 0:
            return None
    except AttributeError:
        return None
    from ..local.double_die import unzip

    try:
        return unzip(tensor, 0)
    except RuntimeError:
        return None


def _repair_stale_shard_view(tensor: torch.Tensor) -> torch.Tensor:
    """Pass on a tensor whose shards carry the tensor's own rank.

    A tensor that has been flattened, split or reshaped can keep the double-die
    descriptor of the buffer it came from, and the unzip reads that descriptor
    rather than the logical shape.  Production hits it with a 3-D ``(T, 1, D)``
    rope slice whose parts come back 2-D, after which the launcher expands fewer
    positional arguments than the kernel declares and the Triton binder rejects
    the call.

    The offending tensor cannot be recognised by its attributes -- production
    reports no ``_base``, ``split_dim() == 0`` and contiguous -- so the test
    here is the physical part shape, the same comparison
    ``utils.double_die.unzip_logical`` makes for this class of bug.  A mismatch
    is repaired by allocating the shape fresh and copying into it, which
    restores the three-stride contract; a tensor whose parts already match is
    returned untouched, which is the ordinary case.
    """
    if tensor.dim() < 3 or tensor.shape[0] < 2:
        return tensor
    parts = _shard_parts(tensor)
    if parts is None:
        return tensor
    high = list(tensor.shape)
    high[0] = (tensor.shape[0] + 1) // 2
    low = list(tensor.shape)
    low[0] = tensor.shape[0] // 2
    if tuple(parts[0].shape) == tuple(high) and tuple(parts[1].shape) == tuple(low):
        return tensor
    return _materialize(tensor)


def _reference_rotary():
    """The pure-torch twin the dispatch falls back to for interleaved rope."""
    from vllm_fl.dispatch.backends.reference.impl.rotary import (
        rotary_embedding_torch,
    )

    return rotary_embedding_torch


def _wrap_rotary(upstream):
    """Wrap the dispatch op with the position width and the operand repair.

    A repaired operand cannot be handed to the kernel with the caller's
    ``inplace`` flag, because the repair replaces it with a private copy and the
    result has to travel back into the caller's buffer by hand.  That rewrite
    forces a second rule: whenever the repair fires, the kernel is asked to
    write into its inputs, so an operand that needed no repair has to be made
    private too, or a caller that asked for fresh outputs would find one of its
    buffers overwritten.

    Nothing here closes a precondition beyond those two: if the kernel rejects
    the call, the exception propagates and the evas latch falls back to the
    pure twin, exactly as it would for a kernel that raised.
    """

    def rotary_embedding(
        obj,
        query,
        key,
        cos,
        sin,
        positions=None,
        rotary_interleaved=False,
        inplace=True,
    ):
        if positions is not None and positions.dtype != torch.int32:
            positions = positions.to(torch.int32)
        if rotary_interleaved:
            # The evas Triton kernel's GPT-J branch is numerically wrong on
            # LPU: fed identical fp32 operands it disagrees with vLLM's
            # ``ApplyRotaryEmb`` math on every element (max 4.5 on unit-scale
            # inputs), while its Neox branch is bit-exact.
            # GLM-5.2 sets ``is_neox_style=False``, so it takes the pure twin
            # by design instead of first failing a launch and latching the op.
            return _reference_rotary()(
                obj, query, key, cos, sin, positions, rotary_interleaved, inplace
            )
        query_in = _repair_stale_shard_view(query)
        key_in = _repair_stale_shard_view(key)
        if query_in is query and key_in is key:
            return upstream(
                obj, query, key, cos, sin, positions, rotary_interleaved, inplace
            )

        if not inplace:
            # The call below forces inplace=True, so an operand that needed no
            # repair has to be private as well.
            if query_in is query:
                query_in = _materialize(query)
            if key_in is key:
                key_in = _materialize(key)
        query_out, key_out = upstream(
            obj, query_in, key_in, cos, sin, positions, rotary_interleaved, True
        )
        if inplace:
            # The kernel wrote into the private copies; the caller keeps using
            # its own views afterwards.
            query.copy_(query_out)
            key.copy_(key_out)
            return query, key
        return query_out, key_out

    return rotary_embedding


def _apply_interleaved_rope_int32(x, mrope_section):
    """Interleaved MRoPE layout with an int32 channel index.

    Upstream builds ``torch.arange`` as int64 and takes ``% 3``, which LPU
    aten rejects.  The channel count is ``rotary_dim // 2``, so int32 is exact.
    """
    channels = torch.arange(x.shape[-1], device=x.device, dtype=torch.int32)
    is_height = (channels % 3 == 1) & (channels < mrope_section[1] * 3)
    is_width = (channels % 3 == 2) & (channels < mrope_section[2] * 3)
    result = torch.where(is_height, x[1], x[0])
    return torch.where(is_width, x[2], result)


def _patch_interleaved_rope() -> None:
    from vllm.model_executor.layers.rotary_embedding import mrope

    if is_patched(mrope, _INTERLEAVED_ATTR):
        return
    original = mrope.apply_interleaved_rope
    record_binding(mrope, "apply_interleaved_rope")
    mrope.apply_interleaved_rope = _apply_interleaved_rope_int32
    mark_patched(mrope, _INTERLEAVED_ATTR)
    rebind({"apply_interleaved_rope": (original, _apply_interleaved_rope_int32)})


_APPLY_ROTARY_NEOX_TILED_KERNEL = None


def _patch_mrope_forward() -> None:
    try:
        from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
    except ImportError:
        return
    orig = getattr(MRotaryEmbedding, "forward_native", None)
    if orig is None or is_patched(orig, "_lpu_mrope_patched"):
        return

    def _lpu_mrope_forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None = None,
        offsets: torch.Tensor | None = None,
    ):
        if (
            query.device.type == "lpu"
            and key is not None
            and offsets is None
            and self.is_neox_style
            and positions.ndim in (1, 2)
            and (positions.ndim == 1 or (self.mrope_section and len(self.mrope_section) == 3))
            and query.is_contiguous()
            and query.storage_offset() == 0
            and key.is_contiguous()
            and key.storage_offset() == 0
            and self.rotary_dim <= 256
        ):
            from ..local.gems_ops import get_gems_op

            mrope_op = get_gems_op("mrope", required=False)
            if mrope_op is None:
                return orig(self, positions, query, key, offsets)

            num_tokens = positions.shape[-1]
            if num_tokens == 0:
                return query, key
            q_shape = query.shape
            k_shape = key.shape
            q_2d = query.reshape(num_tokens, -1)
            k_2d = key.reshape(num_tokens, -1)
            if positions.ndim == 2:
                pos_in = positions.reshape(3, num_tokens).contiguous()
                sections = self.mrope_section
                sec_t, sec_h, sec_w = (
                    int(sections[0]),
                    int(sections[1]),
                    int(sections[2]),
                )
            else:
                # Text-only positions use one position per token.  The public
                # mrope op indexes three T/H/W rows; repeating the single row
                # makes every axis select the same position.
                pos_in = positions.reshape(1, num_tokens).expand(3, -1).contiguous()
                if self.mrope_section:
                    sec_t, sec_h, sec_w = (
                        int(self.mrope_section[0]),
                        int(self.mrope_section[1]),
                        int(self.mrope_section[2]),
                    )
                else:
                    sec_t, sec_h, sec_w = self.rotary_dim // 2, 0, 0

            cos_sin_cache = self._match_cos_sin_cache_dtype(query)
            mrope_op(
                q_2d,
                k_2d,
                cos_sin_cache,
                pos_in,
                sec_t,
                sec_h,
                sec_w,
                self.head_size,
                self.rotary_dim,
                is_interleaved=bool(self.mrope_interleaved),
                is_interleaved_glm=False,
                is_neox_style=True,
            )
            return q_2d.reshape(q_shape), k_2d.reshape(k_shape)
        return orig(self, positions, query, key, offsets)

    mark_patched(_lpu_mrope_forward_native, "_lpu_mrope_patched")
    record_binding(MRotaryEmbedding, "forward_native")
    MRotaryEmbedding.forward_native = _lpu_mrope_forward_native


def _get_apply_rotary_neox_tiled_kernel():
    global _APPLY_ROTARY_NEOX_TILED_KERNEL
    if _APPLY_ROTARY_NEOX_TILED_KERNEL is not None:
        return _APPLY_ROTARY_NEOX_TILED_KERNEL
    import triton
    import triton.language as tl

    @triton.jit(
        do_not_specialize=[
            "x_stride_b",
            "x_stride_s",
            "x_stride_h",
            "cs_stride_s",
            "out_stride_b",
            "out_stride_s",
            "out_stride_h",
            "S",
        ]
    )
    def _lpu_apply_rotary_neox_tiled_kernel(
        x_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        x_stride_b,
        x_stride_s,
        x_stride_h,
        cs_stride_s,
        out_stride_b,
        out_stride_s,
        out_stride_h,
        S,
        H: tl.constexpr,
        HALF_D: tl.constexpr,
        PAD_HALF_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        s_tile = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H
        rs = s_tile * BLOCK_S + tl.arange(0, BLOCK_S)
        rd = tl.arange(0, PAD_HALF_D)
        mask = (rs[:, None] < S) & (rd[None, :] < HALF_D)
        cos_v = tl.load(
            cos_ptr + rs[:, None] * cs_stride_s + rd[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        sin_v = tl.load(
            sin_ptr + rs[:, None] * cs_stride_s + rd[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        xb = x_ptr + b * x_stride_b + rs[:, None] * x_stride_s + h * x_stride_h
        x1 = tl.load(xb + rd[None, :], mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(xb + HALF_D + rd[None, :], mask=mask, other=0.0).to(tl.float32)
        o1 = (x1 * cos_v - x2 * sin_v).to(out_ptr.dtype.element_ty)
        o2 = (x2 * cos_v + x1 * sin_v).to(out_ptr.dtype.element_ty)
        ob = out_ptr + b * out_stride_b + rs[:, None] * out_stride_s + h * out_stride_h
        tl.store(ob + rd[None, :], o1, mask=mask)
        tl.store(ob + HALF_D + rd[None, :], o2, mask=mask)

    _APPLY_ROTARY_NEOX_TILED_KERNEL = _lpu_apply_rotary_neox_tiled_kernel
    return _APPLY_ROTARY_NEOX_TILED_KERNEL


def _patch_apply_rotary_emb_forward() -> None:
    """Patch vLLM's ``ApplyRotaryEmb.forward_native`` (ViT RoPE) with tiled Triton on LPU."""
    try:
        from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
    except ImportError:
        return
    orig = getattr(ApplyRotaryEmb, "forward_native", None)
    if orig is None or is_patched(orig, "_lpu_apply_rotary_patched"):
        return

    def _lpu_apply_rotary_forward_native(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        if (
            x.device.type == "lpu"
            and cos.device == x.device
            and sin.device == x.device
            and self.is_neox_style
            and x.ndim in (3, 4)
            and cos.ndim == 2
            and sin.ndim == 2
            and cos.shape == sin.shape
            and x.shape[-1] <= 256
            and cos.shape[-1] * 2 == x.shape[-1]
            and cos.shape[0] == x.shape[-3]
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and x.numel() < (1 << 31)
        ):
            import triton

            if x.numel() == 0:
                return torch.empty_like(x)
            x_in = x if (x.stride(-1) == 1 and x.storage_offset() == 0) else x.contiguous()
            cos_in = cos if (cos.is_contiguous() and cos.storage_offset() == 0) else cos.contiguous()
            sin_in = sin if (sin.is_contiguous() and sin.storage_offset() == 0) else sin.contiguous()

            if is_double_die_enabled():
                if cos_in.split_dim() != -1:
                    c_local = torch.ops.lpu.empty_with_format(
                        list(cos_in.shape),
                        dtype=cos_in.dtype,
                        device=cos_in.device,
                        split_dim=None,
                        die_affinity=0,
                    )
                    c_local.copy_(cos_in)
                    cos_in = c_local
                if sin_in.split_dim() != -1:
                    s_local = torch.ops.lpu.empty_with_format(
                        list(sin_in.shape),
                        dtype=sin_in.dtype,
                        device=sin_in.device,
                        split_dim=None,
                        die_affinity=0,
                    )
                    s_local.copy_(sin_in)
                    sin_in = s_local
                out = torch.ops.lpu.empty_with_format(
                    list(x_in.shape),
                    dtype=x_in.dtype,
                    device=x_in.device,
                    split_dim=0 if x_in.shape[0] >= 2 else None,
                    die_affinity=0,
                )
            else:
                out = torch.empty_like(x_in)

            if x_in.ndim == 3:
                B = 1
                S, H, D = x_in.shape
                x_sb, x_ss, x_sh = 0, x_in.stride(0), x_in.stride(1)
                o_sb, o_ss, o_sh = 0, out.stride(0), out.stride(1)
            else:
                B, S, H, D = x_in.shape
                x_sb, x_ss, x_sh = x_in.stride(0), x_in.stride(1), x_in.stride(2)
                o_sb, o_ss, o_sh = out.stride(0), out.stride(1), out.stride(2)

            half_d = D // 2
            pad_half_d = max(16, triton.next_power_of_2(half_d))
            block_s = 64
            kernel = _get_apply_rotary_neox_tiled_kernel()
            kernel[(triton.cdiv(S, block_s), B * H)](
                x_in,
                cos_in,
                sin_in,
                out,
                x_sb,
                x_ss,
                x_sh,
                cos_in.stride(0),
                o_sb,
                o_ss,
                o_sh,
                S,
                H=H,
                HALF_D=half_d,
                PAD_HALF_D=pad_half_d,
                BLOCK_S=block_s,
                num_warps=1,
                num_stages=1,
            )
            return out
        return orig(self, x, cos, sin)

    mark_patched(_lpu_apply_rotary_forward_native, "_lpu_apply_rotary_patched")
    record_binding(ApplyRotaryEmb, "forward_native")
    ApplyRotaryEmb.forward_native = _lpu_apply_rotary_forward_native


def patch_rotary() -> None:
    """Wrap ``_rotary_embedding``, MRotaryEmbedding, and ApplyRotaryEmb on LPU."""
    import vllm_fl.ops.rotary_embedding as rope

    _patch_interleaved_rope()
    _patch_mrope_forward()
    _patch_apply_rotary_emb_forward()
    if is_patched(rope, _PATCHED_ATTR):
        return
    record_binding(rope, "_rotary_embedding")
    rope._rotary_embedding = _wrap_rotary(rope._rotary_embedding)
    mark_patched(rope, _PATCHED_ATTR)
