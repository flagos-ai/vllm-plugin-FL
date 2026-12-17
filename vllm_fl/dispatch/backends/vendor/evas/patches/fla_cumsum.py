# Copyright (c) 2026 BAAI. All rights reserved.
"""Torch chunk-local cumsum for the GDN prefill on LPU.

``chunk_local_cumsum_scalar_kernel`` (flash-linear-attention, vendored by
vLLM) loads and stores through a boolean mask.  The EVAS compiler lowers the
resulting ``arith.select`` with an i8 condition and fc-opt rejects it
("operand #0 must be bool-like, but got 'i8'"), so neither the language
warmup nor a real prefill can build the kernel.  The work per chunk is one
inclusive cumulative sum along the token axis, so the scalar path runs
through torch instead: same chunk boundaries, fp32 accumulation, same
forward/reverse formula and the same output dtype as the kernel.

The vector path (4-D gates) is untouched: this model's gates are 3-D.

Restore condition: hand the kernel back once the EVAS fc-opt accepts an
i8-conditioned ``arith.select`` (or upstream removes the boolean mask), and
re-run the contract probe.
"""

from __future__ import annotations

import torch

from ._patch_utils import record_binding

_PATCHED = False


def _chunk_axis(g: torch.Tensor, head_first: bool) -> int:
    """Token axis of a 3-D gate tensor ``[B, H, T]`` or ``[B, T, H]``."""
    return 2 if head_first else 1


def _chunk_local_cumsum(
    x: torch.Tensor, chunk_size: int, dim: int, reverse: bool
) -> torch.Tensor:
    """Inclusive cumsum per ``chunk_size`` chunk along ``dim`` (fp32 math)."""
    length = x.shape[dim]
    if length == 0:
        return x
    chunks = (length + chunk_size - 1) // chunk_size
    pad = chunks * chunk_size - length
    xf = x.to(torch.float32)
    if pad:
        pad_shape = list(xf.shape)
        pad_shape[dim] = pad
        xf = torch.cat([xf, xf.new_zeros(pad_shape)], dim=dim)
    shape = list(xf.shape)
    shape[dim : dim + 1] = [chunks, chunk_size]
    view = xf.reshape(shape)
    sums = view.cumsum(dim + 1)
    if reverse:
        # The kernel computes -cumsum + sum(chunk) + x, i.e. suffix sums.
        sums = sums.neg() + view.sum(dim + 1, keepdim=True) + view
    out = sums.reshape(xf.shape)
    if pad:
        out = out.narrow(dim, 0, length)
    return out


def _write_chunk(
    s: torch.Tensor,
    o: torch.Tensor,
    index: tuple,
    src_dim: int,
    chunk_size: int,
    reverse: bool,
) -> None:
    src = s[index]
    o[index] = _chunk_local_cumsum(src, chunk_size, src_dim, reverse).to(o.dtype)


def _varlen_chunks(cu_seqlens, chunk_indices, chunk_size: int):
    if chunk_indices is not None:
        return chunk_indices.cpu().tolist()
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).cpu().tolist()
    pairs = []
    for seq, length in enumerate(lens):
        pairs.extend(
            (seq, chunk) for chunk in range((length + chunk_size - 1) // chunk_size)
        )
    return pairs


def _chunk_local_cumsum_scalar(
    s: torch.Tensor,
    o: torch.Tensor,
    cu_seqlens,
    chunk_indices,
    T: int,
    B: int,
    H: int,
    BT: int,
    reverse: bool,
    head_first: bool,
    is_varlen: bool,
) -> None:
    expected = (B, H, T) if head_first else (B, T, H)
    if tuple(s.shape) != expected or tuple(o.shape) != expected:
        raise ValueError(
            f"FLA cumsum shim expects {expected}, got s={tuple(s.shape)} "
            f"o={tuple(o.shape)} (head_first={head_first})"
        )
    dim = _chunk_axis(s, head_first)
    if is_varlen:
        if B != 1:
            raise ValueError(f"varlen cumsum requires B=1, got {B}")
        if cu_seqlens is None:
            raise ValueError("varlen cumsum requires cu_seqlens")
        starts = cu_seqlens.cpu().tolist()
        for seq, chunk in _varlen_chunks(cu_seqlens, chunk_indices, BT):
            bos, eos = int(starts[seq]), int(starts[seq + 1])
            lo = chunk * BT
            hi = min(lo + BT, eos - bos)
            if hi <= lo:
                continue
            begin, end = bos + lo, bos + hi
            if head_first:
                index, src_dim = (0, slice(None), slice(begin, end)), 1
            else:
                index, src_dim = (0, slice(begin, end), slice(None)), 0
            _write_chunk(s, o, index, src_dim, BT, reverse)
        return
    # Fixed-length batches: pad the token axis, cumsum per chunk, write back.
    o.copy_(_chunk_local_cumsum(s, BT, dim, reverse).to(o.dtype))


class _ChunkCumsumScalarKernel:
    """Stand-in for the triton kernel: accepts ``kernel[grid](...)`` and computes."""

    def __getitem__(self, grid):
        return self

    def __call__(
        self,
        s,
        o,
        cu_seqlens,
        chunk_indices,
        *,
        T,
        B,
        H,
        BT,
        HEAD_FIRST,
        REVERSE,
        **_kwargs,
    ):
        _chunk_local_cumsum_scalar(
            s,
            o,
            cu_seqlens,
            chunk_indices,
            int(T),
            int(B),
            int(H),
            int(BT),
            bool(REVERSE),
            bool(HEAD_FIRST),
            cu_seqlens is not None,
        )


_SHIM = _ChunkCumsumScalarKernel()


def patch_fla_cumsum() -> None:
    """Replace the FLA chunk-local cumsum kernel with the torch contract."""
    global _PATCHED
    if _PATCHED:
        return
    from vllm.third_party.flash_linear_attention.ops import cumsum as fla_cumsum

    if not hasattr(fla_cumsum, "chunk_local_cumsum_scalar_kernel"):
        raise RuntimeError("FLA cumsum module lacks the scalar kernel")
    record_binding(fla_cumsum, "chunk_local_cumsum_scalar_kernel")
    fla_cumsum.chunk_local_cumsum_scalar_kernel = _SHIM
    _PATCHED = True
