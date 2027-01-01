# SPDX-License-Identifier: Apache-2.0
"""Fixed launches for the Final iHC products, with a separate FP32 rounding."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gate_product(
    X, Scale, Out, count, xs, ss, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // WIDTH
    x = tl.load(X + row * xs + i % WIDTH, i < count, 0.0)
    factor = tl.load(Scale + row * ss, i < count, 0.0)
    tl.store(Out + i, x * factor, i < count)


def scale_gates(x, scale):
    """Multiply a projection by per-row RMS or a split gate by a scalar."""
    rows, width = x.shape
    out = x.new_empty((rows, width))
    with torch.cuda.device(x.device):
        _gate_product[(triton.cdiv(x.numel(), 256),)](
            x,
            scale,
            out,
            x.numel(),
            x.stride(0),
            scale.stride(0) if scale.ndim else 0,
            width,
            256,
            num_warps=4,
        )
    return out


@triton.jit
def _stream_product(X, Gate, Out, xs, xh, xc, gs, gh, BLOCK: tl.constexpr):
    lane = tl.program_id(1)
    row, head = lane // 4, lane % 4
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(Gate + row * gs + head * gh).to(tl.float32)
    value = tl.load(X + row * xs + head * xh + col * xc).to(tl.float32)
    tl.store(Out + lane * 6144 + col, gate * value)


def scale_streams(x, gate, scratch=None):
    """Write [T, 4, 6144] products, broadcasting a [T, 6144] delta over heads."""
    rows = x.shape[0]
    if scratch is None:
        scratch = x.new_empty((rows, 4, 6144), dtype=torch.float32)
    # Each lane covers exactly six tiles. Read the original BF16 tensor, never
    # the reused projection storage. Addition or reduction is a separate op.
    with torch.cuda.device(x.device):
        _stream_product[(6, rows * 4)](
            x,
            gate,
            scratch,
            x.stride(0),
            x.stride(1) if x.ndim == 3 else 0,
            x.stride(-1),
            *gate.stride(),
            1024,
            num_warps=4,
        )
    return scratch


_CHUNK_ROWS = 256


def _row_chunks(rows):
    # FlagGems' non-inner FP32 sum on a C550 (104 SMs) selects a 4096-column
    # tile and two reduction lanes for [M,4,6144] when M >= 35. In that case
    # its lanes accumulate (0+2) and (1+3) before the final sum. A tiny last
    # chunk could change the addition tree. Split evenly so every chunk in a
    # multi-launch read has at least 128 rows. Keep smaller inputs intact.
    count = (rows + _CHUNK_ROWS - 1) // _CHUNK_ROWS
    for i in range(count):
        yield slice(i * rows // count, (i + 1) * rows // count)


def collapse_streams(streams, read):
    """Reduce four FP32 products with the active provider and round to BF16."""
    rows = streams.shape[0]
    if rows <= _CHUNK_ROWS:
        return scale_streams(streams, read).sum(dim=1).to(streams.dtype)
    out = streams.new_empty((rows, 6144))
    scratch = streams.new_empty((_CHUNK_ROWS, 4, 6144), dtype=torch.float32)
    for section in _row_chunks(rows):
        x = streams[section]
        product = scale_streams(x, read[section], scratch[: x.shape[0]])
        out[section].copy_(product.sum(dim=1))
    return out


@triton.jit
def _add_streams(X, Product, Out, xs, xh, xc, BLOCK: tl.constexpr):
    lane = tl.program_id(1)
    row, head = lane // 4, lane % 4
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = lane * 6144 + col
    x = tl.load(X + row * xs + head * xh + col * xc).to(tl.float32)
    product = tl.load(Product + offset)
    tl.store(Out + offset, (x + product).to(tl.bfloat16))


def write_streams(streams, delta, write):
    """Round the product separately, then add the residual and store BF16."""
    rows = streams.shape[0]
    if rows <= 64:
        return scale_streams(delta, write).add_(streams).to(streams.dtype)
    out = streams.new_empty(streams.shape)
    scratch = streams.new_empty((min(rows, _CHUNK_ROWS), 4, 6144), dtype=torch.float32)
    # Materialize the product between launches to preclude multiply-add
    # contraction. Both launches use the same stream before scratch reuse.
    with torch.cuda.device(streams.device):
        for section in _row_chunks(rows):
            x = streams[section]
            scale_streams(delta[section], write[section], scratch)
            _add_streams[(6, x.shape[0] * 4)](
                x, scratch, out[section], *x.stride(), 1024, num_warps=4
            )
    return out
