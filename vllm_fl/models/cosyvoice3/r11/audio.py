# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Single-card inference specializations for the measured CosyVoice3 acoustic path.

All unsupported shapes/precisions raise. No hidden call to an unregistered ATen
kernel is used. Inputs and outputs retain their original dtypes.
"""

import math

import torch
import triton
import triton.language as tl

_TABLES = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_twiddles(device):
    """Prepare the 16-point DFT twiddles before admitting worker requests."""
    c = [math.cos(2 * math.pi * i / 16) for i in range(16)]
    s = [math.sin(2 * math.pi * i / 16) for i in range(16)]
    c[4] = c[12] = s[0] = s[8] = 0.0
    t = torch.tensor(c + s, dtype=torch.float32, device=device)
    torch.cuda.synchronize(t.device)
    _TABLES[t.device] = t


def scale(n):
    require(n in (0, 1, 2), "Unexpected normalization for FFT")
    return (1.0, 0.25, 0.0625)[n]


@triton.jit
def cv3_pack_complex_f32(
    R, I, O, W, H, N, BR, HR, WR, BI, HI, WI, BO, HO, WO, BLOCK: tl.constexpr
):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = (j // W) // H
    h = (j // W) % H
    w = j % W
    re = tl.load(R + b * BR + h * HR + w * WR, j < N, 0.0)
    im = tl.load(I + b * BI + h * HI + w * WI, j < N, 0.0)
    out = b * BO + h * HO + w * WO
    tl.store(O + out, re, j < N)
    tl.store(O + out + 1, im, j < N)


def pack_complex(real, imag, *, out=None):
    require(
        real.ndim == 3
        and real.shape == imag.shape
        and real.is_cuda
        and real.device == imag.device
        and real.dtype == imag.dtype == torch.float32,
        "Expected float32 HiFT real/imag tensors",
    )
    if out is None:
        out = torch.empty(real.shape, dtype=torch.complex64, device=real.device)
    require(
        out.device == real.device
        and out.dtype == torch.complex64
        and not out.is_conj(),
        "Expected complex64 output",
    )
    if out.numel() == 0:
        out.resize_(real.shape)
    require(out.shape == real.shape, "Unexpected complex output shape")
    if out.is_neg():
        return out.copy_(pack_complex(real, imag))
    if real.is_neg():
        real = real.resolve_neg()
    if imag.is_neg():
        imag = imag.resolve_neg()
    if real.numel():
        raw = torch.view_as_real(out)
        cv3_pack_complex_f32[(triton.cdiv(real.numel(), 256),)](
            real,
            imag,
            raw,
            real.size(2),
            real.size(1),
            real.numel(),
            *real.stride(),
            *imag.stride(),
            *raw.stride()[:-1],
            BLOCK=256,
        )
    return out


@triton.jit
def cv3_r2c16_f32(
    X, TABLE, Y, F, BATCH_STRIDE, FRAME_STRIDE, S, SCALE, BLOCK: tl.constexpr
):
    # Each program emits BLOCK consecutive Fourier-bin values.
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = tl.program_id(1)
    n = tl.arange(0, 16)
    base = (p // 9) * FRAME_STRIDE + b * BATCH_STRIDE
    x = tl.load(X + base[:, None] + n[None, :] * S, (p[:, None] < 9 * F), 0.0)
    phase = ((p % 9)[:, None] * n[None, :]) % 16
    real = tl.sum(x * tl.load(TABLE + phase), 1)
    imag = -tl.sum(x * tl.load(TABLE + 16 + phase), 1)
    o = (p + b * F * 9) * 2
    tl.store(Y + o, real * SCALE, p < 9 * F)
    tl.store(Y + o + 1, imag * SCALE, p < 9 * F)


def r2c(x, dim, normalization, onesided):
    if x.is_neg():
        x = x.resolve_neg()
    require(
        x.is_cuda
        and x.ndim == 3
        and x.size(-1) == 16
        and x.dtype == torch.float32
        and list(dim) in ([2], [-1])
        and onesided,
        "Expected one-sided HiFT 16-point real transform",
    )
    b, f, _ = x.shape
    y = torch.empty((b, f, 9), device=x.device, dtype=torch.complex64)
    cv3_r2c16_f32[(triton.cdiv(f * 9, 64), b)](
        x,
        _TABLES[x.device],
        torch.view_as_real(y),
        f,
        *x.stride(),
        scale(normalization),
        BLOCK=64,
    )
    return y


@triton.jit
def cv3_c2r16_f32(
    X, TABLE, Y, F, BATCH_STRIDE, FRAME_STRIDE, S, SCALE, BLOCK: tl.constexpr
):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    b = tl.program_id(1)
    k = tl.arange(0, 16)
    base = (p // 16) * FRAME_STRIDE + b * BATCH_STRIDE
    inp = X + base[:, None] + k[None, :] * S
    valid = (p[:, None] < 16 * F) & (k[None, :] <= 8)
    re = tl.load(inp, valid, 0.0)
    # DC and Nyquist bins have no imaginary component in the Hermitian completion.
    im = tl.load(inp + 1, valid & (k[None, :] > 0) & (k[None, :] < 8), 0.0)
    phase = ((p % 16)[:, None] * k[None, :]) % 16
    gain = tl.where((k > 0) & (k < 8), 2.0, 1.0)
    term = re * tl.load(TABLE + phase) - im * tl.load(TABLE + 16 + phase)
    y = tl.sum(term * gain[None, :], 1)
    tl.store(Y + b * F * 16 + p, y * SCALE, p < 16 * F)


def c2r(x, dim, normalization, last_dim_size):
    if x.is_neg():
        x = x.resolve_neg()
    require(
        x.is_cuda
        and x.ndim == 3
        and x.size(-1) == 9
        and not x.is_conj()
        and x.dtype == torch.complex64
        and list(dim) in ([2], [-1])
        and last_dim_size == 16,
        "Expected one-sided HiFT 16-point inverse transform",
    )
    b, f, _ = x.shape
    raw = torch.view_as_real(x)
    y = torch.empty((b, f, 16), device=x.device, dtype=torch.float32)
    cv3_c2r16_f32[(triton.cdiv(f * 16, 64), b)](
        raw, _TABLES[x.device], y, f, *raw.stride()[:-1], scale(normalization), BLOCK=64
    )
    return y


@triton.jit
def cv3_batched_matvec(
    A,
    B,
    O,
    M,
    BA,
    MA,
    KA,
    BB,
    KB,
    K: tl.constexpr,
    W: tl.constexpr,
    ROWS: tl.constexpr,
    FP64: tl.constexpr,
):
    m = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    b = tl.program_id(1)
    k = tl.arange(0, W)
    a = tl.load(
        A + b * BA + m[:, None] * MA + k[None, :] * KA,
        (m[:, None] < M) & (k[None, :] < K),
        0.0,
    )
    vec = tl.load(B + b * BB + k * KB, k < K, 0.0)
    if FP64:
        vals = tl.sum(a * vec[None, :], 1)
    else:
        vals = tl.sum(a.to(tl.float32) * vec[None, :].to(tl.float32), 1)
    tl.store(O + b * M + m, vals, m < M)


def matvec(a, b):
    require(
        a.ndim == b.ndim == 3
        and a.is_cuda
        and a.device == b.device
        and a.dtype == b.dtype
        and a.dtype in (torch.float64, torch.float16)
        and tuple(b.shape) == (a.size(0), a.size(2), 1),
        "Expected HiFT batched matvec",
    )
    if a.is_neg():
        a = a.resolve_neg()
    if b.is_neg():
        b = b.resolve_neg()
    batch, m, k = a.shape
    y = torch.empty((batch, m, 1), device=a.device, dtype=a.dtype)
    if not y.numel():
        return y
    rows = 64 if k <= 16 else 4
    cv3_batched_matvec[(triton.cdiv(m, rows), batch)](
        a,
        b,
        y,
        m,
        *a.stride(),
        *b.stride()[:2],
        K=k,
        W=triton.next_power_of_2(k),
        ROWS=rows,
        FP64=(a.dtype == torch.float64),
    )
    return y


KERNELS = {
    "complex": pack_complex,
    "complex.out": pack_complex,
    "_fft_r2c": r2c,
    "_fft_c2r": c2r,
    "bmm": matvec,
}
