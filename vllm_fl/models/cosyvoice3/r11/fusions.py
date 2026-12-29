# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Optional DiT adaptive normalization and HiFT Snake fusions for the traced FP16 graph."""

import torch
import triton
import triton.language as tl

from .audio import require


@triton.jit
def cv3_hift_snake(X, A, Y, N, W, C, EPS, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c = (off // W) % C
    alpha = tl.load(A + c)
    x = tl.load(X + off, off < N, 0.0).to(tl.float32)
    trig = tl.sin(x * alpha)
    y = x + (1.0 / (alpha + EPS)) * (trig * trig)
    tl.store(Y + off, y, off < N)


def snake(self, x):
    x = (x.resolve_neg() if x.is_neg() else x).contiguous()
    a = self.alpha.resolve_neg() if self.alpha.is_neg() else self.alpha
    require(
        not self.alpha_logscale
        and x.is_cuda
        and x.device == a.device
        and x.ndim == 3
        and x.size(1) == a.numel()
        and x.dtype == torch.float16
        and a.dtype == torch.float32
        and a.is_contiguous()
        and x.is_contiguous(),
        "Unexpected HiFT Snake input",
    )
    y = torch.empty_like(x, dtype=torch.float32)
    cv3_hift_snake[(triton.cdiv(x.numel(), 512),)](
        x, a, y, x.numel(), x.size(2), x.size(1), float(self.no_div_by_zero), BLOCK=512
    )
    return y


@triton.jit
def cv3_dit_adaptive_layer_norm(
    X, E, ATTN, NEXT_X, NORM, LENGTH, EPS, MODE: tl.constexpr, WIDTH: tl.constexpr
):
    # MODE=0 normalizes x for attention. MODE=1 applies attention gating and
    # normalizes the rounded residual. MODE=2 is the final two-way modulation.
    row = tl.program_id(0)
    batch = row // LENGTH
    j = tl.arange(0, WIDTH)
    off = row * WIDTH + j
    x = tl.load(X + off).to(tl.float32)
    if MODE == 2:
        scale = tl.load(E + batch * 2 * WIDTH + j)
        shift = tl.load(E + (batch * 2 + 1) * WIDTH + j)
    elif MODE == 1:
        gate = tl.load(E + (batch * 6 + 2) * WIDTH + j).to(tl.float32)
        attn = tl.load(ATTN + off).to(tl.float32)
        rounded = (attn * gate).to(tl.float16).to(tl.float32)
        x = (x + rounded).to(tl.float16).to(tl.float32)
        tl.store(NEXT_X + off, x)
        shift = tl.load(E + (batch * 6 + 3) * WIDTH + j)
        scale = tl.load(E + (batch * 6 + 4) * WIDTH + j)
    else:
        shift = tl.load(E + (batch * 6) * WIDTH + j)
        scale = tl.load(E + (batch * 6 + 1) * WIDTH + j)
    centered = x - tl.sum(x, 0) / WIDTH
    variance = tl.sum(centered * centered, 0) / WIDTH
    mod = (scale.to(tl.float32) + 1.0).to(tl.float16).to(tl.float32)
    y = centered * (1.0 / tl.sqrt(variance + EPS)) * mod + shift.to(tl.float32)
    tl.store(NORM + off, y)


@triton.jit
def cv3_dit_residual_gate(X, FF, E, Y, LENGTH, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    batch = row // LENGTH
    j = tl.arange(0, WIDTH)
    idx = row * WIDTH + j
    gate = tl.load(E + (batch * 6 + 5) * WIDTH + j).to(tl.float32)
    skip = tl.load(X + idx).to(tl.float32)
    val = tl.load(FF + idx).to(tl.float32)
    delta = (gate * val).to(tl.float16).to(tl.float32)
    tl.store(Y + idx, skip + delta)


def validate(x, emb, width=6):
    require(
        x.is_cuda
        and x.ndim == 3
        and x.size(2) == 1024
        and x.is_contiguous()
        and emb.is_contiguous()
        and x.dtype == emb.dtype == torch.float16
        and emb.device == x.device
        and tuple(emb.shape) == (x.size(0), 1024 * width),
        f"Unexpected DiT adaptive norm layout or precision {x.shape}/{x.stride()}/{x.dtype} {emb.shape}/{emb.stride()}/{emb.dtype}",
    )


def adaptive(x, emb, eps, mode=0, attn=None):
    require(
        torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.float16,
        "Expected FP16 autocast at all consumers of DiT normalized outputs",
    )
    validate(x, emb, 2 if mode == 2 else 6)
    if mode == 1:
        require(
            attn.is_contiguous()
            and x.shape == attn.shape
            and x.dtype == attn.dtype
            and x.device == attn.device,
            "Unexpected attention activation",
        )
    # The original fused kernel computes mean, variance and modulation in FP32.
    # Only the output pointer changes type, replacing the immediate cast by linear.
    original_x = x
    if x.is_neg():
        x = x.resolve_neg()
    if emb.is_neg():
        emb = emb.resolve_neg()
    if mode == 1 and attn.is_neg():
        attn = attn.resolve_neg()
    out = torch.empty_like(x)
    residual = torch.empty_like(x) if mode == 1 else original_x
    cv3_dit_adaptive_layer_norm[(x.size(0) * x.size(1),)](
        x,
        emb,
        attn if mode == 1 else x,
        residual,
        out,
        x.size(1),
        float(eps),
        MODE=mode,
        WIDTH=1024,
    )
    return residual, out


def gated(x, ff, emb):
    validate(x, emb)
    if x.is_neg():
        x = x.resolve_neg()
    if ff.is_neg():
        ff = ff.resolve_neg()
    if emb.is_neg():
        emb = emb.resolve_neg()
    require(
        ff.is_contiguous()
        and x.shape == ff.shape
        and x.dtype == ff.dtype
        and ff.device == x.device,
        "Unexpected DiT FF output",
    )
    y = torch.empty_like(x)
    cv3_dit_residual_gate[(x.size(0) * x.size(1),)](
        x, ff, emb, y, x.size(1), WIDTH=1024
    )
    return y


def block(self, x, t, mask=None, rope=None):
    # The convolutional positional encoder emits BCT transposed to BTC.
    x = x.contiguous()
    an = self.attn_norm
    require(
        not an.norm.elementwise_affine and not self.ff_norm.elementwise_affine,
        "DiTBlock must use non-affine normalization",
    )
    embedding = an.linear(an.silu(t))
    _, norm = adaptive(x, embedding, an.norm.eps)
    attn = self.attn(x=norm, mask=mask, rope=rope)
    updated, ff_norm = adaptive(x, embedding, self.ff_norm.eps, 1, attn)
    return gated(updated, self.ff(ff_norm), embedding)


def final(self, x, emb):
    require(not self.norm.elementwise_affine, "Expected non-affine normalization")
    embedding = self.linear(self.silu(emb))
    return adaptive(x, embedding, self.norm.eps, 2)[1]
