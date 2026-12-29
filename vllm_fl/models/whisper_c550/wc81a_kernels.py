# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SPDX-License-Identifier: Apache-2.0
# Adapted from FlagGems stack/layernorm and FlagGems-sglang
# adfe9cb03f87183233b46317d620b11863b859fd (MetaX paged KV).
# Specialize for C550 audio, with no sliding window or FP8 scaling.
import torch
import triton
import triton.language as tl


@triton.jit
def whisper_transpose_copy_fp16(
    x, y, M: tl.constexpr, N: tl.constexpr, B: tl.constexpr
):
    # Tile the actual FP16 [N,M] storage. Write the transposed tile to [M,N].
    i = tl.program_id(0) * B + tl.arange(0, B)
    j = tl.program_id(1) * B + tl.arange(0, B)
    v = tl.load(
        x + j[:, None] * M + i[None, :],
        mask=(j[:, None] < N) & (i[None, :] < M),
        other=0.0,
    )
    tl.store(
        y + i[:, None] * N + j[None, :],
        tl.trans(v),
        mask=(i[:, None] < M) & (j[None, :] < N),
    )


def transpose(x):
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        whisper_transpose_copy_fp16[(47, 40)](x, out, 1500, 1280, 32, num_warps=4)
    return out


@triton.jit(do_not_specialize=["eps"])
def _fixed_norm(x, y, w, b, mean, rstd, eps):
    row = tl.program_id(0)
    col = tl.arange(0, 2048)
    mask = col < 1280
    offset = row * 1280 + col
    a = tl.load(x + offset, mask, other=0.0).to(tl.float32)
    mu = tl.sum(a, axis=0) / 1280
    delta = a - mu
    var = tl.sum(tl.where(mask, delta * delta, 0.0), axis=0) / 1280
    inv = tl.math.rsqrt(var + eps)
    tl.store(mean + row, mu)
    tl.store(rstd + row, inv)
    scale = 1 if w is None else tl.load(w + col, mask, other=0.0)
    bias = 0 if b is None else tl.load(b + col, mask, other=0.0)
    tl.store(y + offset, delta * inv * scale + bias, mask)


def normalize(x, weight, bias, eps):
    x = x.contiguous()
    y = torch.empty_like(x)
    stats = (*x.shape[:-1], 1)
    mean = torch.empty(stats, device=x.device, dtype=x.dtype)
    rstd = torch.empty_like(mean)
    with torch.cuda.device(x.device):
        _fixed_norm[(x.numel() // 1280,)](
            x,
            y,
            None if weight is None else weight.contiguous(),
            None if bias is None else bias.contiguous(),
            mean,
            rstd,
            eps,
            num_warps=4,
            num_stages=2,
        )
    return y, mean, rstd


@triton.jit
def _write(
    k,
    v,
    kc,
    vc,
    slots,
    pages,
    k0: tl.constexpr,
    k1: tl.constexpr,
    k2: tl.constexpr,
    v0: tl.constexpr,
    v1: tl.constexpr,
    v2: tl.constexpr,
    a0: tl.constexpr,
    a1: tl.constexpr,
    a2: tl.constexpr,
    a3: tl.constexpr,
    b0: tl.constexpr,
    b1: tl.constexpr,
    b2: tl.constexpr,
    b3: tl.constexpr,
    step: tl.constexpr,
    size: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slots + token * step).to(tl.int64)
    if (slot >= 0) & (slot // size < pages):
        col = tl.arange(0, 2048)
        head = col // 64
        lane = col % 64
        mask = col < 1280
        key = tl.load(k + token * k0 + head * k1 + lane * k2, mask, other=0.0)
        value = tl.load(v + token * v0 + head * v1 + lane * v2, mask, other=0.0)
        page = slot // size
        pos = slot % size
        tl.store(kc + page * a0 + pos * a1 + head * a2 + lane * a3, key, mask)
        tl.store(vc + page * b0 + pos * b1 + head * b2 + lane * b3, value, mask)


def cache(key, value, kc, vc, slots):
    if slots.numel():
        with torch.cuda.device(key.device):
            _write[(slots.numel(),)](
                key,
                value,
                kc,
                vc,
                slots,
                kc.shape[0],
                *key.stride(),
                *value.stride(),
                *kc.stride(),
                *vc.stride(),
                slots.stride(0),
                kc.shape[1],
                num_warps=2,
            )
