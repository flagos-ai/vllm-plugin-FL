# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""DSV4 Pro P4. Enumerate all M=1..1024 vendor routes before testing the ID8 domain."""

try:
    from triton.backends.metax.compiler import MACAOptions
    from triton.experimental.tle import language as tle_async

    _flags = MACAOptions.__dataclass_fields__
    _async = all(
        name in _flags
        for name in (
            "single_shared_pipeline",
            "single_shared_async",
            "stream_shared_mma",
            "pipeline_load_num",
            "pipeline",
        )
    )
except (ImportError, AttributeError):
    from triton import language as tle_async

    _async = False
import torch
import triton
import triton.language as tl

PROJECTIONS = ((384, 7168), (2048, 7168), (7168, 2048), (1536, 8192), (7168, 768))


@triton.jit
def dsv4_dense_w8a8_kernel(
    A,
    W,
    SA,
    SW,
    C,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EXACT_M: tl.constexpr,
    MODE: tl.constexpr,
    REUSE_W: tl.constexpr,
):
    # W is already the transposed view of a contiguous [N,K] int8 tensor.
    pid = tl.program_id(0)
    if REUSE_W:
        # Adjacent workgroups consume the same W tile on different M blocks.
        mi = pid % tl.cdiv(M, BM) * BM + tl.arange(0, BM)
        ni = pid // tl.cdiv(M, BM) * BN + tl.arange(0, BN)
    else:
        mi = pid // (N // BN) * BM + tl.arange(0, BM)
        ni = pid % (N // BN) * BN + tl.arange(0, BN)
    ki = tl.arange(0, BK)
    row = mi
    if not EXACT_M:
        row = tl.where(mi < M, mi, 0)
    ap = A + row[:, None] * K + ki[None, :]
    wp = W + ni[:, None] * K + ki[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    if MODE == 1:
        for i in tl.static_range(K // BK):
            a = tl.load(ap + i * BK)
            w = tl.load(wp + i * BK)
            acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
    elif MODE == 2:
        bp = W + ni[None, :] * K + ki[:, None]
        for i in range(K // BK):
            a = tle_async.load(ap, is_async=True)
            w = tle_async.load(bp, is_async=True)
            acc = tl.dot(a, w, acc, out_dtype=tl.int32)
            ap += BK
            bp += BK
    else:
        for i in range(K // BK):
            a = tl.load(ap + i * BK)
            w = tl.load(wp + i * BK)
            acc = tl.dot(a, tl.trans(w), acc, out_dtype=tl.int32)
    sa = tl.load(SA + row)
    sw = tl.load(SW + ni)
    dot = acc.to(tl.float32)
    out = dot * (sa[:, None] * sw[None, :])
    cp = C + mi[:, None] * N + ni[None, :]
    if EXACT_M:
        tl.store(cp, out.to(tl.bfloat16))
    else:
        tl.store(cp, out.to(tl.bfloat16), mi[:, None] < M)


def try_dense(configs, dtype, a, w, sa, sw, bias=None, azp_adj=None, azp=None):
    """Return None for the normal vendor path. An empty allowlist disables all dispatch."""
    if (
        dtype != torch.bfloat16
        or bias is not None
        or azp_adj is not None
        or azp is not None
    ):
        return None
    if any(not isinstance(t, torch.Tensor) or t.ndim != 2 for t in (a, w, sa, sw)):
        return None
    m, k = a.shape
    n = w.shape[1]
    config = configs.get((m, k, n))
    if (
        config is None
        or (k, n) not in PROJECTIONS
        or not 1 <= m <= 8192
        or not a.is_cuda
        or a.device.index != torch.cuda.current_device()
        or any(t.device != a.device for t in (w, sa, sw))
        or any(
            t.layout != torch.strided or t.is_neg() or t._is_zerotensor()
            for t in (a, w, sa, sw)
        )
        or a.dtype != torch.int8
        or w.dtype != torch.int8
        or sa.dtype != torch.float32
        or sw.dtype != torch.float32
        or w.shape != (k, n)
        or w.stride() != (1, k)
        or not a.is_contiguous()
        or sa.shape != (m, 1)
        or sw.shape != (n, 1)
        or not sa.is_contiguous()
        or not sw.is_contiguous()
    ):
        return None
    bm, bn, bk, warps, stages, reuse_w, mode = config
    if k % bk or n % bn or reuse_w not in (0, 1) or mode not in (0, 1, 2):
        return None
    c = torch.empty((m, n), dtype=dtype, device=a.device)
    grid = (triton.cdiv(m, bm) * (n // bn),)
    options = {}
    if mode == 2:
        options = dict(
            pipeline="basic",
            pipeline_load_num=2,
            single_shared_pipeline=True,
            single_shared_async=True,
            stream_shared_mma=1,
        )
    dsv4_dense_w8a8_kernel[grid](
        a,
        w,
        sa,
        sw,
        c,
        m,
        k,
        n,
        bm,
        bn,
        bk,
        m % bm == 0,
        mode,
        reuse_w,
        num_warps=warps,
        num_stages=stages,
        **options,
    )
    return c


SCHEMA = (
    "vllm::mctlassEx_w8a8_scaled_mm_azp(ScalarType out_dtype, Tensor a, Tensor b, "
    "Tensor scale_a, Tensor scale_b, Tensor? bias=None, Tensor? azp_adj=None, "
    "Tensor? azp=None) -> Tensor"
)


def install(configs):
    """Call once per worker before graph capture. Retain the returned library for its lifetime."""
    from vllm_metax.model_executor.layers.quantization import (
        _python_api_ops,  # noqa: F401
    )

    from vllm import _custom_ops  # noqa: F401

    packet = torch.ops.vllm.mctlassEx_w8a8_scaled_mm_azp.default
    if str(packet._schema) != SCHEMA:
        raise RuntimeError(f"Unexpected dense GEMM ABI {packet._schema}")
    approved = {}
    for (m, k, n), config in configs.items():
        bm, bn, bk, warps, stages, reuse_w, mode = config
        if (
            (k, n) not in PROJECTIONS
            or not 1 <= m <= 1024
            or (
                mode == 2
                and (not _async or (bm, bn, bk, warps, stages) != (128, 128, 128, 4, 2))
            )
            or (mode == 1 and k != 384)
            or bm not in (16, 32, 64, 128)
            or bn not in (16, 32, 64, 128, 256)
            or bk not in (32, 64, 128, 256)
            or n % bn
            or k % bk
            or warps not in (1, 2, 4, 8)
            or stages not in (1, 2, 3, 4)
            or reuse_w not in (0, 1)
            or mode not in (0, 1, 2)
        ):
            raise ValueError(f"Unsupported dense config {(m, k, n)} {config}")
        approved[m, k, n] = tuple(config)
    if not approved:
        return None
    select = torch._C.DispatchKey.BackendSelect

    def dispatch(
        keys, out_dtype, a, b, scale_a, scale_b, bias=None, azp_adj=None, azp=None
    ):
        args = (out_dtype, a, b, scale_a, scale_b, bias, azp_adj, azp)
        if (
            a.ndim != 2
            or b.ndim != 2
            or (a.shape[0], a.shape[1], b.shape[1]) not in approved
        ):
            return packet.redispatch(keys.remove(select), *args)
        if (a.shape[0], a.shape[1], b.shape[1]) in _SPEED_CONFIGS:
            candidate = try_speed(_SPEED_CONFIGS, *args)
        else:
            candidate = try_dense(approved, *args)
        if candidate is not None:
            return candidate
        return packet.redispatch(keys.remove(select), *args)

    library = torch.library.Library("vllm", "IMPL", "BackendSelect")
    library.impl("mctlassEx_w8a8_scaled_mm_azp", dispatch, with_keyset=True)
    return library


@triton.jit
def dsv4_dense_speed_i8(
    A,
    W,
    SA,
    SW,
    C,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ORDER: tl.constexpr,
    MODE: tl.constexpr,
    UNROLL: tl.constexpr,
):
    # Specialize only fully tiled measured shapes. No weight packing or copies.
    pid = tl.program_id(0)
    if ORDER == 0:
        rm = pid // (N // BN) * BM + tl.arange(0, BM)
        rn = pid % (N // BN) * BN + tl.arange(0, BN)
    elif ORDER == 1:
        rm = pid % (M // BM) * BM + tl.arange(0, BM)
        rn = pid // (M // BM) * BN + tl.arange(0, BN)
    else:
        group_size: tl.constexpr = 4 * (N // BN)
        block_m = (pid // group_size) * 4 + pid % 4
        rm = block_m * BM + tl.arange(0, BM)
        rn = ((pid % group_size) // 4) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    ap = A + rm[:, None] * K + rk[None, :]
    wp = W + rn[:, None] * K + rk[None, :]
    if MODE == 0:
        dot = tl.zeros((BM, BN), tl.int32)
        for i in range(K // (BK * UNROLL)):
            for j in tl.static_range(UNROLL):
                off = (i * UNROLL + j) * BK
                x = tl.load(ap + off)
                weight = tl.load(wp + off)
                dot = tl.dot(x, tl.trans(weight), dot, out_dtype=tl.int32)
    else:
        # Compute W[N,K] @ A[M,K].T. Transpose the register tile or transpose
        # store indices, never materialize an intermediate matrix.
        rev = tl.zeros((BN, BM), tl.int32)
        for i in range(K // (BK * UNROLL)):
            for j in tl.static_range(UNROLL):
                off = (i * UNROLL + j) * BK
                weight = tl.load(wp + off)
                x = tl.load(ap + off)
                rev = tl.dot(weight, tl.trans(x), rev, out_dtype=tl.int32)
        if MODE == 1:
            dot = tl.trans(rev)
    sa = tl.load(SA + rm)
    sw = tl.load(SW + rn)
    if MODE == 2:
        dst = C + rm[None, :] * N + rn[:, None]
        out = rev.to(tl.float32) * (sa[None, :] * sw[:, None])
        tl.store(dst, out.to(tl.bfloat16))
    else:
        dst = C + rm[:, None] * N + rn[None, :]
        out = dot.to(tl.float32) * (sa[:, None] * sw[None, :])
        tl.store(dst, out.to(tl.bfloat16))


P4 = {
    (1024, 7168, 2048): (128, 128, 128, 4, 1, 0, 0),
    (1024, 2048, 7168): (64, 128, 128, 4, 2, 1, 0),
    (1024, 384, 7168): (64, 128, 128, 4, 2, 1, 0),
    (512, 1536, 8192): (64, 128, 128, 4, 2, 1, 0),
}


def try_speed(configs, dtype, a, w, sa, sw, bias=None, azp_adj=None, azp=None):
    if (
        dtype != torch.bfloat16
        or bias is not None
        or azp_adj is not None
        or azp is not None
        or any(not isinstance(t, torch.Tensor) or t.ndim != 2 for t in (a, w, sa, sw))
    ):
        return None
    m, k = a.shape
    n = w.shape[1]
    cfg = configs.get((m, k, n))
    if (
        cfg is None
        or (m, k, n) not in P4
        or w.shape != (k, n)
        or not a.is_cuda
        or torch.cuda.current_device() != a.device.index
        or not a.is_contiguous()
        or w.stride() != (1, k)
        or a.dtype != torch.int8
        or w.dtype != torch.int8
        or sa.shape != (m, 1)
        or sw.shape != (n, 1)
        or sa.dtype != torch.float32
        or sw.dtype != torch.float32
        or not sa.is_contiguous()
        or not sw.is_contiguous()
        or any(
            t.layout != torch.strided
            or t.device != a.device
            or t.is_neg()
            or t._is_zerotensor()
            for t in (a, w, sa, sw)
        )
    ):
        return None
    bm, bn, bk, warps, stages, order, mode, unroll = cfg
    if (
        m % bm
        or n % bn
        or k % (bk * unroll)
        or (order == 2 and (m // bm) % 4)
        or mode not in (0, 1, 2)
        or order not in (0, 1, 2)
    ):
        return None
    c = torch.empty((m, n), device=a.device, dtype=dtype)
    dsv4_dense_speed_i8[(m // bm * (n // bn),)](
        a,
        w,
        sa,
        sw,
        c,
        m,
        k,
        n,
        bm,
        bn,
        bk,
        order,
        mode,
        unroll,
        num_warps=warps,
        num_stages=stages,
    )
    return c


_SPEED_CONFIGS = {
    (512, 1536, 8192): (128, 128, 128, 4, 1, 1, 1, 1),
    (1024, 384, 7168): (64, 128, 128, 4, 1, 1, 0, 3),
    (1024, 2048, 7168): (128, 128, 128, 4, 1, 1, 1, 1),
    (1024, 7168, 2048): (128, 64, 128, 4, 2, 1, 1, 1),
}
