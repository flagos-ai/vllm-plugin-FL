import triton
import triton.language as tl

@triton.jit
def fused_gate_up(A, B, U, C, M, stride_bn, K: tl.constexpr, H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    gm = tl.cdiv(M, BM)
    gn = tl.cdiv(H, BN)
    width = GROUP_M * gn
    group = pid // width
    first = group * GROUP_M
    size = tl.minimum(gm - first, GROUP_M)
    pm = first + pid % width % size
    pn = pid % width // size
    rm = pm * BM + tl.arange(0, BM)
    am = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rk = tl.arange(0, BK)
    ap = A + am[:, None] * K + rk[None, :]
    rn = pn * BN + tl.arange(0, BN)
    gp = B + rn[None, :] * K + rk[:, None]
    uptr = U + rn[None, :] * K + rk[:, None]
    gate_acc = tl.zeros((BM, BN), tl.float32)
    up_acc = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // BK):
        a = tl.load(ap)
        g = tl.load(gp)
        u = tl.load(uptr)
        gate_acc = tl.dot(a, g, gate_acc, out_dtype=tl.float32, input_precision=None)
        up_acc = tl.dot(a, u, up_acc, out_dtype=tl.float32, input_precision=None)
        ap += BK
        gp += BK
        uptr += BK
    gate = gate_acc.to(C.dtype.element_ty).to(tl.float32)
    up = up_acc.to(C.dtype.element_ty).to(tl.float32)
    value = gate * tl.sigmoid(gate) * up
    rn = pn * BN + tl.arange(0, BN)
    tl.store(C + rm[:, None] * H + rn[None, :], value.to(C.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < H))

@triton.jit
def activation_reference(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex % 6144
    x1 = xindex // 6144
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 12288 * x1), xmask).to(tl.float32)
    tmp5 = tl.load(in_ptr0 + (6144 + x0 + 12288 * x1), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.sigmoid(tmp1)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp6 = tmp4 * tmp5
    tl.store(out_ptr0 + x2, tmp6, xmask)
