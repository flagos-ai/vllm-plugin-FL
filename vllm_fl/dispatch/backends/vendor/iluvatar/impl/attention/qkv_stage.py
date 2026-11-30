"""Bounded per-call staging; all context arithmetic still uses device SEQ."""
import torch
from .pack_qkv import pack_qkv
from .qkv_kernel import _prefill_qkv_staged_kernel
from .launch_cache import BoundedLauncher

pack_qkv = BoundedLauncher(pack_qkv)
_prefill_qkv_staged_kernel = BoundedLauncher(_prefill_qkv_staged_kernel)

SCRATCH_BUDGET = 256 * 1024 * 1024
MIN_STAGING_CONTEXT = 4096
Q_BUCKET = 256
# Staging adds a fixed host cost (extra pack launch + arena); the real dispatcher
# requires enough attention work (query tokens x staged context) to repay it.
MIN_STAGING_WORK = 3 * 2**20


def _query_capacity(num_tokens):
    return ((num_tokens + Q_BUCKET - 1) // Q_BUCKET) * Q_BUCKET


def prefill_context_bound(common, num_decodes):
    """Read an existing CPU upper bound, never the lazy CPU length property."""
    fallback = common.max_seq_len
    upper = getattr(common, 'seq_lens_cpu_upper_bound', None)
    if (isinstance(upper, torch.Tensor) and upper.device.type == 'cpu'
            and upper.ndim == 1 and upper.dtype in (torch.int32, torch.int64)
            and 0 <= num_decodes < common.num_reqs <= upper.shape[0]):
        lengths = upper[num_decodes:common.num_reqs].tolist()
        if lengths and min(lengths) > 0:
            return min(fallback, max(lengths))
    return fallback


def staging_plan(num_tokens, num_seqs, table_width, context_bound):
    """Return capacity and staged sides using only host scalar metadata."""
    if num_seqs <= 0 or num_tokens // num_seqs < 256 or table_width <= 0:
        return None
    bound = table_width * 16
    if context_bound is not None:
        if type(context_bound) is not int or context_bound <= 0:
            return None
        bound = min(bound, context_bound)
    if bound < MIN_STAGING_CONTEXT:
        return None
    capacity = ((bound + 255) // 256) * 256
    q_bytes = 2 * (_query_capacity(num_tokens) + 32) * 8 * 128 * 2
    side_bytes = num_seqs * 2 * capacity * 128 * 2
    if q_bytes + 2 * side_bytes <= SCRATCH_BUDGET:
        return capacity, True, True, q_bytes + 2 * side_bytes
    if q_bytes + side_bytes <= SCRATCH_BUDGET:
        return capacity, True, False, q_bytes + side_bytes
    return None


def staged_attention(q, k, v, out, cu, seq, bt, scale, context_bound=None, min_work=0):
    # The parent dispatcher checks the full v3 feature/dtype/stride contract.
    # These extra guards cover the staging/output layouts and 32-bit offsets.
    if (q.shape[1:] != (16, 128) or k.shape[1:] != (16, 2, 128)
            or v.shape != k.shape or bt.stride(1) != 1 or out.stride(2) != 1
            or seq.stride(0) != 1 or cu.stride(0) != 1
            or q.shape[0] * max(q.stride(0), out.stride(0)) >= 2**31):
        return None
    plan = staging_plan(q.shape[0], seq.shape[0], bt.shape[1], context_bound)
    if plan is None:
        return None
    capacity, stage_k, stage_v, _ = plan
    if q.shape[0] * capacity < min_work:
        return None
    query_capacity = _query_capacity(q.shape[0])
    q_elements = 2 * (query_capacity+32) * 8 * 128
    side_elements = seq.shape[0] * 2 * capacity * 128
    arena = torch.empty(plan[3]//2, device=q.device, dtype=q.dtype)
    q_view = arena.as_strided((2,(query_capacity+32)*8,128),((query_capacity+32)*8*128,128,1),0)
    shape = (seq.shape[0],2,capacity,128)
    strides = (2*capacity*128,capacity*128,128,1)
    k_view = arena.as_strided(shape,strides,q_elements)
    v_view = arena.as_strided(shape,strides,q_elements+side_elements) if stage_v else v
    pack_qkv[(query_capacity+32+seq.shape[0]*(capacity//16), 2)](
        q,k,v,arena,bt,seq,scale,q.stride(0),q.stride(1),
        k.stride(0),k.stride(1),k.stride(2),v.stride(0),v.stride(1),v.stride(2),bt.stride(0),
        T=q.shape[0],Q_CAP=query_capacity,CAP=capacity,N=seq.shape[0],V_STAGED=stage_v,num_warps=4,num_stages=1)
    _prefill_qkv_staged_kernel[(q.shape[0]//32+seq.shape[0], 2)](
        q_view,k_view,v_view,out,bt,seq,cu,scale,seq.shape[0],q.stride(0),q.stride(1),out.stride(0),out.stride(1),
        k.stride(0),k.stride(1),k.stride(2),v.stride(0),v.stride(1),v.stride(2),bt.stride(0),
        G=8,D=128,BS=16,BLOCK_Q=32,BLOCK_M=256,TILE=256,PAGE_MODE=1,I64=False,num_warps=16,num_stages=1,
        PACKED=True,PRESCALE=True,QMASK=False,SCALAR_BASE=True,QSTRIDE=False,
        Q_PACK_STRIDE=(query_capacity+32)*8*128,K_STAGED=stage_k,V_STAGED=stage_v,KV_CAP=capacity,KV_HEADS=2)
    return out
