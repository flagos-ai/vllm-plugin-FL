# SPDX-License-Identifier: Apache-2.0
"""Pure CPU decisions. No dependency on PyTorch, Triton, hardware, or files."""
from dataclasses import dataclass

PROMPT = 65536
OUTPUT = 1024
LIMIT = 66560
MBT = 16384
PAGE = 64
PAGES = (LIMIT + PAGE - 1) // PAGE
MIN_LONG = 8192
FULL = (0, 5, 11, 17, 23, 29, 35, 41, 47)
Q_STRIDES = ((1536, 192, 1), (1856, 192, 1))
LAUNCH = dict(BLOCK_M=64, BLOCK_Q=8, TILE_SIZE=32, BLOCK_SIZE=64,
              num_warps=4, num_stages=1, HEAD_SIZE_QK=192, HEAD_SIZE_V=128,
              HEAD_SIZE_QK_PADDED=256, HEAD_SIZE_V_PADDED=128,
              num_query_heads=8, num_queries_per_kv=8, NUM_SEGMENTS_PER_SEQ=1,
              SLIDING_WINDOW=0, IS_3D=False, USE_SINKS=False,
              USE_ALIBI_SLOPES=False, USE_ALIBI_SQRT=False, USE_SOFTCAP=False)


@dataclass(frozen=True)
class Batch:
    cu: tuple
    ends: tuple
    pref: tuple
    total: int
    longest: int
    n: int

    @property
    def lengths(self):
        return tuple(y - x for x, y in zip(self.cu, self.cu[1:]))

    @property
    def phase(self):
        if not self.pref:
            return "unknown"
        return ("prefill" if all(self.pref) else
                "mixed" if any(self.pref) else "decode")

    def stats(self):
        rows = [(q,e,p) for q,e,p in zip(self.lengths,self.ends,self.pref) if e >= q > 0]
        return dict(phase=self.phase, active=len(rows), n=self.n, total=self.total,
                    cu=self.cu, ends=self.ends, is_prefilling=self.pref,
                    prefill_q=sum(q for q, e, p in rows if p),
                    decode_q=sum(q for q, e, p in rows if not p),
                    prefill_pairs=sum(q*(2*e-q+1)//2 for q, e, p in rows if p),
                    decode_pairs=sum(q*(2*e-q+1)//2 for q, e, p in rows if not p))


def decide(b, *, enabled=False, prompt_len=PROMPT, max_model_len=LIMIT, mbt=MBT,
           columns=PAGES, table_stride=PAGES, causal=True, cascade=False,
           spec=False, invariant=False, capture=False, mm=False):
    """Return 'split' or a reason for falling back. Only CPU metadata is accepted."""
    if enabled is not True:
        return "disabled"
    if causal is not True or any(x is not False for x in (cascade, spec, invariant, capture, mm)):
        return "semantics"
    if not isinstance(b, Batch) or not all(type(x) is tuple for x in (b.cu, b.ends, b.pref)):
        return "metadata"
    if not all(type(x) is int for x in (prompt_len, max_model_len, mbt, columns,
                                        table_stride, b.n, b.total, b.longest)):
        return "scalar"
    if not (0 < prompt_len <= PROMPT and prompt_len + OUTPUT <= max_model_len <= LIMIT
            and 0 < mbt <= MBT):
        return "config"
    if not (PAGES <= columns <= table_stride and b.n * table_stride < 2**31):
        return "page_capacity"
    if not (1 <= b.n <= 64 and len(b.cu) == b.n + 1 and len(b.ends) == len(b.pref) == b.n):
        return "count"
    if not (all(type(x) is int for x in b.cu + b.ends) and all(type(x) is bool for x in b.pref)):
        return "types"
    if not (0 < b.total <= mbt and b.cu[0] == 0 and b.cu[-1] == b.total):
        return "total"
    if min(b.lengths) <= 0 or max(b.lengths) != b.longest:
        return "offsets_or_padding"
    for q, e, p in zip(b.lengths, b.ends, b.pref):
        if not (q <= e <= max_model_len and (e+PAGE-1)//PAGE <= columns):
            return "context"
        # is_prefilling is authoritative, even for q=1. Do not infer phase from e.
        if p and e > prompt_len:
            return "prompt_bound"
        if not p and (q != 1 or e <= q):
            return "decode_shape"
    if not any(b.pref):
        return "decode"
    if max(q for q, p in zip(b.lengths, b.pref) if p) < MIN_LONG:
        return "short"
    return "split"


def layout_reason(b, kw, grid):
    """Inspect tensor metadata only. Call only after decide() == 'split'."""
    if any(type(kw.get(k)) is not type(v) or kw[k] != v for k, v in LAUNCH.items()):
        return "kernel_flags"
    n, t = b.n, b.total
    if (kw.get('num_seqs') != n or grid != (t // 8 + n, 1)
            or kw.get('sink_ptr') is not None or kw.get('alibi_slopes_ptr') is not None):
        return "grid_or_bias"
    if (type(kw.get("scale")) not in (int, float) or
            not abs(kw["scale"] - 192**-0.5) < 1e-8 or
            type(kw.get('softcap')) not in (int, float) or kw["softcap"] != 0):
        return "scale"
    q, k, v, o, cu, ends, bt = (kw[s + '_ptr'] for s in (
        'query', 'key_cache', 'value_cache', 'output', 'query_start_len', 'seq_lens', 'block_tables'))
    if q.device.type != 'cuda' or any(x.device != q.device for x in (k, v, o, cu, ends, bt)):
        return "device"
    if (any(str(x.dtype) != 'torch.bfloat16' for x in (q, k, v, o)) or
            any(str(x.dtype) != 'torch.int32' for x in (cu, ends, bt))):
        return "dtype"
    if (tuple(q.shape) != (t, 8, 192) or tuple(q.stride()) not in Q_STRIDES
            or tuple(o.shape) != (t, 8, 128) or tuple(o.stride()) != (1024, 128, 1)):
        return "qo_layout"
    if (len(k.shape) != 4 or k.shape[0] < PAGES or tuple(k.shape[1:]) != (64, 1, 192)
            or tuple(v.shape) != (k.shape[0], 64, 1, 128)
            or tuple(k.stride()) != (20480, 320, 320, 1) or v.stride() != k.stride()
            or v.data_ptr() != k.data_ptr() + 192*2):
        return "packed_kv"
    if (tuple(cu.shape) != (n+1,) or tuple(ends.shape) != (n,) or
            cu.stride(0) != 1 or ends.stride(0) != 1 or len(bt.shape) != 2 or
            bt.shape[0] != n or bt.stride(1) != 1 or
            not (PAGES <= bt.shape[1] <= bt.stride(0) and n*bt.stride(0) < 2**31)):
        return "indices"
    strides = {'block_table_stride': bt.stride(0)}
    for name, x in [('query_stride_', q), ('output_stride_', o),
                    ('stride_k_cache_', k), ('stride_v_cache_', v)]:
        for i in range(4 if name.startswith('stride_') else 2):
            strides[name + str(i)] = x.stride(i)
    if any(type(kw.get(s)) is not int or kw[s] != x for s, x in strides.items()):
        return "strides"
    lo, hi = o.data_ptr(), o.data_ptr()+t*1024*2
    for x in (q, k, v, cu, ends, bt):
        sz = 1 + sum((a-1)*d for a, d in zip(x.shape, x.stride()))
        if lo < x.data_ptr()+sz*x.element_size() and hi > x.data_ptr():
            return "alias"
    return "split"


def ensure(condition, detail):
    if not condition:
        raise RuntimeError(str(detail))
