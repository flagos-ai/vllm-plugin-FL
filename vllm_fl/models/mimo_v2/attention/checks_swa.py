# SPDX-License-Identifier: Apache-2.0
from .policy64 import LAUNCH,PAGES,Q_STRIDES
SW=dict(LAUNCH,SLIDING_WINDOW=128,USE_SINKS=True)
def layout_swa(b, kw, grid):
    """Inspect tensor metadata only. Call only after decide() == 'split'."""
    if any(type(kw.get(k)) is not type(v) or kw[k] != v for k, v in SW.items()):
        return "kernel_flags"
    n, t = b.n, b.total
    if (kw.get('num_seqs') != n or grid != (t // 8 + n, 1)
            or kw.get('sink_ptr') is None or kw.get('alibi_slopes_ptr') is not None):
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
