# SPDX-License-Identifier: Apache-2.0
"""Worker-local, eager-only SWA. Attach a ticket to the actual SWA block table, separate from global."""
import re
import weakref
from .policy64 import FULL
from .policy64 import ensure
from .checks_swa import layout_swa
TAG='_honor_mimo_swa_ticket'
_by_builder={}
ALLOWED=set(range(48))-set(FULL)

def annotate(bld,cm,m,invariant,capture,inspect_metadata):
    group=id(bld)
    _by_builder.pop(group,None)
    if capture or m.max_query_len<8192:return
    try:
        b,r=inspect_metadata(bld,cm,m,invariant,capture)
        ids=[int(x)for name in bld.layer_names for x in re.findall(r'(?:^|\.)layers\.(\d+)\.',name)]
        if not ids or not set(ids)<=ALLOWED or len(set(ids))!=len(ids):r='layer_ids'
        t=dict(b=b,reason=r,m=weakref.ref(m),ids=ids,hits=0,key=group)
        _by_builder[group]=t
        setattr(m.block_table,TAG,t)
    except (RuntimeError,TypeError,KeyError,ValueError,IndexError,AttributeError):
        _by_builder.pop(group,None)

def ticket(kw,grid):
    try:
        t=getattr(kw['block_tables_ptr'],TAG,None)
        if t is None or t is not _by_builder.get(t["key"]):return None,'untagged'
        b=t['b']
        if t['reason']!='split':return None,t['reason']
        m=t['m']()
        if m is None or t['hits']>=len(t['ids']) or (kw['block_tables_ptr'] is not m.block_table
                or kw['seq_lens_ptr'] is not m.seq_lens or kw['query_start_len_ptr'] is not m.query_start_loc):
            return None,'expired'
        sink=kw.get('sink_ptr')
        if sink is None or tuple(sink.shape)!=(8,) or sink.stride(0)!=1 or sink.device!=kw['query_ptr'].device or str(sink.dtype)!='torch.bfloat16' or sink.data_ptr()%16:
            return None,'sink'
        a=kw['output_ptr'].data_ptr()
        if sink.data_ptr()<a+b.total*2048 and sink.data_ptr()+16>a:return None,'sink_alias'
        return t,layout_swa(b,kw,grid)
    except (RuntimeError,TypeError,KeyError,IndexError,ValueError,AttributeError):return None,'invalid'

class Slide:
    def __init__(self, rank):
        from vllm_fl.dispatch import resolve_op

        self.fn = resolve_op("mimo_swas")

    def call(self, raw, grid, kw):
        import torch

        if torch.cuda.is_current_stream_capturing() or kw["query_ptr"].shape[0] < 8192:
            return raw(**kw)
        record, why = ticket(kw, grid)
        if why != "split":
            return raw(**kw)
        record["hits"] += 1
        return self.fn(grid, **kw)
