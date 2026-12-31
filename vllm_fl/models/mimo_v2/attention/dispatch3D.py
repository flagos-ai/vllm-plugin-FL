# SPDX-License-Identifier: Apache-2.0
"""Global BF16 DiffKV, one query per sequence, native 16-way reduction. Bound during MiMo worker initialization."""
import os
from .policy64 import LAUNCH, PAGES
from .policy64 import ensure

FIXED={**LAUNCH,'IS_3D':True,'BLOCK_M':16,'BLOCK_Q':2,'num_warps':2,'NUM_SEGMENTS_PER_SEQ':16}
def reject(kw,grid,window=False):
    if not kw.get('IS_3D') or kw.get('SLIDING_WINDOW')!=(128 if window else 0):return 'not_global_3d'
    expected=dict(FIXED,SLIDING_WINDOW=128,USE_SINKS=True) if window else FIXED
    if any(type(kw.get(k))!=type(v) or kw.get(k)!=v for k,v in expected.items()):return 'signature'
    if kw.get('alibi_slopes_ptr') is not None or (not window and kw.get('sink_ptr') is not None) or kw['softcap']!=0:return 'bias'
    if not abs(kw['scale']-192**-.5)<=1e-8:return 'scale'
    n=kw['num_seqs']
    if type(n)!=int or not 1<=n<=64 or tuple(grid)!=(n//2+n,1,16):return 'grid'
    q,k,v,o,bt,cu,e=(kw[s+'_ptr'] for s in ('query','key_cache','value_cache','output','block_tables','query_start_len','seq_lens'))
    if tuple(q.shape)!=(n,8,192) or tuple(o.shape)!=(n,8,128):return 'head'
    if tuple(q.stride())!=(1536,192,1) or tuple(o.stride())!=(1024,128,1):return 'stride'
    p=k.shape[0]
    if not PAGES<=p or p*20480>=2**31 or tuple(k.shape)!=(p,64,1,192) or tuple(v.shape)!=(p,64,1,128):return 'packed_shape'
    if tuple(k.stride())!=(20480,320,320,1) or v.stride()!=k.stride() or v.data_ptr()!=k.data_ptr()+384:return 'packed_stride'
    if len(bt.shape)!=2 or bt.shape[0]!=n or not PAGES<=bt.shape[1]<=bt.stride(0) or bt.stride(1)!=1:return 'table'
    if kw['block_table_stride']!=bt.stride(0) or n*bt.stride(0)>=2**31:return 'table_stride'
    if tuple(cu.shape)!=(n+1,) or tuple(e.shape)!=(n,) or not cu.is_contiguous() or not e.is_contiguous():return 'sequence'
    for key,x,m in [('query_stride_',q,2),('output_stride_',o,2),('stride_k_cache_',k,4),('stride_v_cache_',v,4)]:
        if any(kw[key+str(i)]!=x.stride(i) for i in range(m)):return 'arg_stride'
    if q.device.type!='cuda' or any(str(x.dtype)!='torch.bfloat16' or x.data_ptr()%16 or x.device!=q.device for x in (q,k,v,o)):return 'dtype'
    if any(str(x.dtype)!='torch.int32' or x.device!=q.device for x in (cu,e,bt)):return 'seq_dtype'
    for key,sz in [('segm_output_ptr',n*8*16*128),('segm_max_ptr',n*8*16),('segm_expsum_ptr',n*8*16)]:
        x=kw[key]
        if x.device!=q.device or str(x.dtype)!='torch.float32' or not x.is_contiguous() or x.numel()<sz:return 'work'
    if window:
        sink=kw.get('sink_ptr')
        if sink is None or str(sink.dtype)!='torch.bfloat16' or sink.device!=q.device or tuple(sink.shape)!=(8,) or sink.stride(0)!=1 or sink.data_ptr()%16:return 'sink'
        def region(t):
            p=t.data_ptr()
            return p,p+t.element_size()*(1+sum((x-1)*s for x,s in zip(t.shape,t.stride())))
        wr=[region(kw[k+'_ptr']) for k in ('output','segm_output','segm_max','segm_expsum')]
        rd=[region(t)for t in (q,k,v,sink,bt,cu,e)]
        if any(a<d and c<b for i,(a,b) in enumerate(wr) for c,d in rd+wr[:i]):return 'alias'
    return None

class Selected:
    def __init__(self,base,rank):
        from vllm_fl.dispatch import resolve_op
        from .slide import Slide
        self.slide=Slide(rank)
        self.sw=False
        self.base=base
        self.fast=resolve_op('mimo_d16')
        self.proved=set()
        self.warmed={}
        self.sig_hash={}
        self.calls={}
        self.rank=int(rank)
        self.arg_names=base.arg_names
    def __getitem__(self,grid):
        raw=self.base[grid]
        def call(*args,**kw):
            if not args and kw.get('IS_3D') is False and kw.get('SLIDING_WINDOW')==128:
                return self.slide.call(raw,grid,kw)
            window=self.sw and kw.get('SLIDING_WINDOW')==128
            if args or not kw.get('IS_3D') or (not window and kw.get('SLIDING_WINDOW')!=0):return raw(*args,**kw)
            count=39 if window else 9
            import torch
            capture=bool(torch.cuda.is_current_stream_capturing())
            why=reject(kw,grid,window)
            bucket=(kw['num_seqs'],window)
            if why:
                obj=raw(**kw)
            else:
                run=lambda **args: self.fast(grid,**args)
                sig=tuple((k,x.data_ptr()%16,str(x.dtype)) if hasattr(x,'data_ptr') else (k,x) for k,x in kw.items())
                if capture:
                    ensure(sig in self.proved and self.warmed.get(bucket,0)>=count,'D16 must match eager warmup before capture')
                if sig in self.proved:obj=run(**kw)
                else:
                    obj=run(**kw)
                    ir=obj.asm['ttgir']
                    ensure('vec = 4,' in ir and 'vec = 16,' in ir and obj.n_spills==0,'unexpected decode codegen')
                    self.proved.add(sig)
                    self.sig_hash[sig]=str(obj.hash)
                ensure(self.sig_hash[sig]==str(obj.hash) and os.getenv('TRITON_DISABLE_SWIZZLE')=='1','changed layout at capture')
                n=kw['num_seqs']
                if not capture:self.warmed[bucket]=self.warmed.get(bucket,0)+1
                self.calls[bucket,capture]=self.calls.get((bucket,capture),0)+1
            return obj
        return call

def install(upstream,rank):
    # This private worker is loaded only by the configured MiMo TP8 deployment.
    main=upstream.kernel_unified_attention_diffkv
    ensure(type(main).__name__=='_C550DiffKVAttentionKernel','missing options wrapper')
    tile=main._kernel
    ensure(type(tile).__name__=='_C550DiffKVDecodeTile' and tile._tile==32 and not tile._reduction,'missing tile wrapper')
    if not isinstance(tile._kernel,Selected):
        ensure('IS_3D' in tile._kernel.arg_names,'unknown launch API')
        tile._kernel=Selected(tile._kernel,rank)
