"""Two dimensional S x (head*D) segmented attention reduction."""
from vllm.triton_utils import tl,triton
from vllm.v1.attention.ops.triton_attention_helpers import find_seq_idx,cdiv_fn
@triton.jit
def reduce_segments(output_ptr,segm_output_ptr,segm_max_ptr,segm_expsum_ptr,seq_lens_ptr,num_seqs,
    num_query_heads:tl.constexpr,out_scale_inv,output_stride_0:tl.int64,output_stride_1:tl.int64,block_table_stride:tl.int64,
    TILE_SIZE:tl.constexpr,HEAD_SIZE:tl.constexpr,HEAD_SIZE_PADDED:tl.constexpr,query_start_len_ptr,BLOCK_Q:tl.constexpr,
    NUM_SEGMENTS_PER_SEQ:tl.constexpr,USE_FP8:tl.constexpr,HEAD_GROUP:tl.constexpr,EXPAND_SCALARS:tl.constexpr,
    FP8_MIN:tl.constexpr=-448.,FP8_MAX:tl.constexpr=448.):
    q=tl.program_id(0)
    starts=tl.load(query_start_len_ptr+q);ends=tl.load(query_start_len_ptr+q+1)
    if (starts==q)&(ends==q+1):
        seq=q
    else:
        seq=find_seq_idx(query_start_len_ptr,q,num_seqs,BLOCK_Q,False)
    length=tl.load(seq_lens_ptr+seq)
    if (NUM_SEGMENTS_PER_SEQ==4) and (TILE_SIZE==16):
        if length>144:active=4
        else:
            tiles=cdiv_fn(length,4*TILE_SIZE)
            active=cdiv_fn(length,tiles*TILE_SIZE)
    else:
        tiles=tl.where((num_seqs>24)&(length<=8192),cdiv_fn(length,4*TILE_SIZE),cdiv_fn(length,NUM_SEGMENTS_PER_SEQ*TILE_SIZE))
        active=cdiv_fn(length,tiles*TILE_SIZE)
    s=tl.arange(0,NUM_SEGMENTS_PER_SEQ)
    hd=tl.arange(0,HEAD_GROUP*HEAD_SIZE_PADDED)
    head=tl.program_id(1)*HEAD_GROUP+hd//HEAD_SIZE_PADDED
    dim=hd%HEAD_SIZE_PADDED
    valid=(s[:,None]<active)&(head[None,:]<num_query_heads)
    if EXPAND_SCALARS:
        h=tl.program_id(1)*HEAD_GROUP+tl.arange(0,HEAD_GROUP)
        scalar=q.to(tl.int64)*(num_query_heads*NUM_SEGMENTS_PER_SEQ)+h[None,:]*NUM_SEGMENTS_PER_SEQ+s[:,None]
        maxima=tl.load(segm_max_ptr+scalar,(s[:,None]<active)&(h[None,:]<num_query_heads),other=float('-inf'))
        overall=tl.max(maxima,axis=0)
        weight=tl.exp(maxima-overall[None,:])
        sums=tl.load(segm_expsum_ptr+scalar,(s[:,None]<active)&(h[None,:]<num_query_heads),other=0.)
        den_h=tl.sum(sums*weight,axis=0)
        exp=tl.broadcast_to(weight.reshape((NUM_SEGMENTS_PER_SEQ,HEAD_GROUP,1)),(NUM_SEGMENTS_PER_SEQ,HEAD_GROUP,HEAD_SIZE_PADDED)).reshape((NUM_SEGMENTS_PER_SEQ,HEAD_GROUP*HEAD_SIZE_PADDED))
        den=tl.broadcast_to(den_h[:,None],(HEAD_GROUP,HEAD_SIZE_PADDED)).reshape((HEAD_GROUP*HEAD_SIZE_PADDED,))
    else:
        scalar=q.to(tl.int64)*(num_query_heads*NUM_SEGMENTS_PER_SEQ)+head[None,:]*NUM_SEGMENTS_PER_SEQ+s[:,None]
        maxima=tl.load(segm_max_ptr+scalar,valid,other=float('-inf'))
        overall=tl.max(maxima,axis=0)
        exp=tl.exp(maxima-overall[None,:])
        sums=tl.load(segm_expsum_ptr+scalar,valid,other=0.)
        den=tl.sum(sums*exp,axis=0)
    offset=q.to(tl.int64)*(num_query_heads*NUM_SEGMENTS_PER_SEQ*HEAD_SIZE_PADDED)+head[None,:]*(NUM_SEGMENTS_PER_SEQ*HEAD_SIZE_PADDED)+s[:,None]*HEAD_SIZE_PADDED+dim[None,:]
    value=tl.load(segm_output_ptr+offset,valid&(dim[None,:]<HEAD_SIZE),other=0.)
    acc=tl.sum(value*exp,axis=0)
    out=tl.where(den==0.,0.,acc/den)
    if USE_FP8:
        out=out*tl.load(out_scale_inv);out=tl.clamp(out,FP8_MIN,FP8_MAX)
    offset=q*output_stride_0+head*output_stride_1+dim
    tl.store(output_ptr+offset,out,(head<num_query_heads)&(dim<HEAD_SIZE))
