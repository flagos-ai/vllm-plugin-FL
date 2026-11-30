"""One launch for independent Q packing and selected paged K/V gathers."""
import triton
import triton.language as tl

@triton.jit(do_not_specialize=["T"], do_not_specialize_on_alignment=["T"])
def pack_qkv(Q,K,V,P,BT,SEQ,scale,stride_qt,stride_qh,
             stride_kb,stride_kt,stride_kh,stride_vb,stride_vt,stride_vh,stride_bt,
             T,Q_CAP,CAP,N,V_STAGED:tl.constexpr):
    pid=tl.program_id(0)
    h=tl.program_id(1)
    Q_PROGRAMS=Q_CAP+32
    Q_HEAD=(Q_CAP+32)*8*128
    Q_TOTAL=2*Q_HEAD
    KV_TOTAL=N*2*CAP*128
    if pid<Q_PROGRAMS:
        x=pid*1024+tl.arange(0,1024)
        q_token=x//1024
        group=(x//128)%8
        q_dim=x%128
        value=tl.load(Q+q_token*stride_qt+(h*8+group)*stride_qh+q_dim,mask=q_token<T,other=0.0)
        qk_scale=scale*1.4426950408889634
        value=(value.to(tl.float32)*qk_scale).to(value.dtype)
        tl.store(P+h*Q_HEAD+x,value,mask=x<Q_HEAD)
    else:
        work=pid-Q_PROGRAMS
        s=work//(CAP//16)
        page=work%(CAP//16)
        ctx=tl.load(SEQ+s)
        if page*16>=tl.cdiv(ctx,256)*256:
            return
        block=tl.load(BT+s*stride_bt+page,mask=page*16<ctx,other=0)
        row=tl.arange(0,16)
        dim=tl.arange(0,128)
        token=page*16+row
        valid=token[:,None]<ctx
        destination=(s*2+h)*CAP*128+token[:,None]*128+dim[None,:]
        k=tl.load(K+block*stride_kb+h*stride_kh+row[:,None]*stride_kt+dim[None,:],mask=valid,other=0.0)
        tl.store(P+Q_TOTAL+destination,k)
        if V_STAGED:
            v=tl.load(V+block*stride_vb+h*stride_vh+row[:,None]*stride_vt+dim[None,:],mask=valid,other=0.0)
            tl.store(P+Q_TOTAL+KV_TOTAL+destination,v)
