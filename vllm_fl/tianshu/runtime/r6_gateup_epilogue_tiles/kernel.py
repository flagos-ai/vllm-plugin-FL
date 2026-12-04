# SPDX-License-Identifier: Apache-2.0
"""Original BF16 rounding and SiLU; vary only launch shape and work per CTA."""
import triton
import triton.language as tl
from flag_gems.fused.silu_and_mul import silu_and_mul_kernel as native_activation
_native_silu_scalar=native_activation._scalar_fn

@triton.jit
def tiled(Integer,AS,WS,O,M:tl.constexpr,I:tl.constexpr,ROWS:tl.constexpr,COLS:tl.constexpr):
    rows=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    columns=tl.program_id(1)*COLS+tl.arange(0,COLS)
    valid=(rows[:,None]<M)&(columns[None,:]<I)
    gate_int=tl.load(Integer+rows[:,None]*(2*I)+columns[None,:],valid,other=0)
    up_int=tl.load(Integer+rows[:,None]*(2*I)+I+columns[None,:],valid,other=0)
    asc=tl.load(AS+rows,rows<M,other=0.)
    gs=tl.load(WS+columns,columns<I,other=0.)
    us=tl.load(WS+I+columns,columns<I,other=0.)
    gate=(gate_int.to(tl.float32)*asc[:,None]*gs[None,:]).to(tl.bfloat16)
    up=(up_int.to(tl.float32)*asc[:,None]*us[None,:]).to(tl.bfloat16)
    out=_native_silu_scalar(gate,up)
    tl.store(O+rows[:,None]*I+columns[None,:],out,valid)

def launch(integer,asc,wsc,out,config):
    m,n=integer.shape
    return tiled[(triton.cdiv(m,config['rows']),triton.cdiv(n//2,config['cols']))](
        integer,asc,wsc,out,m,n//2,config['rows'],config['cols'],num_warps=config['warps'],num_stages=1)
