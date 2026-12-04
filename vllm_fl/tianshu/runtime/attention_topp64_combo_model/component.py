import importlib.util,types,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent;EXP=BASE.parent
SOURCE=EXP/'topp_single_token/candidate.py'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()=='43b66e48b13b46197eced23477446d490646291d774855a80086f74b326654fc'
s=importlib.util.spec_from_file_location('_r11_single_token_component',SOURCE)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
COUNTS=dict(fused=0,fallback=0);KERNELS={};POOLS={};GRIDS={}
def install_on_sampler(sampler):
    import torch
    import vllm.v1.sample.ops.topk_topp_triton as native
    top=sampler.topk_topp_sampler;reference=top.forward
    class Router:
        def __init__(self,original):self.original=original
        def __getitem__(self,grid):
            def launch(*args,**kwargs):
                active=(bool(args) and args[0].dtype==torch.float32 and args[0].stride(1)==1
                        and kwargs.get('VOCAB_SIZE')==130560 and 8<=kwargs.get('BATCH_SIZE',0)<=64
                        and kwargs.get('TOPP_ENABLED') and not kwargs.get('TOPK_ENABLED')
                        and kwargs.get('BLOCK_SIZE')==8192 and kwargs.get('BLOCK_SIZE_TRUNC')==4096)
                if not active:return self.original[grid](*args,**kwargs)
                kwargs.update(BLOCK_SIZE=32768,BLOCK_SIZE_TRUNC=16384,num_warps=16,num_stages=1)
                logits=args[0];key=(logits.device,logits.dtype,130560)
                if key not in POOLS:
                    assert not torch.cuda.is_current_stream_capturing()
                    POOLS[key]=torch.empty((64,130560),device=logits.device,dtype=torch.float32)
                args=list(args);args[2]=POOLS[key]
                actual_grid=(min(64,kwargs['BATCH_SIZE']),)
                c=m._topk_topp_kernel[actual_grid](*args,**kwargs)
                grid_key=str((kwargs['BATCH_SIZE'],actual_grid[0],str(c.hash)))
                row=GRIDS.setdefault(grid_key,dict(batch=kwargs['BATCH_SIZE'],grid=actual_grid[0],calls=0))
                row['calls']+=1
                if str(c.hash) not in KERNELS:
                    KERNELS[str(c.hash)]=dict(hash=c.hash,actual_binary_sha256=hashlib.sha256(c.kernel).hexdigest(),
                         registers=c.n_regs,spills=c.n_spills,shared=c.metadata.shared,grid=list(actual_grid),owned_scratch_bytes=POOLS[key].numel()*POOLS[key].element_size())
                return c
            return launch
    def forward(self,logits,generators,k,p):
        selected=(logits.is_cuda and logits.ndim==2 and logits.dtype==torch.float32 and logits.shape[1]==130560
                  and 8<=logits.shape[0]<=64 and logits.stride(1)==1 and k is None and p is not None)
        if not selected:
            COUNTS['fallback']+=1;return reference(logits,generators,k,p)
        COUNTS['fused']+=1
        old=native._topk_topp_kernel;native._topk_topp_kernel=Router(old)
        try:return reference(logits,generators,k,p)
        finally:native._topk_topp_kernel=old
    top.forward=types.MethodType(forward,top)
    return reference
