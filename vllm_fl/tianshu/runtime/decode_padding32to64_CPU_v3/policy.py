"""Runtime-only larger-bucket probe; does not alter capture keys or graph mode."""
import functools
from dataclasses import replace
def install_dispatcher(module,mode,emit):
    assert mode in ('control','candidate')
    CG=module.CUDAGraphMode
    cls=module.CudagraphDispatcher
    native_init=cls.initialize_cudagraph_keys
    native_dispatch=cls.dispatch
    @functools.wraps(native_init)
    def initialize(self,cudagraph_mode,uniform_decode_query_len=1):
        result=native_init(self,cudagraph_mode,uniform_decode_query_len)
        config=self.vllm_config
        self._padding32to64_supported=(
            mode=='candidate' and cudagraph_mode==CG.FULL_DECODE_ONLY
            and uniform_decode_query_len==1 and config.num_speculative_tokens==0
            and config.lora_config is None
            and config.scheduler_config.max_num_seqs==64
            and config.scheduler_config.max_num_batched_tokens==4096
            and getattr(config.model_config,'model',None)=='/workspace/MiniCPM5-2B')
        self._padding32to64_active=False
        self._padding32to64_seen=set()
        emit('initialized',dict(mode=mode,supported=self._padding32to64_supported,
            original_graph_mode=cudagraph_mode.name,key_count=len(self.cudagraph_keys[CG.FULL])))
        return result
    @functools.wraps(native_dispatch)
    def dispatch(self,num_tokens,uniform_decode=False,has_lora=False,num_active_loras=0,valid_modes=None,invalid_modes=None):
        runtime,desc=native_dispatch(self,num_tokens,uniform_decode,has_lora,num_active_loras,valid_modes,invalid_modes)
        active=getattr(self,'_padding32to64_active',False)
        supported=getattr(self,'_padding32to64_supported',False)
        if (active and supported and runtime==CG.FULL and uniform_decode
                and not has_lora and not num_active_loras
                and 0<num_tokens<=32 and desc.num_tokens==32
                and desc.uniform and desc.num_reqs==32):
            larger=replace(desc,num_tokens=64,num_reqs=64)
            if larger in self.cudagraph_keys[CG.FULL]:
                key=(num_tokens,desc.num_tokens,larger.num_tokens)
                if key not in self._padding32to64_seen:
                    self._padding32to64_seen.add(key)
                    emit('padded_runtime',dict(actual_tokens=num_tokens,native_tokens=32,padded_tokens=64,
                        original_mode_preserved=True,captured_key_reused=True))
                return runtime,larger
        return runtime,desc
    cls.initialize_cudagraph_keys=initialize
    cls.dispatch=dispatch
def activate_after_capture(dispatcher):
    """The eventual model runner must call this only after native capture completes."""
    assert dispatcher.keys_initialized
    if getattr(dispatcher,'_padding32to64_supported',False):
        dispatcher._padding32to64_active=True
