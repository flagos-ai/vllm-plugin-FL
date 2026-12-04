# SPDX-License-Identifier: Apache-2.0
"""Conservative graph-aligned admission for homogeneous KV-limited workloads."""
import atexit,collections,functools,hashlib,json,os
from pathlib import Path
BASE=Path(__file__).resolve().parent

def choose_cap(forecasts,num_blocks,block_size,captures,base=64,max_model_len=131072):
    # No observed output length is used; only each request's declared prompt/max_tokens.
    if not forecasts or len(set(forecasts))!=1:return base,None,None
    tokens=min(forecasts[0],max_model_len)
    if tokens<8192 or tokens<=0:return base,None,tokens
    blocks=(tokens+block_size-1)//block_size
    capacity=(num_blocks-1)//blocks  # Native block pool permanently reserves its null block.
    if not 1<=capacity<base:return base,capacity,tokens
    lower=max((x for x in captures if 0<x<=min(capacity,base)),default=1)
    # At most 1/16 fewer logical requests; never round 39 down to 32.
    if 16*(capacity-lower)>lower:return base,capacity,tokens
    return lower,capacity,tokens

def supported(owner):
    c=owner.vllm_config;p=owner.parallel_config
    managers=owner.kv_cache_manager.coordinator.single_type_managers
    return (c.model_config.model=='/workspace/MiniCPM5-2B' and owner.max_model_len==131072
        and owner.max_num_scheduled_tokens==4096 and owner.max_num_running_reqs==64
        and owner.block_size==16 and len(managers)==1 and type(managers[0]).__name__=='FullAttentionManager'
        and owner.connector is None and owner.ec_connector is None and not owner.is_encoder_decoder
        and owner.max_num_encoder_input_tokens==0 and owner.lora_config is None
        and c.speculative_config is None and owner.num_lookahead_tokens==0
        and not owner.need_mamba_block_aligned_split and owner.policy.name=='FCFS'
        and c.scheduler_config.async_scheduling and c.scheduler_config.enable_chunked_prefill
        and p.tensor_parallel_size==p.pipeline_parallel_size==p.data_parallel_size==1
        and owner.dcp_world_size==owner.pcp_world_size==1
        and os.environ.get('TIANSHU_FUTURE_KV_MODE')=='candidate')

def wrap(original,mode,observe):
    @functools.wraps(original)
    def schedule(owner,*args,**kwargs):
        state=getattr(owner,'_graph_admission_state',None);base=owner.max_num_running_reqs
        cap=base;capacity=tokens=None
        if state is not None and state['supported']:
            requests=list(owner.running)+list(owner.waiting)+list(owner.skipped_waiting)
            if requests and all(r.sampling_params is not None and not r.has_encoder_inputs and r.status.name in ('WAITING','RUNNING') for r in requests):
                forecasts=[r.num_prompt_tokens+r.max_tokens for r in requests]
                cap,capacity,tokens=choose_cap(forecasts,owner.kv_cache_manager.block_pool.num_gpu_blocks,owner.block_size,state['captures'],base,owner.max_model_len)
        effective=max(cap,len(owner.running)) if mode=='candidate' else base
        try:
            owner.max_num_running_reqs=effective
            result=original(owner,*args,**kwargs)
        finally:owner.max_num_running_reqs=base
        observe(owner,result,dict(chosen_cap=cap,effective_cap=effective,capacity=capacity,forecast_tokens=tokens,base_cap=base))
        return result
    return schedule

def install(module,mode,directory):
    assert mode in ('control','candidate')
    cls=module.Scheduler;old_init=cls.__init__;old_schedule=cls.schedule
    def observe(owner,result,decision):
        state=getattr(owner,'_graph_admission_state',None)
        if state is None:return
        state['steps']+=1;state['cap_hist'][str(decision['effective_cap'])]+=1
        state['suggested_cap_hist'][str(decision['chosen_cap'])]+=1
        if decision['capacity'] is not None:state['capacity_hist'][str(decision['capacity'])]+=1
        state['max_running']=max(state['max_running'],len(owner.running))
        if decision['effective_cap']<decision['base_cap']:state['lowered_cap_steps']+=1
        if (owner.waiting or owner.skipped_waiting) and len(owner.running)>=decision['effective_cap']:state['cap_full_waiting_steps']+=1
        n=result.total_num_scheduled_tokens;size=len(result.num_scheduled_tokens)
        if n==size and n>0:state['decode_logical_batches'][str(size)]+=1
        elif n>size:state['mixed_steps']+=1
        assert owner.max_num_running_reqs==decision['base_cap']
        if n==0 or n>size or state['steps']&(state['steps']-1)==0:owner._graph_admission_emit()
    cls.schedule=wrap(old_schedule,mode,observe)
    @functools.wraps(old_init)
    def init(owner,*args,**kwargs):
        old_init(owner,*args,**kwargs)
        captures=sorted(x for x in owner.vllm_config.compilation_config.cudagraph_capture_sizes if 0<x<=64)
        state=dict(installed=True,mode=mode,supported=supported(owner),pid=os.getpid(),policy_source=str(BASE/'policy.py'),policy_sha256=hashlib.sha256((BASE/'policy.py').read_bytes()).hexdigest(),captures=captures,original_max_running=owner.max_num_running_reqs,KV_blocks=owner.kv_cache_manager.block_pool.num_gpu_blocks,block_size=owner.block_size,
            steps=0,max_running=0,lowered_cap_steps=0,cap_full_waiting_steps=0,mixed_steps=0,cap_hist=collections.Counter(),suggested_cap_hist=collections.Counter(),capacity_hist=collections.Counter(),decode_logical_batches=collections.Counter(),native_KV_allocator_unchanged=True,native_FCFS_and_token_amounts_unchanged=True,no_running_request_removed=True,capacity_prediction_not_authoritative_admission=True)
        owner._graph_admission_state=state;target=Path(directory)/f'scheduler_{os.getpid()}.json';target.parent.mkdir(parents=True,exist_ok=True)
        def emit():
            p=target.with_suffix('.tmp');p.write_text(json.dumps(state,indent=2)+'\n');p.replace(target)
        owner._graph_admission_emit=emit;atexit.register(emit);emit()
    cls.__init__=init
