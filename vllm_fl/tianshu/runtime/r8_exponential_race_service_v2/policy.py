# SPDX-License-Identifier: Apache-2.0
import atexit,functools,hashlib,importlib.util,inspect,json,os,sys,types
from pathlib import Path
BASE=Path(__file__).resolve().parent;COMPONENT=BASE.parent/'r8_exponential_race'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def install(worker,mode,directory):
 import torch
 import vllm.v1.sample.ops.topk_topp_sampler as owner
 assert mode in ('control','candidate') and worker.vllm_config.speculative_config is None
 original=owner.TopKTopPSampler.forward_native;source=Path(inspect.getsourcefile(original)).resolve();assert str(source)=='/usr/local/lib/python3.12/site-packages/vllm/v1/sample/ops/topk_topp_sampler.py'
 original_init=owner.TopKTopPSampler.__init__
 initial_runner=getattr(worker,'model_runner',None)
 kernel=COMPONENT/'experimental_sampler.py';assert sha(kernel)=='83739846d48d6e12710d9cdbb0da61debb733241e8aa45e1ea1317bdd2950e93'
 spec=importlib.util.spec_from_file_location('_r8_live_exponential_race_source',kernel);race=importlib.util.module_from_spec(spec);sys.modules[spec.name]=race;spec.loader.exec_module(race)
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
 record=dict(installed=True,mode=mode,pid=os.getpid(),policy_source=str(Path(__file__).resolve()),policy_sha256=sha(__file__),original_source=str(source),original_sha256=sha(source),kernel_source=str(kernel),kernel_sha256=sha(kernel),actual_existing_sampler_rebound=False,future_sampler_class_rebound=False,install_before_model_runner=initial_runner is None,constructor_bindings_verified=0,unchanged_noise_generation_and_rng=True,unchanged_topP_and_temperature=True,arbitrary_FP32_bitwise_equivalence_claimed=False,routes={},kernels={},Python_calls_not_Graph_replay_counts=True)
 def save():
  p=directory/f'binding_{os.getpid()}.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(record,indent=2)+'\n');t.replace(p)
 class Observed:
  def __init__(self,fn,name):self.fn=fn;self.name=name
  def __getitem__(self,grid):
   def launch(*args,**kwargs):
    compiled=self.fn[grid](*args,**kwargs);key=str((self.name,list(grid),compiled.hash))
    if key not in record['kernels']:record['kernels'][key]=dict(name=self.name,grid=list(grid),binary_sha256=hashlib.sha256(compiled.kernel).hexdigest(),cache_hash=compiled.hash,n_regs=compiled.n_regs,n_spills=compiled.n_spills,shared=compiled.metadata.shared,warps=compiled.metadata.num_warps,stages=compiled.metadata.num_stages)
    return compiled
   return launch
 race._partial=Observed(race._partial,'partial');race._finish=Observed(race._finish,'finish')
 @functools.wraps(original)
 def forward(top,logits,generators,k,p):
  selected=logits.ndim==2 and logits.shape[1]==130560 and 1<=logits.shape[0]<=64 and logits.dtype==torch.float32 and logits.stride(1)==1 and logits.is_cuda and not top.use_fp64_gumbel
  capturing=torch.cuda.is_current_stream_capturing();key=str((logits.shape[0],selected,capturing,len(generators)))
  row=record['routes'].setdefault(key,dict(batch=logits.shape[0],selected=selected,capturing=capturing,seeded_rows=len(generators),calls=0,implementation='exponential_race' if selected and mode=='candidate' else 'original'))
  if selected and mode=='candidate':
   filtered=owner.apply_top_k_top_p(logits,k,p);processed=None
   if top.logprobs_mode=='processed_logits':processed=filtered
   elif top.logprobs_mode=='processed_logprobs':processed=filtered.log_softmax(dim=-1,dtype=torch.float32)
   noise=owner.empty_exponential_noise_like(filtered,False)
   if len(generators)!=filtered.shape[0]:noise.exponential_()
   for i,g in generators.items():noise[i].exponential_(generator=g)
   out=race.sample_with_noise(filtered,noise,race.prepare(filtered),2048),processed
  else:out=original(top,logits,generators,k,p)
  row['calls']+=1
  if row['calls']&(row['calls']-1)==0:save()
  return out
 owner.TopKTopPSampler.forward_native=forward;record['future_sampler_class_rebound']=True
 @functools.wraps(original_init)
 def initialized(top,*args,**kwargs):
  original_init(top,*args,**kwargs)
  assert getattr(top.forward,'__func__',None) is forward,'Constructed sampler does not use installed native route'
  record['constructor_bindings_verified']+=1;save()
 owner.TopKTopPSampler.__init__=initialized
 if initial_runner is not None:
  actual=initial_runner.sampler.topk_topp_sampler;assert getattr(actual.forward,'__func__',None) is original
  actual.forward=types.MethodType(forward,actual);record['actual_existing_sampler_rebound']=True
 atexit.register(save);save()
def wrap(mode,directory):
 owner=sys.modules['_native_prefill_live_policy'];original=owner.install
 @functools.wraps(original)
 def worker_install(*args,**kwargs):
  answer=original(*args,**kwargs);assert args;install(args[0],mode,directory);return answer
 owner.install=worker_install
