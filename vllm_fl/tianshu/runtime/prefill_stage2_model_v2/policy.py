"""Source-preserving native prefill kernel dispatch by verified shape and pipeline depth."""
import atexit,contextvars,functools,hashlib,inspect,json,os,types
from pathlib import Path
BASE=Path(__file__).resolve().parent
NATIVE_HOOK=BASE.parent/'native_prefill/hooks/sitecustomize.py'
SOURCE_SHA='4a1f8bdfdb5b9399702941a0e499e62b52f104737aba6012a9056ef36f5c4d4e'
MAX_KEY_LENGTH=contextvars.ContextVar('tianshu_stage2_declared_max_k',default=None)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def eligible(kw,max_k):
 q=kw.get('query_ptr')
 if q is None:return False
 try:nq=int(q.shape[0]);n=int(kw['num_seqs']);mk=int(max_k)
 except (KeyError,TypeError,ValueError):return False
 if not (512<=nq<=4096 and 1<=n<=8 and 0<mk<=8192):return False
 for key,value in (('BLOCK_M',256),('BLOCK_Q',32),('TILE_SIZE',128),('HEAD_SIZE',128),
  ('HEAD_SIZE_PADDED',128),('num_queries_per_kv',8),('num_query_heads',16),('num_warps',16),('num_stages',1),('KV_QUANT_MODE',0)):
  if kw.get(key)!=value:return False
 if kw.get('IS_3D') or not kw.get('USE_CAUSAL'):return False
 if any(kw.get(k,False) for k in ('USE_PER_SEQ_CAUSAL','USE_MM_PREFIX','USE_SINKS','USE_ALIBI_SLOPES','USE_QQ_BIAS','USE_SOFTCAP','USE_TD','USE_TD_QO','USE_PER_TOKEN_HEAD_SCALES')):return False
 if kw.get('SLIDING_WINDOW',0)!=0 or kw.get('CHUNK_LOOKBACK',-1)>=0 or kw.get('CHUNK_SIZE',0)>0:return False
 return all(str(kw[k].dtype)=='torch.bfloat16' for k in ('query_ptr','key_cache_ptr','value_cache_ptr'))
def find_router(dispatch):
 todo=[dispatch];seen=set();found=[]
 while todo:
  value=todo.pop()
  if id(value) in seen:continue
  seen.add(id(value));assert len(seen)<512,'unexpected dispatch graph'
  method=getattr(type(value),'__getitem__',None)
  if isinstance(method,types.FunctionType) and type(value).__name__=='Router' and Path(method.__code__.co_filename).resolve()==NATIVE_HOOK:
   cells=dict(zip(method.__code__.co_freevars,method.__closure__ or ()))
   assert 'candidate' in cells and 'configuration' in cells
   found.append((value,cells['candidate'],cells['configuration']))
  fn=value.__func__ if isinstance(value,types.MethodType) else value
  if isinstance(fn,types.FunctionType):
   for c in fn.__closure__ or ():
    try:todo.append(c.cell_contents)
    except ValueError:pass
   wrapped=getattr(fn,'__wrapped__',None)
   if wrapped is not None:todo.append(wrapped)
 unique={id(x[0]):x for x in found};assert len(unique)==1,('native routers found',len(unique))
 return next(iter(unique.values()))
def context_wrapper(original):
 @functools.wraps(original)
 def call(*args,**kwargs):
  token=MAX_KEY_LENGTH.set(kwargs.get('max_seqlen_k'))
  try:return original(*args,**kwargs)
  finally:MAX_KEY_LENGTH.reset(token)
 return call
class KernelDispatch:
 def __init__(self,kernel,mode,observer):
  assert mode in ('control','candidate')
  self.kernel=kernel;self.mode=mode;self.observer=observer
 def __getattr__(self,name):return getattr(self.kernel,name)
 def __getitem__(self,grid):
  def call(*args,**kwargs):
   assert not args
   max_k=MAX_KEY_LENGTH.get();within=eligible(kwargs,max_k)
   active=self.mode=='candidate' and within
   actual=dict(kwargs)
   if active:actual['num_stages']=2
   c=self.kernel[grid](**actual)
   assert c.metadata.num_stages==actual['num_stages']
   self.observer(c,grid,kwargs,actual,within,max_k)
   return c
  return call
def attach(dispatch,native,mode,observer):
 router,cell,configuration=find_router(dispatch)
 assert configuration.cell_contents==dict(BLOCK_M=256,TILE_SIZE=128,num_warps=16,num_stages=1)
 original=cell.cell_contents;assert not isinstance(original,KernelDispatch)
 source=Path(inspect.getsourcefile(original.fn)).resolve();assert sha(source)==SOURCE_SHA
 original_host=native.unified_attention
 native.unified_attention=context_wrapper(original_host)
 cell.cell_contents=KernelDispatch(original,mode,observer)
 return dict(router=router,original_kernel=original,source=source,configuration=configuration.cell_contents,
  source_sha256=sha(source),old_host=original_host)
def validate_compiled_metadata(c,stage,within):
 assert c.metadata.num_stages==stage
 if within:
  assert c.metadata.num_warps==16 and c.metadata.use_sme==234881027
  assert c.n_spills==0 and c.metadata.shared==131072
 else:
  assert stage==1
def install(mode,directory):
 import vllm.v1.attention.ops.triton_unified_attention as native
 from vllm_fl.worker import iluvatar_hybrid_attention as hybrid
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 record=dict(installed=False,mode=mode,policy_source=str(BASE/'policy.py'),policy_sha256=sha(__file__),
  calls=0,eligible_calls=0,stage1_calls=0,stage2_calls=0,kernels={},
  only_compiler_pipeline_depth_changed=True,no_grid_tensor_KV_token_sampling_graph_changes=True,
  parent_native_records_scope='Original caller stage1 before this final JIT dispatcher; not final kernel compilation options.',
  snapshots_are_last_emitted_not_guaranteed_exit_totals=True)
 def save():
  p=directory/('binding_'+str(os.getpid())+'.json');t=p.with_suffix('.tmp')
  t.write_text(json.dumps(record,indent=2)+'\n');t.replace(p)
 def observe(c,grid,requested,actual,within,max_k):
  stage=actual['num_stages'];assert stage in (1,2)
  validate_compiled_metadata(c,stage,within)
  if stage==2:assert mode=='candidate' and within
  key=c.hash+'_'+str(stage)
  if key not in record['kernels']:
   folder=directory/'binaries'/c.hash;folder.mkdir(parents=True,exist_ok=True)
   (folder/'kernel.cubin').write_bytes(c.kernel)
   for name in ('ttir','ttgir','llir'):
    if name in c.asm:(folder/('kernel.'+name)).write_text(c.asm[name])
   record['kernels'][key]=dict(hash=c.hash,binary_file=str(folder/'kernel.cubin'),
    binary_sha256=hashlib.sha256(c.kernel).hexdigest(),stage=stage,regs=c.n_regs,spills=c.n_spills,
    shared=c.metadata.shared,use_sme=c.metadata.use_sme,warps=c.metadata.num_warps,
    source_sha256=SOURCE_SHA,requested_stages=requested['num_stages'],grid=list(grid),
    non_stage_argument_objects_preserved=all(actual[k] is v for k,v in requested.items() if k!='num_stages'),
    eligibility_seen=[bool(within)],
    baseline_metadata_is_preserved_outside_selection=True,
    min_query_tokens=int(requested['query_ptr'].shape[0]),max_query_tokens=int(requested['query_ptr'].shape[0]),
    min_sequences=int(requested['num_seqs']),max_sequences=int(requested['num_seqs']),
    min_declared_max_k=int(max_k) if max_k is not None else None,
    max_declared_max_k=int(max_k) if max_k is not None else None,calls=0)
  row=record['kernels'][key];row['calls']+=1
  if bool(within) not in row['eligibility_seen']:
   row['eligibility_seen'].append(bool(within));row['eligibility_seen'].sort()
  row['min_query_tokens']=min(row['min_query_tokens'],int(requested['query_ptr'].shape[0]))
  row['max_query_tokens']=max(row['max_query_tokens'],int(requested['query_ptr'].shape[0]))
  row['min_sequences']=min(row['min_sequences'],int(requested['num_seqs']))
  row['max_sequences']=max(row['max_sequences'],int(requested['num_seqs']))
  if max_k is not None:
   old_min=row['min_declared_max_k'];old_max=row['max_declared_max_k']
   row['min_declared_max_k']=int(max_k) if old_min is None else min(old_min,int(max_k))
   row['max_declared_max_k']=int(max_k) if old_max is None else max(old_max,int(max_k))
  record['calls']+=1;record['eligible_calls']+=int(within)
  record['stage1_calls']+=int(stage==1);record['stage2_calls']+=int(stage==2)
  if record['calls']&(record['calls']-1)==0 or row['calls']==1:save()
 bound=attach(hybrid.dispatch,native,mode,observe)
 record.update(installed=True,kernel_source=str(bound['source']),kernel_source_sha256=bound['source_sha256'],
  original_router_configuration=bound['configuration'],declared_max_k_from_CPU_host_only=True)
 atexit.register(save);save()
 return record
