"""Source-preserving long-K pipeline dispatch; independent scope outside parent guard."""
import atexit,hashlib,json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
PARENT=BASE.parent/'prefill_stage2_model_v2/policy.py'
SOURCE_SHA='4a1f8bdfdb5b9399702941a0e499e62b52f104737aba6012a9056ef36f5c4d4e'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def eligible(old,kw,max_k):
 try:
  mk=int(max_k);n=int(kw['num_seqs'])
 except (KeyError,TypeError,ValueError):return False
 return (8192<mk<=17408 and n*((mk+15)//16)<=8192 and old.eligible(kw,8192))
class LongKDispatch:
 def __init__(self,inner,parent,mode,observer):
  assert mode in ('control','candidate')
  self.inner,self.parent,self.mode,self.observer=inner,parent,mode,observer
 def __getattr__(self,name):return getattr(self.inner,name)
 def __getitem__(self,grid):
  def call(*args,**kw):
   assert not args
   mk=self.parent.MAX_KEY_LENGTH.get()
   if not eligible(self.parent,kw,mk):return self.inner[grid](**kw)
   actual=dict(kw)
   if self.mode=='candidate':actual['num_stages']=2
   compiled=self.inner.kernel[grid](**actual)
   self.observer(compiled,grid,kw,actual,mk)
   return compiled
  return call
def install(mode,directory):
 from vllm_fl.worker import iluvatar_hybrid_attention as hybrid
 old=sys.modules['_stage2_model_policy']
 assert Path(old.__file__).resolve()==PARENT and old.SOURCE_SHA==SOURCE_SHA
 router,cell,configuration=old.find_router(hybrid.dispatch)
 inner=cell.cell_contents
 assert isinstance(inner,old.KernelDispatch) and inner.mode=='candidate'
 assert configuration.cell_contents==dict(BLOCK_M=256,TILE_SIZE=128,num_warps=16,num_stages=1)
 import inspect
 assert sha(inspect.getsourcefile(inner.kernel.fn))==SOURCE_SHA
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 record=dict(installed=True,mode=mode,source=str(BASE/'integration.py'),source_sha256=sha(__file__),
  parent_source_sha256=sha(PARENT),native_source_sha256=SOURCE_SHA,
  scope='New long-K only; old parent observer remains limited to its original calls/range.',
  original_contextvar_and_host_metadata_unchanged=True,no_GPU_to_CPU_reads_or_metadata_copies=True,
  both_arms_bypass_old_observer_in_new_range=True,old_routes_unchanged=True,
  snapshots_are_last_emitted_not_guaranteed_exit_totals=True,calls=0,kernels={})
 def save():
  p=directory/('binding_'+str(os.getpid())+'.json');t=p.with_suffix('.tmp')
  t.write_text(json.dumps(record,indent=2)+'\n');t.replace(p)
 def observe(c,grid,requested,actual,max_k):
  stage=actual['num_stages']
  assert stage==(2 if mode=='candidate' else 1)
  assert c.metadata.num_stages==stage and c.metadata.num_warps==16
  assert c.metadata.use_sme==234881027 and c.metadata.shared==131072 and c.n_spills==0
  assert requested['num_stages']==1 and eligible(old,requested,max_k)
  assert set(actual)==set(requested)
  same=all(actual[k] is v for k,v in requested.items() if k!='num_stages');assert same
  key=c.hash+'_'+str(stage)
  if key not in record['kernels']:
   folder=directory/'binaries'/c.hash;folder.mkdir(parents=True,exist_ok=True)
   (folder/'kernel.cubin').write_bytes(c.kernel)
   for name in ('ttir','ttgir','llir'):
    if name in c.asm:(folder/('kernel.'+name)).write_text(c.asm[name])
   record['kernels'][key]=dict(hash=c.hash,binary_file=str(folder/'kernel.cubin'),
    binary_sha256=hashlib.sha256(c.kernel).hexdigest(),stage=stage,regs=c.n_regs,spills=c.n_spills,
    shared=c.metadata.shared,use_sme=c.metadata.use_sme,warps=c.metadata.num_warps,
    source_sha256=SOURCE_SHA,requested_stages=1,grid=list(grid),all_non_stage_argument_objects_preserved=same,
    min_query_tokens=int(requested['query_ptr'].shape[0]),max_query_tokens=int(requested['query_ptr'].shape[0]),
    min_sequences=int(requested['num_seqs']),max_sequences=int(requested['num_seqs']),
    min_declared_max_k=int(max_k),max_declared_max_k=int(max_k),calls=0)
  r=record['kernels'][key];r['calls']+=1;record['calls']+=1
  for field,value in (('query_tokens',int(requested['query_ptr'].shape[0])),('sequences',int(requested['num_seqs'])),('declared_max_k',int(max_k))):
   r['min_'+field]=min(r['min_'+field],value);r['max_'+field]=max(r['max_'+field],value)
  if record['calls']&(record['calls']-1)==0 or r['calls']==1:save()
 cell.cell_contents=LongKDispatch(inner,old,mode,observe)
 atexit.register(save);save()
 return record
