"""Only native JIT tile/warps/pipeline dispatch in observed long-context shapes."""
from _tianshu_release_resources import read_contract as _release_read
import atexit,hashlib,inspect,importlib.util,json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent
SHA='4a1f8bdfdb5b9399702941a0e499e62b52f104737aba6012a9056ef36f5c4d4e'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class TileDispatch:
 def __init__(self,inner,old,mode,config,observe,kernel):
  self.inner,self.old,self.mode,self.config,self.observe,self.kernel=inner,old,mode,config,observe,kernel
 def __getattr__(self,name):return getattr(self.inner,name)
 def __getitem__(self,grid):
  def call(*args,**kw):
   assert not args
   mk=self.inner.parent.MAX_KEY_LENGTH.get()
   eligible=(mk is not None and 0<int(mk)<=17408
    and 512<=kw['query_ptr'].shape[0]<=4096 and 1<=kw['num_seqs']<=2
    and (self.inner.parent.eligible(kw,mk) or self.old.eligible(self.inner.parent,kw,mk)))
   if not eligible:return self.inner[grid](**kw)
   assert all(kw[k]==v for k,v in dict(BLOCK_M=256,TILE_SIZE=128,num_warps=16,num_stages=1).items())
   cfg=self.config if self.mode=='candidate' else dict(BLOCK_M=256,TILE_SIZE=128,num_warps=16,num_stages=2)
   actual=dict(kw);actual.update({k:cfg[k] for k in ('BLOCK_M','TILE_SIZE','num_warps','num_stages')},BLOCK_Q=cfg['BLOCK_M']//8)
   target=(kw['query_ptr'].shape[0]//(cfg['BLOCK_M']//8)+int(kw['num_seqs']),grid[1])
   if self.mode=='control':assert tuple(grid)==target
   active=self.kernel if self.mode=='candidate' else self.inner.inner.kernel
   compiled=active[target](**actual)
   self.observe(compiled,kw,actual,grid,target,int(mk))
   return compiled
  return call
def install(mode,directory):
 assert mode in ('control','candidate')
 from vllm_fl.worker import iluvatar_hybrid_attention as hybrid
 old=sys.modules['_longK_anchor_model_integration'];short=sys.modules['_stage2_model_policy']
 assert sha(old.__file__)==sha(BASE.parent/'longK_anchor_combo_model_v2/integration.py')
 router,cell,configuration=short.find_router(hybrid.dispatch)
 inner=cell.cell_contents
 assert isinstance(inner,old.LongKDispatch) and inner.mode=='candidate'
 assert configuration.cell_contents==dict(BLOCK_M=256,TILE_SIZE=128,num_warps=16,num_stages=1)
 assert sha(inspect.getsourcefile(inner.inner.kernel.fn))==SHA
 entry=_release_read(BASE / 'prefill_config.json');pass
 cfg=entry['selected_config'];assert cfg['name']=='combo2'
 component=BASE.parent/'prefill_Qbase2_reciprocal_component'
 spec=importlib.util.spec_from_file_location('_prefill_Qcombo_native',component/'norm_kernel.py')
 mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 recipe_spec=importlib.util.spec_from_file_location('_prefill_Qcombo_recipe',component/'variant.py')
 recipe=importlib.util.module_from_spec(recipe_spec);recipe_spec.loader.exec_module(recipe)
 proof=recipe.verify_reference((component/'norm_kernel.py').read_text())
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 record=dict(installed=True,mode=mode,source=str(BASE/'policy.py'),source_sha256=sha(__file__),
  old_longK_source=str(old.__file__),old_longK_sha256=sha(old.__file__),native_source_sha256=SHA,
  selected_config=cfg,scope='512<=Q<=4096; n1..2; 0<declared maxK<=17408; union of original r13 S2 guards.',
  canonical_source_proof=proof,candidate_kernel_source=str(component/'norm_kernel.py'),candidate_kernel_source_sha256=sha(component/'norm_kernel.py'),
  only_canonical_Q_prescale_base2_row_reciprocal_transform=True,original_host_contextvar_preserved=True,
  both_arms_bypass_old_observer_only_in_new_scope=True,no_GPU_to_CPU_metadata_read=True,
  old_routes_delegated_outside_scope=True,default_compiler_flags_and_hardware_limits_unchanged=True,
  snapshots_are_last_emitted_not_guaranteed_exit_totals=True,calls=0,kernels={})
 def save():
  target=directory/('binding_'+str(os.getpid())+'.json');tmp=target.with_suffix('.tmp')
  tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(target)
 def observe(c,requested,actual,oldgrid,target,mk):
  expect=cfg if mode=='candidate' else dict(BLOCK_M=256,TILE_SIZE=128,num_warps=16,num_stages=2)
  expected_source=proof['variant_source_sha256'] if mode=='candidate' else SHA
  assert sha(inspect.getsourcefile(c.src.fn.fn))==expected_source
  assert c.metadata.num_warps==expect['num_warps'] and c.metadata.num_stages==expect['num_stages']
  assert c.metadata.use_sme==234881027 and c.n_spills==0
  changed={'BLOCK_M','BLOCK_Q','TILE_SIZE','num_warps','num_stages'}
  assert set(actual)==set(requested) and all(actual[k] is v for k,v in requested.items() if k not in changed)
  key=c.hash
  if key not in record['kernels']:
   folder=directory/'binaries'/key;folder.mkdir(parents=True,exist_ok=True)
   (folder/'kernel.cubin').write_bytes(c.kernel)
   for name in ('ttir','ttgir','llir'):
    if name in c.asm:(folder/('kernel.'+name)).write_text(c.asm[name])
   record['kernels'][key]=dict(hash=key,binary_file=str(folder/'kernel.cubin'),
    binary_sha256=hashlib.sha256(c.kernel).hexdigest(),config=expect,
    warps=c.metadata.num_warps,stages=c.metadata.num_stages,regs=c.n_regs,spills=c.n_spills,
    shared=c.metadata.shared,use_sme=c.metadata.use_sme,native_source_sha256=SHA,actual_kernel_source_sha256=expected_source,
    all_non_tuning_argument_objects_preserved=True,first_original_grid=list(oldgrid),first_actual_grid=list(target),
    min_query_tokens=int(requested['query_ptr'].shape[0]),max_query_tokens=int(requested['query_ptr'].shape[0]),
    min_sequences=int(requested['num_seqs']),max_sequences=int(requested['num_seqs']),
    min_declared_max_k=mk,max_declared_max_k=mk,calls=0)
  r=record['kernels'][key];r['calls']+=1;record['calls']+=1
  for field,value in (('query_tokens',int(requested['query_ptr'].shape[0])),('sequences',int(requested['num_seqs'])),('declared_max_k',mk)):
   r['min_'+field]=min(r['min_'+field],value);r['max_'+field]=max(r['max_'+field],value)
  if record['calls']&(record['calls']-1)==0 or r['calls']==1:save()
 cell.cell_contents=TileDispatch(inner,old,mode,cfg,observe,mod.kernel_unified_attention)
 atexit.register(save);save()
 return record
