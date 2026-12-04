from _tianshu_release_kernel_validation import runtime_signature, reference_signature, reference_binary_sha256, verify_kernel, select_graph_contract
"""Keep genuine original r11 capture, then update qualified kernel nodes in-place."""
from _tianshu_release_resources import read_contract as _release_read
import atexit,functools,gc,hashlib,importlib.abc,importlib.util,inspect,json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent;EXP=BASE.parent
QUAL=EXP/'attention_layout_reduce_holdout_v2/graph_kernel_config.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def install(mode,directory):
 assert mode in ('control','candidate')
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 def patch(module):
  original=module.WorkerFL.__init__
  @functools.wraps(original)
  def init(owner,*a,**kw):
   answer=original(owner,*a,**kw)
   import torch,triton
   import vllm.v1.attention.backends.triton_attn as backend
   import vllm_fl.compilation.graph as gm
   from vllm_fl.worker.model_runner import ModelRunnerFL
   from triton.compiler.compiler import make_backend
   driver=load('_combo_driver_API',EXP/'graph_kernel_rebind_v2/graph_api.py').Driver()
   layout=load('_combo_lane_layout',EXP/'lane_layout_pilot/layout.py')
   elf=load('_combo_ELF_exact',EXP/'k8v16_bm8_abi_recovery/binary_signature.py')
   qualified=_release_read(QUAL);pass
   candidate=load('_combo_actual_flat_reducer',EXP/'attention_layout_reduce_combo/flat_reducer.py').reduce_segments
   producer=backend._soft8_pipeline_installed['producer']
   old_selected=producer.kernel.candidate
   assert Path(inspect.getsourcefile(type(old_selected).__getitem__)).resolve()==EXP/'k8v16_bm8_service_v3/policy.py'
   bm8=sys.modules['_live_BM8_direct_attention'];nativeP=bm8.kernel_unified_attention
   # Dynamic reader is loaded by the adopted integration. Locate its real globals,
   # without replacing its numerical host routing or touching trace state.
   readers=[]
   for d in gc.get_referrers(producer):
    if isinstance(d,dict) and d.get('kernel_unified_attention') is producer:
     f=d.get('unified_attention');r=d.get('reduce_segments')
     if callable(f) and f.__globals__ is d and getattr(r,'producer',None) is producer:readers.append(d)
   assert len(readers)==1,[(d.get('__name__'),d.get('__file__')) for d in readers]
   reader=readers[0];reduction=reader['reduce_segments'];nativeR=reduction.kernel
   assert sha(inspect.getsourcefile(nativeR.fn))=='7b94b63e0b33a2775b9c0cd043b51120fbbb6b35a81f5134897e00fbea4cf106'
   record=dict(installed=True,complete=False,mode=mode,policy=str(BASE/'integration.py'),policy_sha256=sha(__file__),
    selection=str(QUAL),selection_sha256=sha(QUAL),original_native_capture_guard_preserved=True,
    original_native_proof_scope='Original native capture before node updates; final candidate binaries/nodes proved separately here.',
    old_trace_and_counters_not_written=True,recapture_count=0,original_capture_count=0,
    final_scope='Only physical64 FULL decode graph producer K4_QV1 and flat H4/W1/P3 reducer. Eager/non64 paths remain adopted delegates.',
    unchanged_KV_writer_sampling_weights_and_logical_batches=True,observed={},retained_graphs=[],node_updates=[],binary_pairs=[])
   capture_active=False;retain_now=False;retained=[];observed={'P':{},'R':{}};kernels=[]
   def save():
    p=directory/f'binding_{os.getpid()}.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(record,indent=2)+'\n');t.replace(p)
   class Observer:
    def __init__(self,k,label):self.kernel=k;self.label=label;self.fn=k.fn;self.signature=k.signature
    def __getattr__(self,name):return getattr(self.kernel,name)
    def __getitem__(self,grid):
     def call(*args,**kwargs):
      c=self.kernel[grid](*args,**kwargs)
      if capture_active and torch.cuda.is_current_stream_capturing() and kwargs.get('num_seqs')==64 and (self.label=='R' or kwargs.get('IS_3D')):
       key=int(c.function);old=observed[self.label].get(key)
       if old is None:observed[self.label][key]=dict(compiled=c,grid=tuple(grid),args=args,kwargs=dict(kwargs),calls=1)
       else:assert old['compiled'].hash==c.hash and old['grid']==tuple(grid);old['calls']+=1
      return c
     return call
   bm8.kernel_unified_attention=Observer(nativeP,'P');reduction.kernel=Observer(nativeR,'R')
   old_factory=gm.Graph.graph
   def factory(*args,**kwargs):
    if retain_now:
     assert not args and not kwargs
     g=torch.cuda.CUDAGraph(keep_graph=True);retained.append(g);return g
    return old_factory(*args,**kwargs)
   gm.Graph.graph=staticmethod(factory)
   old_call=gm.GraphWrapper.__call__
   @functools.wraps(old_call)
   def call(wrapper,*args,**kwargs):
    nonlocal retain_now
    selected=False;descriptor=None
    if capture_active and gm.is_forward_context_available():
     context=gm.get_forward_context();descriptor=context.batch_descriptor
     if context.cudagraph_runtime_mode==gm.CUDAGraphMode.FULL and context.cudagraph_runtime_mode==wrapper.runtime_mode and descriptor is not None and descriptor.num_tokens==64:
      e=wrapper.concrete_graph_entries.get(descriptor);selected=e is None or e.graph is None
    previous=retain_now;retain_now=selected
    try:
     value=old_call(wrapper,*args,**kwargs)
     if selected:
      e=wrapper.concrete_graph_entries[descriptor];assert any(e.graph is g for g in retained)
      e.graph.instantiate();record['original_capture_count']+=1
      record['retained_graphs'].append(dict(descriptor=repr(descriptor),graph_object_id=id(e.graph),raw_graph=e.graph.raw_cuda_graph()))
      save()
     return value
    finally:retain_now=previous
   gm.GraphWrapper.__call__=call
   original_capture=ModelRunnerFL.capture_model
   @functools.wraps(original_capture)
   def capture(runner,*args,**kwargs):
    nonlocal capture_active
    assert not capture_active
    capture_active=True
    try:value=original_capture(runner,*args,**kwargs)
    finally:capture_active=False
    assert record['original_capture_count']==len(retained)==1
    entries=runner.model.concrete_graph_entries
    assert len(entries)==11
    identities={repr(k):id(e.graph) for k,e in entries.items()}
    g=retained[0];identity=id(g);raw=g.raw_cuda_graph();exec_before=g.raw_cuda_graph_exec()
    before=driver.snapshot(raw);edges=driver.edges(raw)
    assert len(observed['P'])==len(observed['R'])==1
    pobs=next(iter(observed['P'].values()));robs=next(iter(observed['R'].values()))
    assert pobs['calls']==robs['calls']==42
    oldP=pobs['compiled'];oldR=robs['compiled']
    key,anchor=select_graph_contract(qualified['kernel_pairs'],oldP,oldR)
    assert runtime_signature(oldP.kernel)['canonical']==anchor['native_signature']['canonical']
    native_r_sig=runtime_signature(oldR.kernel);anchor_r_sig=anchor['reducer_native_signature']
    assert native_r_sig['canonical']==anchor_r_sig['canonical'] and native_r_sig['non_debug_signature_sha256']==anchor_r_sig['non_debug_signature_sha256']
    record['native_reducer_ELF_review']=dict(strict_canonical_equal=True,nondebug_signature_equal=True,
      actual_full_sha256=hashlib.sha256(oldR.kernel).hexdigest(),anchor_full_sha256=anchor['reducer_native_binary_sha256'],
      actual=native_r_sig,anchor=anchor_r_sig,ignored_nonloaded_DWARF_source_paths=True)
    # Compile already-qualified variants outside capture, without launching them.
    ir=directory/'IR';ir.mkdir()
    text,proof=layout.transform(oldP.asm['ttgir'],'K4_QV1');path=ir/(oldP.hash+'.ttgir');path.write_text(text)
    options=vars(make_backend(oldP.metadata.target).parse_options(oldP.metadata._asdict()))
    newP=triton.compile(str(path),target=oldP.metadata.target,options=options);newP.src=oldP.src;newP._init_handles()
    sig=runtime_signature(newP.kernel)
    assert sig['canonical']==anchor['producer_canonical'] and sig['non_debug_signature_sha256']==anchor['producer_nondebug_signature']
    assert (newP.n_regs,newP.n_spills,newP.metadata.shared)==(anchor['regs'],0,anchor['shared'])
    rkw=dict(robs['kwargs']);rkw.update(HEAD_GROUP=4,EXPAND_SCALARS=True,num_warps=1,num_stages=3)
    newR=candidate.warmup(*robs['args'],**rkw,grid=(64,4));newR._init_handles()
    assert runtime_signature(newR.kernel)['canonical']==anchor['reducer_signature']['canonical']
    assert newR.n_spills==0 and newR.metadata.shared==16 and newR.metadata.use_sme==15
    assert driver.schema(oldP)==driver.schema(newP) and driver.parameter_info(oldP)==driver.parameter_info(newP)
    assert driver.schema(oldR)==driver.schema(newR) and driver.parameter_info(oldR)==driver.parameter_info(newR)
    for role,old,new in (('P',oldP,newP),('R',oldR,newR)):
     for kind,c in (('native',old),('candidate',new)):
      bp=directory/(role+'_'+kind+'_'+c.hash+'.cubin');bp.write_bytes(c.kernel)
      record['binary_pairs'].append(dict(role=role,kind=kind,hash=c.hash,binary_file=str(bp),sha256=sha(bp),regs=c.n_regs,spills=c.n_spills,shared=c.metadata.shared,warps=c.metadata.num_warps,stages=c.metadata.num_stages,
        full_physical_parameter_info=driver.parameter_info(c),AST_schema=driver.schema(c)))
    record['IR_proof']=proof;record['IR_file']=str(path)
    mappings={int(oldP.function):(oldP,newP,pobs['grid'],'P'),int(oldR.function):(oldR,newR,(64,4),'R')}
    targets={role:[n for n,row in before.items() if row['type']==0 and row['func']==int(old.function)] for role,old in (('P',oldP),('R',oldR))}
    assert len(targets['P'])==len(targets['R'])==42
    all_targets=set(targets['P']+targets['R'])
    if mode=='candidate':
     for n in sorted(all_targets):
      old,new,grid,role=mappings[before[n]['func']]
      row=driver.replace(n,old,new,grid);row['role']=role;record['node_updates'].append(row)
    after=driver.snapshot(raw)
    assert set(after)==set(before) and driver.edges(raw)==edges
    assert all(after[n]==before[n] for n in before if n not in all_targets)
    if mode=='control':assert after==before
    assert id(g)==identity and g.raw_cuda_graph()==raw
    g.instantiate();torch.cuda.synchronize()
    assert {repr(k):id(e.graph) for k,e in entries.items()}==identities
    trace=sys.modules['_tianshu_long_segments_actual_graph_trace'].STATE
    actual=[v for v in trace['graphs'].values() if v['graph_object_id']==identity]
    assert len(actual)==1 and actual[0]['capture_calls']==1
    record.update(complete=True,capture_completed=True,original_graph_object_id=identity,final_graph_object_id=id(g),
      raw_graph_before=raw,raw_graph_after=g.raw_cuda_graph(),graph_exec_before=exec_before,graph_exec_after=g.raw_cuda_graph_exec(),
      total_nodes=len(before),total_edges=len(edges),topology_unchanged=True,all_other_nodes_unchanged=True,
      all_original_physical_argument_bytes_unchanged=True,all_other_graph_object_ids_unchanged=True,
      graph_keys_before=sorted(identities),graph_keys_after=sorted(repr(k) for k in entries),
      measured_runtime_pair=key,updated_P_nodes=len(targets['P']) if mode=='candidate' else 0,
      updated_R_nodes=len(targets['R']) if mode=='candidate' else 0,
      original_native_trace_capture_count=actual[0]['capture_calls'],
      observed={role:[dict(hash=o['compiled'].hash,grid=list(o['grid']),calls=o['calls']) for o in rows.values()] for role,rows in observed.items()})
    # Keep compiled modules, full copied physical arguments and tensor bindings alive.
    kernels.extend([oldP,newP,oldR,newR]);runner._combo_runtime_lifetime=(driver,kernels,observed,retained)
    save();return value
   ModelRunnerFL.capture_model=capture
   atexit.register(save);save();return answer
  module.WorkerFL.__init__=init
 class Loader(importlib.abc.Loader):
  def __init__(self,inner):self.inner=inner
  def create_module(self,spec):return self.inner.create_module(spec)
  def exec_module(self,module):self.inner.exec_module(module);patch(module)
 class Finder(importlib.abc.MetaPathFinder):
  def find_spec(self,name,path=None,target=None):
   if name!='vllm_fl.worker.worker':return None
   index=sys.meta_path.index(self);sys.meta_path.pop(index)
   try:
    found=None
    for finder in tuple(sys.meta_path):
     if hasattr(finder,'find_spec'):
      found=finder.find_spec(name,path,target)
      if found is not None:break
   finally:sys.meta_path.insert(index,self)
   assert found is not None and found.loader is not None
   found.loader=Loader(found.loader);return found
 assert 'vllm_fl.worker.worker' not in sys.modules
 sys.meta_path.insert(0,Finder())
