from _tianshu_release_kernel_validation import runtime_signature, reference_signature, reference_binary_sha256, verify_kernel, select_graph_contract
"""After complete adopted parent capture, replace only the physical64 decode softmax producer."""
from _tianshu_release_resources import read_contract as _release_read
import atexit, functools, hashlib, importlib.util, json, os, sys
from pathlib import Path
BASE=Path(__file__).resolve().parent;EXP=BASE.parent
COMP=EXP/'first_anchor_fastpath_v3'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def install(mode,directory):
 assert mode in ('control','candidate')
 import torch,triton
 from triton.compiler.compiler import make_backend
 from vllm_fl.worker.model_runner import ModelRunnerFL
 layout=load('_first_anchor_layout',COMP/'layout_unroll.py')
 elf=load('_first_anchor_ELF',EXP/'k8v16_bm8_abi_recovery/binary_signature.py')
 device=load('_first_anchor_device',COMP/'reader_anchored.py')
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
 record=dict(installed=True,complete=False,mode=mode,source_sha256=sha(__file__),source=str(BASE/'integration.py'),capture_calls=0,
  parent_proof_scope='Parent records cover r12, prefill stage2 and paired-SWAR K capture; final anchored-softmax P nodes are proved independently here.',
  only_change='Guarded first-tile anchored softmax, physical64 FULL decode graph only; original paired K decoder, writer, R and other routes preserved.',model_weights_KV_sampling_scheduler_unchanged=True)
 def save():
  p=directory/('binding_'+str(os.getpid())+'.json');t=p.with_suffix('.tmp');t.write_text(json.dumps(record,indent=2)+'\n');t.replace(p)
 original=ModelRunnerFL.capture_model
 @functools.wraps(original)
 def capture(runner,*args,**kwargs):
  value=original(runner,*args,**kwargs)
  assert not record['complete']
  driver,kernels,observed,retained,oldP,old_warm,currentP,parent_obs=runner._dual_decode_runtime_lifetime
  assert len(kernels)==4 and len(retained)==1
  old_native,old_combo_P,oldR,currentR=kernels
  resources=_release_read(COMP / 'kernel_resources.json')['resources']
  expected_control=next(x for x in resources if x['case']=='real64_4k' and x['label']=='control')
  expected_candidate=next(x for x in resources if x['case']=='real64_4k' and x['label']=='anchored')
  control_anchor='decode/first/control'
  assert reference_binary_sha256(control_anchor)==expected_control['sha256']
  ac=reference_signature(control_anchor)['canonical'];bc=runtime_signature(currentP.kernel)['canonical']
  ignored_control={'.debug_line','.debug_abbrev','.debug_ranges'}
  assert ac['header']==bc['header']
  for part in (ac,bc):
   assert all(s['flags']==0 and s['type']==1 for n,s in part['sections'].items() if n in ignored_control)
  assert {k:v for k,v in ac['sections'].items() if k not in ignored_control}=={k:v for k,v in bc['sections'].items() if k not in ignored_control}
  assert (currentP.n_regs,currentP.n_spills,currentP.metadata.shared)==(137,0,6144)
  assert verify_kernel(currentR,'12ddf85b652fe332351b1d34af6043f10fbc44a1a8da8feb2e2523ce3b7fa0ef')
  assert len(observed['P'])==1
  obs=next(iter(observed['P'].values()));grid=obs['grid'];kw=obs['kwargs']
  assert obs['calls']==42 and grid==(64,2,4)
  assert kw['IS_3D'] and (kw['BLOCK_M'],kw['BLOCK_Q'],kw['TILE_SIZE'],kw['num_seqs'])==(8,1,16,64)
  warm=device.kernel_unified_attention.warmup(*obs['args'],**kw,grid=grid)
  text,proof=layout.transform(warm.asm['ttgir'],'K4_QV1')
  ir=directory/(warm.hash+'.ttgir');ir.write_text(text)
  options=vars(make_backend(warm.metadata.target).parse_options(warm.metadata._asdict()))
  new=triton.compile(str(ir),target=warm.metadata.target,options=options);new.src=warm.src;new._init_handles()
  anchor='decode/first/anchored'
  assert reference_binary_sha256(anchor)==expected_candidate['sha256']
  aa=reference_signature(anchor)['canonical'];bb=runtime_signature(new.kernel)['canonical']
  ignored={'.debug_line','.debug_abbrev','.debug_ranges'}
  assert aa['header']==bb['header']
  for part in (aa,bb):
   assert all(s['flags']==0 and s['type']==1 for n,s in part['sections'].items() if n in ignored)
  assert {k:v for k,v in aa['sections'].items() if k not in ignored}=={k:v for k,v in bb['sections'].items() if k not in ignored}
  assert (new.n_regs,new.n_spills,new.metadata.shared)==tuple(expected_candidate[k] for k in ('regs','spills','shared'))
  assert new.n_spills==0 and new.metadata.shared==6144
  assert driver.schema(currentP)==driver.schema(new) and driver.parameter_info(currentP)==driver.parameter_info(new)
  g=retained[0];identity=id(g);raw=g.raw_cuda_graph();before=driver.snapshot(raw);edges=driver.edges(raw)
  all_ids={repr(k):id(e.graph) for k,e in runner.model.concrete_graph_entries.items()}
  targets=[n for n,row in before.items() if row['type']==0 and row['func']==int(currentP.function)]
  assert len(targets)==42
  updates=[]
  if mode=='candidate':
   for node in targets:updates.append(driver.replace(node,currentP,new,grid))
  after=driver.snapshot(raw)
  assert set(after)==set(before) and edges==driver.edges(raw)
  assert all(after[n]==before[n] for n in before if n not in targets)
  if mode=='control':assert after==before
  else:assert all(after[n]['func']==int(new.function) for n in targets)
  assert id(g)==identity and g.raw_cuda_graph()==raw
  g.instantiate();torch.cuda.synchronize()
  assert all_ids=={repr(k):id(e.graph) for k,e in runner.model.concrete_graph_entries.items()}
  for label,c in [('control',currentP),('candidate',new)]:
   (directory/(label+'.cubin')).write_bytes(c.kernel)
   for kind in ('ttir','ttgir','llir'):
    if kind in c.asm:(directory/(label+'.'+kind)).write_text(c.asm[kind])
  record.update(complete=True,capture_calls=1,graph_object_id=identity,raw_graph=raw,other_graph_ids_unchanged=True,
   all_other_nodes_unchanged=True,topology_unchanged=True,total_nodes=len(before),total_edges=len(edges),
   targets=42,updated_nodes=len(updates),updates=updates,original_argument_bytes_preserved=True,
   control_sha256=hashlib.sha256(currentP.kernel).hexdigest(),candidate_sha256=hashlib.sha256(new.kernel).hexdigest(),
   candidate_anchor_sha256=reference_binary_sha256(anchor),candidate_all_nondebug_ELF_equal=True,candidate_anchor=str(anchor),
   control_anchor=str(control_anchor),control_anchor_sha256=reference_binary_sha256(control_anchor),control_all_nondebug_ELF_equal=True,
   graph_keys=sorted(all_ids),IR_file=str(ir),IR_sha256=sha(ir),layout_proof=proof,
   regs=new.n_regs,spills=new.n_spills,shared=new.metadata.shared,
   control_binary=str(directory/'control.cubin'),candidate_binary=str(directory/'candidate.cubin'))
  runner._first_anchor_runtime_lifetime=(runner._dual_decode_runtime_lifetime,driver,kernels,observed,retained,currentP,warm,new,obs)
  save();return value
 ModelRunnerFL.capture_model=capture
 atexit.register(save);save()
