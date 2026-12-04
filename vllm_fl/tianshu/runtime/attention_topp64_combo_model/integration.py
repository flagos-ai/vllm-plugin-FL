import atexit,functools,hashlib,importlib.util,inspect,json,os,sys,types
from pathlib import Path
BASE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def install(worker,mode,directory):
    import torch
    import vllm.v1.sample.ops.topk_topp_sampler as owner
    assert mode in ('control','candidate')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('_single_token_actual_model_component',BASE/'component.py')
    component=importlib.util.module_from_spec(spec);sys.modules[spec.name]=component;spec.loader.exec_module(component)
    record=dict(installed=True,mode=mode,pid=os.getpid(),constructors_bound=0,existing_sampler_bound=False,
                source=str(Path(__file__).resolve()),source_sha256=sha(__file__),
                component_source=str(BASE/'component.py'),component_sha256=sha(BASE/'component.py'),
                kernel_source=str(component.SOURCE),kernel_sha256=sha(component.SOURCE),
                original_r9_forward_source=None,original_r9_forward_sha256=None,routes={},kernels={},
                checkpoint_or_architecture_changed=False,original_noise_and_RNG_unchanged=True,
                counters_are_Python_calls_not_graph_replays=True)
    def save():
        p=directory/f'binding_{os.getpid()}.json';temp=p.with_suffix('.tmp')
        temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(p)
    def bind(top):
        original=top.forward
        source=Path(inspect.getsourcefile(original.__func__)).resolve()
        assert source==BASE.parent/'r8_exponential_race_service_v2/policy.py'
        record['original_r9_forward_source']=str(source);record['original_r9_forward_sha256']=sha(source)
        if mode=='candidate':component.install_on_sampler(types.SimpleNamespace(topk_topp_sampler=top))
        selected=top.forward
        def forward(self,logits,generators,k,p):
            answer=selected(logits,generators,k,p)
            key=str((logits.shape[0],k is None,p is not None))
            row=record['routes'].setdefault(key,dict(batch=logits.shape[0],pure_top_p=k is None and p is not None,calls=0))
            row['calls']+=1
            record['component_counts']=dict(component.COUNTS);record['kernels']=dict(component.KERNELS);record['launch_grid_counts']=dict(component.GRIDS)
            if row['calls']&(row['calls']-1)==0:save()
            return answer
        top.forward=types.MethodType(forward,top);record['constructors_bound']+=1;save()
    old_init=owner.TopKTopPSampler.__init__
    @functools.wraps(old_init)
    def initialize(top,*args,**kwargs):
        old_init(top,*args,**kwargs);bind(top)
    owner.TopKTopPSampler.__init__=initialize
    runner=getattr(worker,'model_runner',None)
    if runner is not None:bind(runner.sampler.topk_topp_sampler);record['existing_sampler_bound']=True
    atexit.register(save);save()
def wrap(mode,directory):
    owner=sys.modules['_native_prefill_live_policy'];original=owner.install
    @functools.wraps(original)
    def worker_install(*args,**kwargs):
        out=original(*args,**kwargs);assert args
        install(args[0],mode,directory);return out
    owner.install=worker_install
