"""Observe and activate larger-bucket decode only after complete native capture."""
import atexit,functools,hashlib,importlib.abc,importlib.util,inspect,json,os,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent;EXP=BASE.parent
POLICY=EXP/'decode_padding32to64_CPU_v3/policy.py'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def install(mode,directory):
    assert mode in ('control','candidate')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    policy=load('_decode_larger_bucket_policy',POLICY)
    state=dict(complete=False,installed=True,mode=mode,policy_source=str(POLICY),policy_sha256=sha(POLICY),
        integration_source=str(BASE/'integration.py'),integration_sha256=sha(__file__),
        events=[],capture_completed=False,model_weights_and_KV_format_unchanged=True)
    def save():
        path=directory/('padding_'+str(os.getpid())+'.json');tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(path)
    def emit(kind,data):state['events'].append(dict(kind=kind,data=data));save()
    def dispatcher(module):
        policy.install_dispatcher(module,mode,emit)
        state['dispatcher_source']=str(Path(module.__file__).resolve());state['dispatcher_sha256']=sha(module.__file__);save()
    def worker(module):
        original=module.WorkerFL.__init__
        @functools.wraps(original)
        def init(owner,*args,**kwargs):
            answer=original(owner,*args,**kwargs)
            c=owner.vllm_config;p=c.parallel_config
            assert c.compilation_config.cudagraph_mode.name=='FULL_DECODE_ONLY'
            assert c.speculative_config is None and c.lora_config is None and c.model_config.quantization is None
            assert c.model_config.model=='/workspace/MiniCPM5-2B'
            assert p.tensor_parallel_size==p.pipeline_parallel_size==p.data_parallel_size==1
            from vllm_fl.worker.model_runner import ModelRunnerFL
            native=ModelRunnerFL.capture_model
            state['native_capture_source']=str(Path(inspect.getsourcefile(native)).resolve())
            state['native_capture_sha256']=sha(state['native_capture_source'])
            @functools.wraps(native)
            def capture(runner,*a,**k):
                dispatch=runner.cudagraph_dispatcher
                assert not getattr(dispatch,'_padding32to64_active',False)
                before={m.name:sorted(str(v) for v in values) for m,values in dispatch.cudagraph_keys.items()}
                result=native(runner,*a,**k)
                after={m.name:sorted(str(v) for v in values) for m,values in dispatch.cudagraph_keys.items()}
                assert before==after
                assert len(after['FULL'])==11
                assert c.compilation_config.cudagraph_mode.name=='FULL_DECODE_ONLY'
                policy.activate_after_capture(dispatch)
                active=getattr(dispatch,'_padding32to64_active',False)
                assert active==(mode=='candidate')
                state.update(complete=True,capture_completed=True,active_after_capture=active,
                    captured_keys_before=before,captured_keys_after=after,
                    actual_graph_mode=c.compilation_config.cudagraph_mode.name,
                    original_warmup_sizes=list(c.compilation_config.cudagraph_capture_sizes),
                    model_memory_usage_bytes=int(runner.model_memory_usage))
                save();return result
            ModelRunnerFL.capture_model=capture
            state['worker_configuration_verified']=True;save();return answer
        module.WorkerFL.__init__=init
    targets={'vllm.v1.cudagraph_dispatcher':dispatcher,'vllm_fl.worker.worker':worker}
    class Loader(importlib.abc.Loader):
        def __init__(self,original,callback):self.original=original;self.callback=callback
        def create_module(self,spec):return self.original.create_module(spec)
        def exec_module(self,module):self.original.exec_module(module);self.callback(module)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname not in targets:return None
            index=sys.meta_path.index(self);sys.meta_path.pop(index)
            try:
                found=None
                for finder in tuple(sys.meta_path):
                    method=getattr(finder,'find_spec',None)
                    if method is not None:
                        found=method(fullname,path,target)
                        if found is not None:break
            finally:sys.meta_path.insert(index,self)
            assert found is not None and found.loader is not None
            found.loader=Loader(found.loader,targets[fullname]);return found
    assert 'vllm_fl.worker.worker' not in sys.modules
    if 'vllm.v1.cudagraph_dispatcher' in sys.modules:dispatcher(sys.modules['vllm.v1.cudagraph_dispatcher'])
    sys.meta_path.insert(0,Finder());atexit.register(save);save()
