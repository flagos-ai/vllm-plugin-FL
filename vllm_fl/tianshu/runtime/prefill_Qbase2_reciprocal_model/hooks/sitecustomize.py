# Bootstrap helpers without importing the plugin during early child startup.
import importlib.util as _release_util, os as _release_os, sys as _release_sys
from pathlib import Path as _ReleasePath
_release_root=_ReleasePath(_release_os.environ.get('VLLM_FL_TIANSHU_SOURCE_ROOT',str(_ReleasePath(__file__).resolve().parents[5])))
for _release_name,_release_file in [('_tianshu_release_resources','resources.py'),('_tianshu_release_kernel_validation','kernel_validation.py')]:
 if _release_name not in _release_sys.modules:
  _release_spec=_release_util.spec_from_file_location(_release_name,_release_root/'vllm_fl/tianshu'/_release_file)
  _release_module=_release_util.module_from_spec(_release_spec);_release_sys.modules[_release_name]=_release_module;_release_spec.loader.exec_module(_release_module)
"""Complete adopted r13 hooks, then an independently audited long-K tile scope."""
import functools,importlib.abc,importlib.util,os,runpy,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
runpy.run_path(str(BASE.parent/'longK_anchor_combo_model_v2/hooks/sitecustomize.py'))
s=importlib.util.spec_from_file_location('_longK_tiles_model_policy',BASE/'policy.py')
policy=importlib.util.module_from_spec(s);sys.modules[s.name]=policy;s.loader.exec_module(policy)
TARGET='vllm_fl.worker.worker'
class Loader(importlib.abc.Loader):
 def __init__(self,inner):self.inner=inner
 def create_module(self,spec):return self.inner.create_module(spec)
 def exec_module(self,module):
  self.inner.exec_module(module);original=module.WorkerFL.__init__
  @functools.wraps(original)
  def init(owner,*args,**kwargs):
   value=original(owner,*args,**kwargs)
   policy.install(os.environ['TIANSHU_PREFILL_QCOMBO_MODE'],os.environ['TIANSHU_PREFILL_QCOMBO_RECORD_DIR'])
   return value
  module.WorkerFL.__init__=init
class Finder(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname!=TARGET:return None
  index=sys.meta_path.index(self);sys.meta_path.pop(index)
  try:
   spec=None
   for finder in tuple(sys.meta_path):
    method=getattr(finder,'find_spec',None)
    if method is not None:
     spec=method(fullname,path,target)
     if spec is not None:break
  finally:sys.meta_path.insert(index,self)
  assert spec is not None and spec.loader is not None
  spec.loader=Loader(spec.loader);return spec
assert TARGET not in sys.modules
sys.meta_path.insert(0,Finder())
