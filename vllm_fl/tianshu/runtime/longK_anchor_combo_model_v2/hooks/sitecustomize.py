"""Preserve full verified 4K parent chain, attach final application-kernel update."""
import functools,importlib.abc,importlib.util,os,runpy,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
runpy.run_path(str(BASE.parent/'first_anchor_model_v2/hooks/sitecustomize.py'))
s=importlib.util.spec_from_file_location('_longK_anchor_model_integration',BASE/'integration.py')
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
   policy.install(os.environ['TIANSHU_LONGK_STAGE2_MODE'],os.environ['TIANSHU_LONGK_STAGE2_RECORD_DIR'])
   return value
  module.WorkerFL.__init__=init
class Finder(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname!=TARGET:return None
  index=sys.meta_path.index(self);sys.meta_path.pop(index)
  try:
   spec=None
   for finder in tuple(sys.meta_path):
    if hasattr(finder,'find_spec'):
     spec=finder.find_spec(fullname,path,target)
     if spec is not None:break
  finally:sys.meta_path.insert(index,self)
  assert spec is not None and spec.loader is not None
  spec.loader=Loader(spec.loader);return spec
assert TARGET not in sys.modules
sys.meta_path.insert(0,Finder())
