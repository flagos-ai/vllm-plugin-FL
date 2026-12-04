"""Source-root aware static configuration for the adopted runtime."""
from pathlib import Path
import json,os

def source_root():
 return Path(os.environ.get("VLLM_FL_TIANSHU_SOURCE_ROOT",str(Path(__file__).resolve().parents[2]))).resolve()

def read_contract(path):
 def expand(value):
  if isinstance(value,str):return value.replace("@source_root@",str(source_root()))
  if isinstance(value,list):return [expand(x) for x in value]
  if isinstance(value,dict):return {expand(k):expand(v) for k,v in value.items()}
  return value
 return expand(json.loads(Path(path).read_text()))

def gems_root():
 return Path(os.environ.get("VLLM_FL_TIANSHU_GEMS_SOURCE_ROOT",str(source_root().parent/"FlagGems"))).resolve()


def verify_release_sources(root):
 """Fail on changed source or vendor ABI; never validate against old reports."""
 import hashlib,importlib.metadata
 def sha(path):
  h=hashlib.sha256()
  with Path(path).open('rb') as f:
   for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
  return h.hexdigest()
 def check(path,expected):
  if not Path(path).is_file() or sha(path)!=expected:raise RuntimeError('Release source/ABI mismatch: '+str(path))
 manifest=json.loads((root/'vllm_fl/tianshu/source_manifest.json').read_text())
 actual_package=Path(__file__).resolve().parents[1]
 for rel,expected in manifest['sources'].items():
  check(root/rel,expected)
  if rel.startswith('vllm_fl/') and rel.endswith('.py'):
   check(actual_package/rel[len('vllm_fl/'):],expected)
 for rel,expected in manifest['operator_sources'].items():check(gems_root()/rel,expected)
 for path,expected in json.loads((root/'vllm_fl/tianshu/vendor_abi.json').read_text()).items():check(path,expected)
 for name,expected in {'torch':'2.10.0+corex.4.5.0','vllm':'0.24.0+empty','flagtree':'0.6.2a3+iluvatar3.6'}.items():
  if importlib.metadata.version(name)!=expected:raise RuntimeError('Vendor version mismatch: '+name)
 return {'sources':len(manifest['sources']),'operator_sources':len(manifest['operator_sources'])}
