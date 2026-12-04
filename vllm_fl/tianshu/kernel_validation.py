"""Validate executable kernel contents independently of source debug paths.

Relocating Python source changes DWARF paths. Only nonloaded debug sections are
excluded; executable instructions, constants, symbols, the execution header and
ABI are still compared against the adopted implementation's fingerprints.
"""
from pathlib import Path
import hashlib,json
import importlib.util
_EXACT=None
def _exact_signature(data):
 global _EXACT
 if _EXACT is None:
  path=Path(__file__).parent/'runtime/k8v16_bm8_abi_recovery/binary_signature.py'
  spec=importlib.util.spec_from_file_location('_tianshu_release_elf_signature',path)
  module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);_EXACT=module.signature
 return _EXACT(data)
_DATA=None

def _data():
 global _DATA
 if _DATA is None:_DATA=json.loads(Path(__file__).with_name('kernel_fingerprints.json').read_text())
 return _DATA

def runtime_signature(data):
 value=_exact_signature(data)
 sections={}
 for name,row in value['canonical']['sections'].items():
  if name.startswith('.debug'):
   assert row['flags']==0 and row['type']==1
  else:sections[name]=row
 value['canonical']={'header':value['canonical']['header'],'sections':sections}
 value['non_debug_signature_sha256']=hashlib.sha256(json.dumps(value['canonical'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
 return value

def reference_signature(path):
 return _data()['references'][str(path)]

def reference_binary_sha256(path):
 return reference_signature(path)['full_binary_sha256']

def verify_kernel(compiled,expected):
 data=compiled.kernel
 if hashlib.sha256(data).hexdigest()==expected:return True
 reference=_data()['binaries'].get(expected)
 if reference is None:raise RuntimeError('Missing release kernel fingerprint: '+expected)
 actual=runtime_signature(data)
 if actual['canonical']!=reference['canonical']:raise RuntimeError('Kernel executable or ABI mismatch: '+expected)
 return True

def select_graph_contract(contracts,producer,reducer):
 key=producer.hash+'_'+reducer.hash
 if key in contracts:return key,contracts[key]
 p=runtime_signature(producer.kernel)['canonical'];r=runtime_signature(reducer.kernel)['canonical']
 matches=[(k,v) for k,v in contracts.items() if v['native_signature']['canonical']==p and v['reducer_native_signature']['canonical']==r]
 if len(matches)!=1:raise RuntimeError('No unique qualified executable/ABI graph contract')
 return matches[0]
