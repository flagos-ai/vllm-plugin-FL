#!/usr/bin/env python3
"""Bind release sources, operator-library sources and the fixed vendor ABI.

Run after deliberate source changes, before building the release. This creates
source-integrity metadata, not performance or correctness test results.
"""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
 return h.hexdigest()
def main():
 target=ROOT/'vllm_fl/tianshu/source_manifest.json'
 source={}
 for p in (ROOT/'vllm_fl').rglob('*'):
  if not p.is_file() or p.suffix not in {'.py','.json','.yaml'} or '__pycache__' in p.parts:continue
  if p==target or p.name=='_version.py':continue
  source[str(p.relative_to(ROOT))]=sha(p)
 for name in ['prepare_tianshu_weights.py','freeze_tianshu_sources.py']:
  p=ROOT/'tools'/name;source[str(p.relative_to(ROOT))]=sha(p)
 gems=ROOT.parent/'FlagGems'
 operator={str(p.relative_to(gems)):sha(p) for p in (gems/'src').rglob('*') if p.is_file() and p.suffix in {'.py','.json','.yaml'} and '__pycache__' not in p.parts}
 vendor=ROOT/'vllm_fl/tianshu/vendor_abi.json'
 payload={'schema':1,'framework_base':'570572673ebf0228d54f911d6208f4c666162370','operator_base':'a7620cc191a0b42e040194622c5758b22a7a25dc','sources':source,'operator_sources':operator}
 target.write_text(json.dumps(payload,indent=2)+'\n')
 print(json.dumps({'release_sources':len(source),'operator_sources':len(operator),'vendor_abi_contract':str(vendor)}))
if __name__=='__main__':main()
