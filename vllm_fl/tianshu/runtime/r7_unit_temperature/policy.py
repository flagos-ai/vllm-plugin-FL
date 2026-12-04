# SPDX-License-Identifier: Apache-2.0
"""Install the previously checked neutral-temperature route inside the real r7 worker."""
import hashlib,importlib.util,json,os,sys,functools
from pathlib import Path
BASE=Path(__file__).resolve().parent
SOURCE=BASE.parent/'unit_temperature_v2/policy.py'
def install(mode,directory):
 owner=sys.modules['_native_prefill_live_policy'];original=owner.install
 @functools.wraps(original)
 def worker_install(*args,**kwargs):
  answer=original(*args,**kwargs)
  spec=importlib.util.spec_from_file_location('_r7_actual_unit_temperature_policy',SOURCE)
  module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
  module.install(mode,directory)
  path=Path(directory)/'integration.json'
  path.write_text(json.dumps(dict(actual_worker_install=True,pid=os.getpid(),mode=mode,parent_installer_source=str(Path(original.__code__.co_filename).resolve()),parent_installer_source_sha256=hashlib.sha256(Path(original.__code__.co_filename).read_bytes()).hexdigest(),unit_policy=str(SOURCE),unit_policy_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),adapter_source=str(Path(__file__).resolve()),adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
  return answer
 owner.install=worker_install
