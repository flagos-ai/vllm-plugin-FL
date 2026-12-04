# SPDX-License-Identifier: Apache-2.0
import importlib.util,json,os,runpy,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
runpy.run_path(str(BASE.parent/'r5_BM8_KV_capacity/hooks_candidate/sitecustomize.py'))
assert os.environ['TIANSHU_EPI_MODE'] in ('control','candidate')
selection=Path(os.environ['TIANSHU_EPI_SELECTION_PATH']);pass
original=sys.modules['_native_prefill_live_policy'];assert 'vllm_fl.worker.worker' not in sys.modules
spec=importlib.util.spec_from_file_location('_r6_epilogue_live_native_policy',BASE/'native_policy.py');policy=importlib.util.module_from_spec(spec);sys.modules[spec.name]=policy;spec.loader.exec_module(policy)
original.install=policy.install
