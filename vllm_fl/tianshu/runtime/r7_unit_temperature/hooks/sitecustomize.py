# SPDX-License-Identifier: Apache-2.0
import importlib.util,os,runpy,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
runpy.run_path(str(BASE.parent/'r6_gateup_epilogue_service/hooks/sitecustomize.py'))
assert 'vllm_fl.worker.worker' not in sys.modules
spec=importlib.util.spec_from_file_location('_r7_neutral_temperature_worker_adapter',BASE/'policy.py')
policy=importlib.util.module_from_spec(spec);sys.modules[spec.name]=policy;spec.loader.exec_module(policy)
policy.install(os.environ['TIANSHU_UNIT_MODE'],os.environ['TIANSHU_UNIT_RECORD_DIR'])
