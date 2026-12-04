# SPDX-License-Identifier: Apache-2.0
import importlib.util,os,runpy,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
runpy.run_path(str(BASE.parent/'r7_unit_temperature/hooks/sitecustomize.py'))
assert 'vllm_fl.worker.worker' not in sys.modules
spec=importlib.util.spec_from_file_location('_r8_exponential_race_worker_adapter',BASE/'policy.py')
module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
module.wrap(os.environ['TIANSHU_RACE_MODE'],os.environ['TIANSHU_RACE_RECORD_DIR'])
