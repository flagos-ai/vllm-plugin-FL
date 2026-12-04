import importlib.util,os,runpy,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
# Original qualified attention observer/rebind, then original actual TopP ctor hook.
runpy.run_path(str(BASE.parent/'attention_combo_model_v2/hooks/sitecustomize.py'))
s=importlib.util.spec_from_file_location('_attention_topp64_integration',BASE/'integration.py')
m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
m.wrap(os.environ['TIANSHU_SINGLE_TOKEN_MODE'],os.environ['TIANSHU_SINGLE_TOKEN_RECORD_DIR'])
