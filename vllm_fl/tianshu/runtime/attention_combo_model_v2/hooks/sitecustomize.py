import importlib.util,os,runpy,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
runpy.run_path(str(BASE.parent/'decode_padding_full/hooks/sitecustomize.py'))
s=importlib.util.spec_from_file_location('_combo_model_integration',BASE/'integration.py')
m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
m.install(os.environ['TIANSHU_COMBO_MODE'],os.environ['TIANSHU_COMBO_RECORD_DIR'])
