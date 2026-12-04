import importlib.util,os,runpy,sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
runpy.run_path(str(BASE.parent/'graph_admission_v2/hooks/sitecustomize.py'))
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
integration=load('_decode_padding_model_integration',BASE/'integration.py')
integration.install(os.environ['TIANSHU_PADDING_MODE'],os.environ['TIANSHU_PADDING_RECORD_DIR'])
observer=load('_decode_padding_pinned_Gems_provenance',BASE/'reference_provenance.py')
observer.install(Path(os.environ['TIANSHU_PADDING_RECORD_DIR']).parent/'reference_sdk_records')
