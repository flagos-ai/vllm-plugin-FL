from _tianshu_release_resources import gems_root as _release_gems_root
"""Observe actual pinned SDK imports; no operator, graph, scheduler or model changes."""
import atexit,hashlib,importlib.abc,json,os,sys
from pathlib import Path
REFERENCE=(_release_gems_root()/'src').resolve()
def install(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    def write(phase):
        if 'flag_gems' not in sys.modules:return
        module=sys.modules['flag_gems']
        assert Path(module.__file__).resolve().is_relative_to(REFERENCE)
        loaded={}
        for name,mod in tuple(sys.modules.items()):
            filename=getattr(mod,'__file__',None)
            if not filename:continue
            path=Path(filename).resolve()
            required=name=='flag_gems' or name.startswith(('flag_gems.','_iluvatar.'))
            if required:assert path.is_relative_to(REFERENCE),(name,str(path))
            if path.is_relative_to(REFERENCE):
                loaded[name]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        record=dict(complete=True,pid=os.getpid(),phase=phase,official_tag='a7620cc191a0b42e040194622c5758b22a7a25dc',
            actual_reference_source=str(REFERENCE),all_observed_Gems_from_reference=True,
            metadata_version_not_source_proof=getattr(module,'__version__',None),modules=loaded)
        file=directory/('modules_'+str(os.getpid())+'.json');temp=file.with_suffix('.tmp')
        temp.write_text(json.dumps(record,indent=2)+'\n');temp.replace(file)
    class Loader(importlib.abc.Loader):
        def __init__(self,original):self.original=original
        def create_module(self,spec):return self.original.create_module(spec)
        def exec_module(self,module):
            self.original.exec_module(module);write('post_import')
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target=None):
            if fullname!='flag_gems':return None
            index=sys.meta_path.index(self);sys.meta_path.pop(index)
            try:
                spec=None
                for finder in tuple(sys.meta_path):
                    method=getattr(finder,'find_spec',None)
                    if method is not None:
                        spec=method(fullname,path,target)
                        if spec is not None:break
            finally:sys.meta_path.insert(index,self)
            assert spec is not None and spec.loader is not None
            spec.loader=Loader(spec.loader);return spec
    if 'flag_gems' in sys.modules:write('already_loaded')
    else:sys.meta_path.insert(0,Finder())
    atexit.register(write,'atexit')
