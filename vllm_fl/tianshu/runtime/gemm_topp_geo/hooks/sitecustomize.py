# SPDX-License-Identifier: Apache-2.0
"""Current CV/default scheduler plus strictTopP32Kgeo and guarded M2048 GEMM."""
import os
from pathlib import Path
import runpy
BASE=Path(__file__).resolve().parents[2]
mode=os.environ['TIANSHU_TOPP_PRECISION_SERVICE_MODE']
assert mode in ('control','candidate')
assert os.environ['TIANSHU_PREFILL_GEMM_TILES_PROBE']==('1' if mode=='candidate' else '0')
runpy.run_path(str(BASE/'gemm_topp_geo/hooks/compose_top_p.py'))
# Register the existing GEMM finder without composing its old base twice.
sql_hook=(BASE/'sql_workflow/hooks/sitecustomize.py').resolve()
original=runpy.run_path
skipped=0

def dispatch(path,*args,**kwargs):
    global skipped
    if Path(path).resolve()==sql_hook:
        skipped+=1
        return {}
    return original(path,*args,**kwargs)

runpy.run_path=dispatch
try:
    original(str(BASE/'prefill_gemm_tiles/hooks/sitecustomize.py'))
    assert skipped==1
finally:
    runpy.run_path=original
