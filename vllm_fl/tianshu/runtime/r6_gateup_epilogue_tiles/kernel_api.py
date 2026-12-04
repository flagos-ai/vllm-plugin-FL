from _tianshu_release_resources import read_contract as _release_read
# SPDX-License-Identifier: Apache-2.0
import importlib.util,json
from pathlib import Path
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_r6_epilogue_selected_kernel',BASE/'kernel.py');kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
selection=_release_read(BASE / 'epilogue_config.json');pass
def epilogue(integer,asc,wsc,out,projected,rows,diagnostics=False):
    assert integer.shape[0] in (512,4096) and integer.shape[1]==12288 and rows==1 and not diagnostics
    return kernel.launch(integer,asc,wsc,out,selection['selected_config'])
