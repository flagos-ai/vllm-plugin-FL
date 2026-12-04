"""Behavioral checks for default activation; no model or GPU work."""
from __future__ import annotations

import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = ROOT / "vllm_fl/tianshu/bootstrap.py"


def load_bootstrap():
    spec = importlib.util.spec_from_file_location("_tianshu_default_test", BOOTSTRAP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("argv", [
    ["vllm", "bench", "serve"],
    ["evalscope", "eval"],
    ["python3", "application.py"],
])
def test_independent_clients_keep_environment_and_import_hooks(argv):
    module = load_bootstrap()
    environ = {"VLLM_PLUGINS": "fl", "UNRELATED_SETTING": "preserve"}
    with patch.dict(os.environ, environ, clear=True), patch.object(sys, "argv", argv):
        before_env = dict(os.environ)
        before_finders = tuple(sys.meta_path)
        assert module.install_defaults() is False
        assert dict(os.environ) == before_env
        assert tuple(sys.meta_path) == before_finders


def test_other_vendor_keeps_normal_behavior():
    module = load_bootstrap()
    with patch.dict(os.environ, {"VLLM_PLUGINS": "fl"}, clear=True), \
         patch.object(sys, "argv", ["vllm", "serve", "model"]), \
         patch.object(module, "_is_corex", return_value=False):
        before = dict(os.environ)
        finders = tuple(sys.meta_path)
        assert module.install_defaults() is False
        assert dict(os.environ) == before
        assert tuple(sys.meta_path) == finders


@pytest.mark.parametrize("environ", [
    {"VLLM_PLUGINS": "fl", "VLLM_FL_TIANSHU_DEFAULTS": "0"},
    {"VLLM_PLUGINS": "another-plugin"},
])
def test_explicit_opt_out_does_not_load_runtime(environ):
    module = load_bootstrap()
    with patch.dict(os.environ, environ, clear=True), \
         patch.object(sys, "argv", ["vllm", "serve", "model"]):
        before = dict(os.environ)
        assert module.install_defaults() is False
        assert dict(os.environ) == before


def test_original_early_launcher_is_not_installed_twice():
    module = load_bootstrap()
    with patch.dict(os.environ, {"VLLM_PLUGINS": "fl"}, clear=True), \
         patch.object(sys, "argv", ["vllm", "serve", "model"]), \
         patch.object(module, "_is_corex", return_value=True), \
         patch.object(module, "_legacy_hooks_present", return_value=True), \
         patch.object(module.runpy, "run_path") as execute:
        assert module.install_defaults() is True
        assert module.install_defaults() is True
        execute.assert_not_called()


def test_official_cli_import_and_child_handoff_preserve_r14():
    spec = importlib.util.find_spec("torch")
    if spec is None:
        pytest.skip("The CoreX competition image is required")
    if "+corex." not in importlib.metadata.version("torch").lower():
        pytest.skip("The CoreX competition image is required")
    profile = json.loads((ROOT / "vllm_fl/tianshu/r14_defaults.json").read_text())
    env = {
        key: value for key, value in os.environ.items()
        if key not in profile
        and not key.startswith(("TIANSHU_", "VLLM_FL_TIANSHU_"))
        and key not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                        "PYTHONDONTWRITEBYTECODE", "VLLM_SERVER_DEV_MODE")
    }
    env["VLLM_PLUGINS"] = "fl"
    probe = r'''
import hashlib,json,os,subprocess,sys
from pathlib import Path
root=Path.cwd()
argv=json.loads((root/'vllm_fl/tianshu/serve_argv.json').read_text())
sys.argv=argv
from vllm.entrypoints.cli.main import main
import torch,flag_gems
from vllm_fl.tianshu.bootstrap import install_defaults
fixture=json.loads((root/'tests/fixtures/tianshu_r14_hook_chain.json').read_text())
def snapshot():
    result=[]
    for finder in sys.meta_path:
        ns=getattr(getattr(type(finder),'find_spec',None),'__globals__',{})
        path=ns.get('__file__')
        if path and '/vllm_fl/tianshu/runtime/' in path:
            p=Path(path)
            result.append({'source':str(p.relative_to(root)),
                           'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    return result
assert snapshot()==fixture['ordered_finders']
assert sys.argv==argv
profile=json.loads((root/'vllm_fl/tianshu/r14_defaults.json').read_text())
runtime=os.environ['VLLM_FL_TIANSHU_RUNTIME_ROOT']
expected={k:v.replace('{source_root}',str(root)).replace('{gems_root}',str(root.parent/'FlagGems')).replace('{runtime_root}',runtime) for k,v in profile.items()}
assert all(os.environ.get(k)==v for k,v in expected.items())
assert torch.get_num_threads()==4
assert os.environ['OPENBLAS_NUM_THREADS']=='1'
assert sys.dont_write_bytecode
assert Path(flag_gems.__file__)==root.parent/'FlagGems/src/flag_gems/__init__.py'
assert install_defaults()
assert snapshot()==fixture['ordered_finders']
child=r"""
import hashlib,json,os,sys
from pathlib import Path
assert 'sitecustomize' in sys.modules
import vllm_fl
from vllm_fl.tianshu.bootstrap import install_defaults
root=Path.cwd()
fixture=json.loads((root/'tests/fixtures/tianshu_r14_hook_chain.json').read_text())
def snapshot():
    result=[]
    for finder in sys.meta_path:
        ns=getattr(getattr(type(finder),'find_spec',None),'__globals__',{})
        path=ns.get('__file__')
        if path and '/vllm_fl/tianshu/runtime/' in path:
            p=Path(path)
            result.append({'source':str(p.relative_to(root)),
                           'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    return result
assert snapshot()==fixture['ordered_finders']
assert install_defaults()
assert snapshot()==fixture['ordered_finders']
record=json.loads((Path(os.environ['VLLM_FL_TIANSHU_RUNTIME_ROOT'])/'framework_defaults'/f'bootstrap_{os.getpid()}.json').read_text())
assert record['inherited_legacy_hooks']
assert sys.dont_write_bytecode
print('CHILD_HANDOFF_OK')
"""
result=subprocess.run([sys.executable,'-c',child],cwd=root,env=os.environ.copy(),text=True,capture_output=True,timeout=60)
assert result.returncode==0,result.stdout+result.stderr
assert 'CHILD_HANDOFF_OK' in result.stdout
print('DEFAULT_PROFILE_AND_CHILD_OK')
'''
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DEFAULT_PROFILE_AND_CHILD_OK" in result.stdout
