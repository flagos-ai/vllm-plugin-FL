# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Triton 3.2 compatibility shim for the FlagGems knobs module."""

from __future__ import annotations

import importlib
import sys
import types

import pytest


def _fake_import(name, *args, **kwargs):
    if name == "triton.knobs":
        raise ModuleNotFoundError("No module named 'triton.knobs'", name="triton.knobs")
    return _ORIG_IMPORT(name, *args, **kwargs)


_ORIG_IMPORT = importlib.import_module


def test_stub_fills_bypass_attributes_for_missing_knobs(monkeypatch):
    import triton

    import vllm_fl

    monkeypatch.delitem(sys.modules, "triton.knobs", raising=False)
    monkeypatch.delattr(triton, "knobs", raising=False)
    monkeypatch.setattr(importlib, "import_module", _fake_import)

    vllm_fl._patch_flag_gems_triton_import_compat()

    knobs = sys.modules["triton.knobs"]
    assert triton.knobs is knobs
    assert hasattr(knobs.autotuning, "adjust_block_size")
    # vLLM's jit_monitor sets this attribute on every start.
    knobs.autotuning.print = True
    assert knobs.runtime.jit_post_compile_hook is None
    assert knobs.runtime.launch_enter_hook is None
    assert knobs.runtime.launch_exit_hook is None


def test_existing_knobs_module_is_left_untouched(monkeypatch):
    import triton

    import vllm_fl

    real = types.ModuleType("triton.knobs")
    real.autotuning = types.SimpleNamespace(adjust_block_size=False, print=False)
    real.runtime = types.SimpleNamespace(
        jit_post_compile_hook="hook",
        launch_enter_hook="enter",
        launch_exit_hook="exit",
    )
    monkeypatch.setitem(sys.modules, "triton.knobs", real)
    monkeypatch.setattr(triton, "knobs", real, raising=False)

    vllm_fl._patch_flag_gems_triton_import_compat()

    assert sys.modules["triton.knobs"] is real
    assert real.autotuning.adjust_block_size is False
    assert real.runtime.jit_post_compile_hook == "hook"
    assert real.runtime.launch_enter_hook == "enter"
    assert real.runtime.launch_exit_hook == "exit"


if __name__ == "__main__":
    pytest.main([__file__])
