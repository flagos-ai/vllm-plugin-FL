# Copyright 2026 FlagOS Contributors

import sys
from types import ModuleType


def test_fused_experts_uses_flaggems_vllm_without_changing_arguments(monkeypatch):
    from vllm_fl.dispatch.backends.flaggems.impl import w8a8_moe

    calls = []
    module = ModuleType("flaggems_vllm")

    def invoke(**kwargs):
        calls.append(kwargs)
        return kwargs["hidden_states"]

    module.fused_experts_impl = invoke
    monkeypatch.setitem(sys.modules, "flaggems_vllm", module)
    value = object()
    assert (
        w8a8_moe._flaggems_fused_experts_impl(hidden_states=value, inplace=False)
        is value
    )
    assert calls == [{"hidden_states": value, "inplace": False}]
