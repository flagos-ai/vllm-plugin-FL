# Copyright (c) 2026 BAAI. All rights reserved.
"""The lazy-stream load_weights contract of the GLM MoE DSA Ascend wrapper.

``vllm_fl/models/glm_moe_dsa.py`` filters the weight stream through a
generator expression before handing it to the upstream loader, so a lazy
upstream loader that iterates the stream must observe every item on its
first pass and nothing on a second one. The module imports vLLM at import
time; this test loads it from source under stubbed ``vllm.*`` modules so it
runs without a vLLM install (the base file
``tests/unit_tests/models/test_glm_moe_dsa.py`` needs the real wheel).
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SOURCE = Path(__file__).resolve().parents[4] / "vllm_fl/models/glm_moe_dsa.py"
_MODULE_NAME = "fl_cov_glm_moe_dsa_under_test"


class RecordingBase:
    """Recording stand-in for vLLM's GlmMoeDsaForCausalLM."""

    def __init__(self, *, vllm_config, prefix=""):
        self.vllm_config = vllm_config
        self.prefix = prefix

    def load_weights(self, weights):
        self.loaded = list(weights)
        return set()


@pytest.fixture
def glm_module(monkeypatch):
    """Load vllm_fl/models/glm_moe_dsa.py with the vllm surface stubbed.

    Only the two vllm imports the module performs at import time are faked:
    ``vllm.config.VllmConfig`` (type annotation) and the upstream base class
    ``vllm.model_executor.models.deepseek_v2.GlmMoeDsaForCausalLM``. The FL
    module itself is executed from source so its real logic is under test.
    """
    vllm = ModuleType("vllm")
    vllm.__path__ = []
    vllm_config = ModuleType("vllm.config")

    class VllmConfig:
        pass

    vllm_config.VllmConfig = VllmConfig
    model_executor = ModuleType("vllm.model_executor")
    model_executor.__path__ = []
    models_pkg = ModuleType("vllm.model_executor.models")
    models_pkg.__path__ = []
    deepseek_v2 = ModuleType("vllm.model_executor.models.deepseek_v2")
    deepseek_v2.GlmMoeDsaForCausalLM = RecordingBase

    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.config", vllm_config)
    monkeypatch.setitem(sys.modules, "vllm.model_executor", model_executor)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", models_pkg)
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.models.deepseek_v2", deepseek_v2
    )

    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _MODULE_NAME, module)
    spec.loader.exec_module(module)
    return module


def test_load_weights_consumes_the_lazy_stream_exactly_once(monkeypatch, glm_module):
    """load_weights works with generators (the Iterable contract).

    The FL wrapper filters the weight stream through a generator expression
    before handing it to the upstream loader, so a lazy upstream loader that
    iterates the stream must observe every item on its first pass and
    nothing on a second one.
    """

    def counting_load(self, weights):
        del self
        assert list(weights), "the generator must yield items"
        assert not list(weights), "the generator must be exhausted"
        return {"ok"}

    monkeypatch.setattr(RecordingBase, "load_weights", counting_load)
    model = object.__new__(glm_module.GlmMoeDsaForCausalLM)

    weights = iter([("a.b", 1), ("rot.weight", 2), ("c.d", 3)])
    assert model.load_weights(weights) == {"ok"}
