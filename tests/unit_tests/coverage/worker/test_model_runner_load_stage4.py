# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: load_model orchestration head.

``load_model`` (87 missing) begins with io-dump env initialization, the
model-loading profiler context, loader resolution, lora wrapping and
drafter delegation. Driven with a recording loader double; assertions
land on the orchestration order and the dummy-weights flag.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace as NS

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

from tests.unit_tests.coverage.worker.test_model_runner_stage4 import (
    _method,
)
from tests.unit_tests.coverage.worker.test_model_runner_update_states_stage4 import (
    _update_runner,
)

_COMMON = {
    "get_pp_group": lambda: NS(is_last_rank=True),
    "DeviceMemoryProfiler": lambda: _NullCtx(),
}


class _NullCtx:
    def __enter__(self):
        return NS(consumed_memory=0, max_consumed_memory=0)

    def __exit__(self, *a):
        return False


def _load_runner():
    runner = _update_runner(
        model_config=NS(model="test/model", enforce_eager=True, multimodal_config=None),
        parallel_config=NS(
            enable_eplb=False,
            use_ubatching=False,
            tensor_parallel_size=1,
            data_parallel_size=1,
        ),
        load_config=NS(load_format="dummy"),
        lora_config=None,
    )
    runner.jit_warmup_registry = NS(activate=lambda: contextlib.nullcontext())
    runner._setup_eagle3_aux_hidden_state_outputs = lambda: None
    runner.get_model = lambda: runner.model if hasattr(runner, "model") else None
    runner.vllm_config = NS(
        model_config=runner.model_config,
        compilation_config=NS(
            mode=None,
            pass_pipeline=None,
            cudagraph_mode=NS(
                name="NONE",
                has_full_cudagraphs=lambda: False,
                has_piecewise_cudagraphs=lambda: False,
                decode_mode=lambda: None,
                separate_routine=lambda: False,
            ),
            compile_sizes=[],
            static_forward_context={},
            ignore_unused_inputs=False,
            cache_dir="/tmp",
        ),
    )
    runner.compilation_config = runner.vllm_config.compilation_config
    return runner


class TestLoadModelStage4:
    def _fn(self):
        return _method("ModelRunnerFL", "load_model", patches=_COMMON)

    def test_loader_invoked_with_vllm_config(self):
        runner = _load_runner()
        loaded = []

        def fake_loader(cfg):
            assert cfg is runner.load_config
            return NS(
                load_model=lambda **kw: (
                    loaded.append(kw["model_config"]),
                    torch.nn.Linear(2, 2),
                )[1]
            )

        import vllm_fl.worker.model_runner as mod

        saved = mod.get_model_loader
        mod.get_model_loader = fake_loader
        try:
            runner.init_io_dump_from_env = lambda eager: None
            self._fn()(runner, load_dummy_weights=True)
        finally:
            mod.get_model_loader = saved
        assert loaded == [runner.model_config]
        assert isinstance(runner.model, torch.nn.Linear)
        # dummy flag rewrote the load format
        assert runner.load_config.load_format == "dummy"

    def test_lora_model_wrapped_when_configured(self):

        runner = _load_runner()
        runner.lora_config = NS()
        wrapped = []
        runner.load_lora_model = lambda model, cfg, device: (
            wrapped.append(model) or model
        )

        def fake_loader(cfg):
            return NS(load_model=lambda **kw: "BASE-MODEL")

        import vllm_fl.worker.model_runner as mod

        saved = mod.get_model_loader
        mod.get_model_loader = fake_loader
        try:
            runner.init_io_dump_from_env = lambda eager: None
            self._fn()(runner)
        finally:
            mod.get_model_loader = saved
        assert wrapped == ["BASE-MODEL"]
        assert runner.model == "BASE-MODEL"
