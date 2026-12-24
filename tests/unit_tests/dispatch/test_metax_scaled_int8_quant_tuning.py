# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
from types import SimpleNamespace as NS

import pytest
import torch
import triton


def config(tp=8):
    return NS(
        model_config=NS(
            hf_text_config=NS(model_type="glm5_next_text", hidden_size=4096)
        ),
        parallel_config=NS(tensor_parallel_size=tp, pipeline_parallel_size=1),
    )


@pytest.fixture
def setup(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax import kernel_tuning as kt

    class Tuner:
        def __init__(self):
            self.configs = [
                triton.Config({}, num_warps=w, num_stages=1) for w in (2, 4, 8)
            ]
            self.arg_names = ["hidden_size", "num_tokens", "ROW_BLOCK"]
            self.cache = {}
            self.fn = NS(device_caches={})

    tuner = Tuner()
    symbol = NS(fn=tuner)
    choice = dict(enabled=True, num_warps=4, num_stages=1)
    monkeypatch.setattr(kt, "Autotuner", Tuner)
    monkeypatch.setattr(
        kt,
        "importlib",
        NS(import_module=lambda _: NS(_dynamic_int8_quant_kernel_single_pass=symbol)),
    )
    monkeypatch.setattr(
        kt,
        "get_effective_config",
        lambda: {"kernel_launch_configs": {"scaled_int8_quant": choice}},
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "MetaX C550")
    return kt, tuner, choice


def test_scoped_existing_plan_and_idempotence(setup):
    kt, tuner, _ = setup
    original = tuner.configs[:]
    assert not kt.configure_scaled_int8_quant(config(4))
    assert tuner.configs == original
    assert kt.configure_scaled_int8_quant(config())
    assert tuner.configs == [original[1]]
    tuner.cache["used"] = object()
    assert kt.configure_scaled_int8_quant(config())


def test_late_or_incompatible_installation_fails(setup):
    kt, tuner, _ = setup
    tuner.fn.device_caches[0] = {"used": object()}
    with pytest.raises(RuntimeError, match="before the first"):
        kt.configure_scaled_int8_quant(config())
    tuner.fn.device_caches.clear()
    tuner.arg_names = []
    with pytest.raises(RuntimeError, match="incompatible"):
        kt.configure_scaled_int8_quant(config())


def test_invalid_or_missing_plan_is_explicit(setup):
    kt, tuner, choice = setup
    choice["num_warps"] = 2
    with pytest.raises(ValueError, match="Unsupported"):
        kt.configure_scaled_int8_quant(config())
    choice["num_warps"] = 4
    tuner.configs = []
    with pytest.raises(RuntimeError, match="lacks"):
        kt.configure_scaled_int8_quant(config())
