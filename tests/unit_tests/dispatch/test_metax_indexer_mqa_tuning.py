# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
from types import SimpleNamespace

import pytest
import torch


def cfg(tp=8, name="glm5_next", heads=32):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type=name, index_n_heads=heads, index_head_dim=128
            )
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, pipeline_parallel_size=1
        ),
    )


@pytest.fixture
def tuning(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.metax import kernel_tuning as kt

    data = dict(
        indexer_mqa=dict(
            BLOCK_M=64, BLOCK_N=64, HEAD_BLOCK=2, num_warps=4, num_stages=1
        )
    )
    monkeypatch.setattr(
        kt, "get_effective_config", lambda: dict(kernel_launch_configs=data)
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "MetaX C550")

    class Tuner:
        def __init__(self):
            self.configs = [object()]
            self.strategy = [None] * 5
            self.cache = {"old_sql_key": "old_sql_value"}
            self.namespace = "old"

        def _set_configs_and_strategy(self, config, strategy):
            self.configs = config
            self.strategy = strategy
            self.namespace = str(config[0])
            self.cache = {}

    tuner = Tuner()
    entry = SimpleNamespace(fn=tuner, kernel_cache=({},))
    monkeypatch.setattr(
        kt,
        "importlib",
        SimpleNamespace(
            import_module=lambda name: SimpleNamespace(_fp8_fp4_mqa_logits_kernel=entry)
        ),
    )
    return kt, data, tuner, entry


@pytest.mark.parametrize(
    "parameters", [(4, "glm5_next", 32), (8, "other", 32), (8, "glm5_next", 64)]
)
def test_unqualified_retains_defaults(tuning, parameters):
    kt, data, tuner, entry = tuning
    assert not kt.configure_indexer_mqa(cfg(*parameters))
    assert tuner.cache == {"old_sql_key": "old_sql_value"}


def test_persistent_cache_is_namespaced_and_idempotent(tuning):
    kt, data, tuner, entry = tuning
    old_cache = tuner.cache
    assert kt.configure_indexer_mqa(cfg())
    assert tuner.configs[0].num_stages == 1
    assert tuner.cache == {}
    assert old_cache == {"old_sql_key": "old_sql_value"}
    entry.kernel_cache[0]["compiled"] = object()
    assert kt.configure_indexer_mqa(cfg())
    data["indexer_mqa"]["num_stages"] = 2
    with pytest.raises(RuntimeError, match="before the first launch"):
        kt.configure_indexer_mqa(cfg())


def test_active_kernel_and_invalid_config_fail_before_mutation(tuning):
    kt, data, tuner, entry = tuning
    entry.kernel_cache[0]["compiled"] = object()
    with pytest.raises(RuntimeError):
        kt.configure_indexer_mqa(cfg())
    assert tuner.namespace == "old"
    entry.kernel_cache[0].clear()
    data["indexer_mqa"]["HEAD_BLOCK"] = 4
    with pytest.raises(ValueError):
        kt.configure_indexer_mqa(cfg())
    assert tuner.namespace == "old"
