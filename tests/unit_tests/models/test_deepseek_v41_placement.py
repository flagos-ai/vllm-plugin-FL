# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The local expert policy must be agreed before any peer transfer."""

from types import SimpleNamespace as NS

import pytest

from vllm_fl.models.deepseek_v41 import config as v41


def settings():
    return NS(
        model_config=NS(hf_config=NS(model_type="deepseek_v41")),
        parallel_config=NS(
            tensor_parallel_size=8,
            data_parallel_size=2,
            pipeline_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
        ),
        speculative_config=NS(method="dspark", num_speculative_tokens=1),
        additional_config={
            v41.NODE_EXPERT_PLAN: "plan.json",
            v41.LOCAL_SHARED_EXPERT: True,
            v41.SMALL_HEAD_ATTENTION: True,
            v41.RESIDUAL_SEQUENCE_PARALLEL: True,
            v41.PREFILL_QUERY_PARALLEL: True,
        },
    )


def test_default_and_explicit_policy():
    cfg = settings()
    assert v41.local_expert_config(cfg) == (True, "plan.json")
    cfg.additional_config.pop(v41.NODE_EXPERT_PLAN)
    assert v41.local_expert_config(cfg) == (True, None)
    cfg.additional_config = {}
    assert v41.local_expert_config(cfg) == (False, None)
    assert not v41.uses_node_experts(cfg)


@pytest.mark.parametrize(
    "name,value",
    [
        (v41.NODE_EXPERT_PLAN, ""),
        (v41.NODE_EXPERT_PLAN, None),
        (v41.LOCAL_SHARED_EXPERT, False),
        (v41.LOCAL_SHARED_EXPERT, "1"),
        (v41.RESIDUAL_SEQUENCE_PARALLEL, False),
    ],
)
def test_invalid_plan_options(name, value):
    cfg = settings()
    cfg.additional_config[name] = value
    with pytest.raises(ValueError):
        v41.local_expert_config(cfg)


@pytest.mark.parametrize(
    "key,value",
    [
        ("tensor_parallel_size", 4),
        ("data_parallel_size", 1),
        ("enable_expert_parallel", False),
        ("enable_eplb", True),
        ("pipeline_parallel_size", 2),
    ],
)
def test_unsupported_layout(key, value):
    cfg = settings()
    setattr(cfg.parallel_config, key, value)
    assert not v41.uses_node_experts(cfg)
    with pytest.raises(ValueError):
        v41.local_expert_config(cfg)
