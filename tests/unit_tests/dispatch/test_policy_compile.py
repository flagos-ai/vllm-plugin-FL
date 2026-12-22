# Copyright (c) 2026 BAAI. All rights reserved.

"""Graph-traceability tests for dispatch initialization and policy epochs."""

import torch

from vllm_fl.dispatch.manager import get_default_manager
from vllm_fl.dispatch.policy import PolicyManager, bump_policy_epoch, get_policy_epoch


def test_policy_epoch_is_traceable_after_manager_initialization():
    manager = PolicyManager.get_instance()
    epoch = get_policy_epoch()

    @torch.compile(backend="eager", fullgraph=True)
    def add_policy_epoch(x: torch.Tensor) -> torch.Tensor:
        return x + get_policy_epoch()

    actual = add_policy_epoch(torch.zeros(1))

    torch.testing.assert_close(actual, torch.tensor([float(epoch)]))
    assert manager.get_policy_epoch() == epoch


def test_policy_epoch_is_traceable_before_manager_initialization():
    torch._dynamo.reset()
    previous_instance = PolicyManager._instance
    PolicyManager._instance = None
    try:
        epoch = get_policy_epoch()

        @torch.compile(backend="eager", fullgraph=True)
        def add_policy_epoch(x: torch.Tensor) -> torch.Tensor:
            return x + get_policy_epoch()

        actual = add_policy_epoch(torch.zeros(1))

        assert PolicyManager._instance is None
        torch.testing.assert_close(actual, torch.tensor([float(epoch)]))
    finally:
        PolicyManager._instance = previous_instance


def test_compiled_policy_epoch_observes_policy_changes():
    PolicyManager.get_instance()
    epoch = get_policy_epoch()

    @torch.compile(backend="eager", fullgraph=True)
    def add_policy_epoch(x: torch.Tensor) -> torch.Tensor:
        return x + get_policy_epoch()

    torch.testing.assert_close(
        add_policy_epoch(torch.zeros(1)), torch.tensor([float(epoch)])
    )
    new_epoch = bump_policy_epoch()
    torch.testing.assert_close(
        add_policy_epoch(torch.zeros(1)), torch.tensor([float(new_epoch)])
    )


def test_initialized_manager_is_dynamo_traceable():
    manager = get_default_manager()
    manager.ensure_initialized()
    torch._dynamo.reset()

    @torch.compile(backend="eager", fullgraph=True)
    def add_one(x: torch.Tensor) -> torch.Tensor:
        get_default_manager().ensure_initialized()
        return x + 1

    torch.testing.assert_close(add_one(torch.zeros(1)), torch.ones(1))
