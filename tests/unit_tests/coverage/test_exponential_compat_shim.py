# Copyright (c) 2026 BAAI. All rights reserved.

"""Contracts for the generator-aware ``Tensor.exponential_`` compatibility shim.

``vllm_fl/patches/exponential_compat.py`` installs a wrapper because the
Enflame torch_gcu 2.11 flag_gems kernel for ``aten::exponential_`` rejects the
``generator`` keyword that vLLM's sampler passes.  These contracts pin the
three shim branches (generator forwarded, generator rejected with a one-time
warning, no generator) and the install/idempotency guard.  The file is a
shared compatibility patch rather than a vendor kernel, so it is not gated on
``FL_TEST_PLATFORM`` and runs on CPU.
"""

import logging
from types import SimpleNamespace

import torch

from vllm_fl.patches import exponential_compat


def test_shim_without_generator_delegates_to_aten():
    tensor = torch.zeros(4)

    returned = exponential_compat._exponential_compat(tensor, lambd=2.0)

    assert returned is tensor
    assert (tensor >= 0).all()


def test_shim_forwards_supported_generator():
    tensor = torch.zeros(4)
    generator = torch.Generator().manual_seed(7)

    returned = exponential_compat._exponential_compat(tensor, generator=generator)

    assert returned is tensor
    assert (tensor >= 0).all()


def _counting_records(caplog, needle):
    return [record for record in caplog.records if needle in record.getMessage()]


def test_shim_warns_once_and_falls_back_when_generator_rejected(monkeypatch, caplog):
    accepted = []

    def fake_exponential_(tensor, lambd=1.0, generator=None):
        if generator is not None:
            raise TypeError("exponential_() got an unexpected keyword argument")
        accepted.append(lambd)
        return tensor

    monkeypatch.setattr(
        torch,
        "ops",
        SimpleNamespace(aten=SimpleNamespace(exponential_=fake_exponential_)),
    )
    monkeypatch.setattr(exponential_compat, "_warned", False)

    with caplog.at_level(logging.WARNING):
        first = torch.zeros(2)
        returned = exponential_compat._exponential_compat(
            first, lambd=3.0, generator=object()
        )
        second = torch.zeros(2)
        exponential_compat._exponential_compat(second, generator=object())

    assert returned is first
    assert accepted == [3.0, 1.0]
    assert exponential_compat._warned is True
    assert len(_counting_records(caplog, "ignores the generator")) == 1


def test_apply_installs_once_and_is_idempotent(monkeypatch):
    monkeypatch.setattr(exponential_compat, "_installed", False)
    monkeypatch.setattr(torch.Tensor, "exponential_", torch.Tensor.exponential_)

    assert exponential_compat.apply_exponential_compat() is True
    assert torch.Tensor.exponential_ is exponential_compat._exponential_compat
    assert exponential_compat.apply_exponential_compat() is False
