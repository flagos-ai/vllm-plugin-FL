# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU penalty-statistics builder.

``vllm_fl/dispatch/backends/vendor/gcu/impl/penalties.py`` rebuilds the
prompt occurrence bitmask and output token counts without the unsupported
GCU atomic OR.  The numeric case compares ``bincount_gcu`` against an
independent Python bit/counter oracle; the patch cases check that the
wrapper forwards to the original on non-GCU devices, delegates to the GCU
helper on GCU, and is idempotent.  Fake vLLM modules and ``sys.modules``
entries are restored by the autouse fixture.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _REPOSITORY_ROOT / "vllm_fl/dispatch/backends/vendor/gcu/impl/penalties.py"

_LOADED = False


def _load_under_test():
    """Load ``penalties`` under test once, at test time."""
    global _LOADED, penalties
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location("gcu_penalties_under_test", _SOURCE)
    penalties = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(penalties)
    _LOADED = True


_INJECTED = []


def _install_module(monkeypatch, name, module):
    parent_name, _, child = name.rpartition(".")
    parent = sys.modules.get(parent_name)
    parent_had = parent is not None and hasattr(parent, child)
    parent_previous = getattr(parent, child, None) if parent_had else None
    previous = sys.modules.get(name)
    had = name in sys.modules
    monkeypatch.setitem(sys.modules, name, module)
    if parent is not None:
        monkeypatch.setattr(parent, child, module, raising=False)
    _INJECTED.append((name, previous, had, parent, child, parent_had, parent_previous))
    return module


def _ensure_package(monkeypatch, name):
    parts = name.split(".")
    for index in range(1, len(parts) + 1):
        current = ".".join(parts[:index])
        if current not in sys.modules:
            package = ModuleType(current)
            package.__path__ = []
            _install_module(monkeypatch, current, package)
    return sys.modules[name]


@pytest.fixture(autouse=True)
def _restore_injections():
    _load_under_test()
    yield
    while _INJECTED:
        name, previous, had, parent, child, parent_had, parent_previous = (
            _INJECTED.pop()
        )
        if had:
            sys.modules[name] = previous
        else:
            sys.modules.pop(name, None)
        if parent is not None and parent_had:
            setattr(parent, child, parent_previous)


def _install_fake_penalties(monkeypatch):
    _ensure_package(monkeypatch, "vllm.v1.worker.gpu.sample")
    module = ModuleType("vllm.v1.worker.gpu.sample.penalties")
    module.bincount = lambda *args, **kwargs: ("original", args, kwargs)
    _install_module(monkeypatch, module.__name__, module)
    return module


def _words_reference(prompt_tokens, num_words):
    bits = [0] * num_words
    for token in prompt_tokens:
        bits[token // 32] |= 1 << (token % 32)
    return [value - 2**32 if value >= 2**31 else value for value in bits]


def _counts_reference(output_tokens, vocab_size):
    counts = [0] * vocab_size
    for token in output_tokens:
        counts[token] += 1
    return counts


def _sample_inputs():
    all_ids = np.array(
        [
            [0, 5, 33, 64, 7, 3, 9, 0],
            [11, 2, 11, 1, 0, 0, 0, 0],
            [1, 34, 66, 5, 5, 5, 0, 0],
        ],
        dtype=np.int64,
    )
    prompt_len = np.array([5, 0, 3], dtype=np.int64)
    prefill_len = np.array([8, 4, 3], dtype=np.int64)
    mapping = [2, 0, 1]
    return all_ids, prompt_len, prefill_len, mapping


def test_bincount_gcu_matches_bitmask_and_counter_oracle():
    all_ids, prompt_len, prefill_len, mapping = _sample_inputs()
    num_words, vocab_size = 4, 12
    prompt_bin_mask = torch.full((3, num_words), -1, dtype=torch.int32)
    output_bin_counts = torch.full((3, vocab_size), -1, dtype=torch.int32)

    penalties.bincount_gcu(
        torch.tensor(mapping),
        torch.from_numpy(all_ids),
        torch.from_numpy(prompt_len),
        torch.from_numpy(prefill_len),
        prompt_bin_mask,
        output_bin_counts,
        8,
    )

    expected_mask = torch.zeros(3, num_words, dtype=torch.int32)
    expected_counts = torch.zeros(3, vocab_size, dtype=torch.int32)
    for request in mapping:
        count = int(prefill_len[request])
        prompt_n = int(prompt_len[request])
        tokens = all_ids[request, :count].tolist()
        expected_mask[request] = torch.tensor(
            _words_reference(tokens[:prompt_n], num_words), dtype=torch.int32
        )
        expected_counts[request] = torch.tensor(
            _counts_reference(tokens[prompt_n:], vocab_size), dtype=torch.int32
        )

    assert torch.equal(prompt_bin_mask, expected_mask)
    assert torch.equal(output_bin_counts, expected_counts)


def test_bincount_gcu_ignores_tokens_past_prefill_length():
    all_ids = np.array([[1, 2, 99, 98, 97, 96]], dtype=np.int64)
    prompt_len = np.array([2], dtype=np.int64)
    prefill_len = np.array([2], dtype=np.int64)
    prompt_bin_mask = torch.zeros(1, 4, dtype=torch.int32)
    output_bin_counts = torch.zeros(1, 8, dtype=torch.int32)

    penalties.bincount_gcu(
        torch.tensor([0]),
        torch.from_numpy(all_ids),
        torch.from_numpy(prompt_len),
        torch.from_numpy(prefill_len),
        prompt_bin_mask,
        output_bin_counts,
        2,
    )

    assert torch.equal(
        prompt_bin_mask[0], torch.tensor([6, 0, 0, 0], dtype=torch.int32)
    )
    assert torch.equal(output_bin_counts[0], torch.zeros(8, dtype=torch.int32))


def test_apply_penalties_patch_forwards_non_gcu_calls(monkeypatch):
    target = _install_fake_penalties(monkeypatch)
    original = target.bincount
    assert penalties.apply_penalties_gcu_patch() is True
    assert target.bincount is not original

    positional = (torch.tensor([0, 1]), "prompt", "prefill")
    assert target.bincount(*positional) == ("original", positional, {})
    keyword = {"expanded_idx_mapping": torch.tensor([1])}
    assert target.bincount(**keyword) == ("original", (), keyword)


def test_apply_penalties_patch_delegates_gcu_calls(monkeypatch):
    target = _install_fake_penalties(monkeypatch)
    calls = []

    def recorded(*args, **kwargs):
        calls.append((args, kwargs))
        return "gcu-result"

    monkeypatch.setattr(penalties, "bincount_gcu", recorded)
    penalties.apply_penalties_gcu_patch()

    mapping = SimpleNamespace(device=SimpleNamespace(type="gcu"))
    assert target.bincount(mapping, "prompt", "prefill") == "gcu-result"
    assert target.bincount(expanded_idx_mapping=mapping) == "gcu-result"
    assert calls == [
        ((mapping, "prompt", "prefill"), {}),
        ((), {"expanded_idx_mapping": mapping}),
    ]


def test_apply_penalties_patch_marks_wrapper_and_is_idempotent(monkeypatch):
    target = _install_fake_penalties(monkeypatch)
    assert penalties.apply_penalties_gcu_patch() is True
    wrapper = target.bincount
    assert wrapper._vllm_fl_gcu_bincount is True

    assert penalties.apply_penalties_gcu_patch() is False
    assert target.bincount is wrapper
