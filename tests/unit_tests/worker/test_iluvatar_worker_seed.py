# SPDX-License-Identifier: Apache-2.0
"""CoreX workers must not initialize RNG contexts on GPUs owned by other ranks."""

import ast
import random
from pathlib import Path

import numpy as np
import pytest
import torch


def _worker_seed():
    root = Path(__file__).resolve().parents[3]
    source = root / "vllm_fl/dispatch/backends/vendor/iluvatar/worker/worker.py"
    tree = ast.parse(source.read_text())
    worker = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "IluvatarWorkerFL"
    )
    method = next(
        node
        for node in worker.body
        if isinstance(node, ast.FunctionDef) and node.name == "_set_worker_seed"
    )
    namespace = {"torch": torch}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return namespace["_set_worker_seed"]


@pytest.mark.parametrize("seed", [0, 123, 2147483647])
def test_rank_local_seed_preserves_cpu_rngs_without_all_gpu_seed(monkeypatch, seed):
    called = []

    def forbidden(*args, **kwargs):
        raise AssertionError("all-device seeding creates unused CoreX contexts")

    monkeypatch.setattr(torch, "manual_seed", forbidden)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", forbidden)
    monkeypatch.setattr(torch.cuda, "manual_seed", called.append)
    _worker_seed()(None, seed)
    assert called == [seed]
    assert random.random() == random.Random(seed).random()
    assert np.random.rand() == np.random.RandomState(seed).rand()
    expected = torch.rand(8, generator=torch.Generator().manual_seed(seed))
    torch.testing.assert_close(torch.rand(8), expected, rtol=0, atol=0)


def test_none_seed_preserves_rng_states(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("None must not seed a GPU")

    monkeypatch.setattr(torch.cuda, "manual_seed", forbidden)
    before = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    _worker_seed()(None, None)
    after = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    assert before[0] == after[0]
    assert before[1][0] == after[1][0]
    np.testing.assert_array_equal(before[1][1], after[1][1])
    assert before[1][2:] == after[1][2:]
    torch.testing.assert_close(before[2], after[2], rtol=0, atol=0)


def test_default_worker_keeps_upstream_seed_and_init_tracing():
    root = Path(__file__).resolve().parents[3]
    source = root / "vllm_fl/worker/worker.py"
    tree = ast.parse(source.read_text())
    worker = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "WorkerFL"
    )
    methods = {
        node.name: node for node in worker.body if isinstance(node, ast.FunctionDef)
    }
    calls = []
    namespace = {"set_random_seed": calls.append}
    method = methods["_set_worker_seed"]
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    namespace["_set_worker_seed"](None, 123)
    namespace["_set_worker_seed"](None, None)
    assert calls == [123, None]
    assert any(
        isinstance(decorator, ast.Call)
        and any(
            keyword.arg == "span_name"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value == "Init device"
            for keyword in decorator.keywords
        )
        for decorator in methods["init_device"].decorator_list
    )
