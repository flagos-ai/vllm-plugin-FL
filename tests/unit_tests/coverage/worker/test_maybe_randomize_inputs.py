# Copyright (c) 2026 BAAI. All rights reserved.
"""maybe_randomize_inputs and select platform-default branches on CPU."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

try:
    MR = pytest.importorskip("vllm_fl.worker.model_runner")
except NotImplementedError:
    pytest.skip(
        "model_runner needs an accelerator-shaped platform", allow_module_level=True
    )


def _plain_buffer(self, shape_args, dtype, device):
    """Plain CPU/GPU tensor pair replacing CpuGpuBuffer on hosts without
    a pinned-memory allocator."""
    size = shape_args[0] if shape_args else 1
    self.cpu = torch.zeros(size, dtype=dtype or torch.float32)
    self.gpu = self.cpu


class TestMaybeRandomizeInputs:
    @pytest.fixture(autouse=True)
    def _pin_memory_off(self, monkeypatch):
        # CpuGpuBuffer defaults to pinned host memory; the WSL host has no
        # accelerator allocator. The runner buffers must stay plain CPU
        # tensors for the copy semantics under test.
        from vllm.v1 import utils as v1_utils

        monkeypatch.setattr(
            v1_utils.CpuGpuBuffer,
            "__init__",
            lambda self, *a, dtype=None, device=None, pin_memory=False, **k: (
                _plain_buffer(self, a, dtype, device)
            ),
        )

    @staticmethod
    def _runner(dp_size=4, vocab=64):
        ids = torch.zeros(8, dtype=torch.int64)
        embeds = torch.zeros((8, 4), dtype=torch.float32)
        runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                parallel_config=SimpleNamespace(data_parallel_size=dp_size)
            ),
            model_config=SimpleNamespace(get_vocab_size=lambda: vocab),
            input_ids=SimpleNamespace(gpu=ids),
            inputs_embeds=SimpleNamespace(gpu=embeds),
        )
        return runner, ids, embeds

    def test_no_randomize_passes_through(self):
        runner, ids, _ = self._runner()
        ids.fill_(7)
        with MR.ModelRunnerFL.maybe_randomize_inputs(runner, ids, None):
            assert (ids == 7).all()
        assert (ids == 7).all()

    def test_randomize_ids_overwrites_and_restores(self, monkeypatch):
        monkeypatch.setenv("VLLM_RANDOMIZE_DP_DUMMY_INPUTS", "1")
        runner, ids, _ = self._runner()
        with MR.ModelRunnerFL.maybe_randomize_inputs(runner, ids, None):
            after = ids.clone()
            # randint over [0, vocab) legitimately lands on 0 for individual
            # elements, so "randomized" means at least one nonzero element
            # (P(all-zero) = (1/64)^8); the restore assertion below pins the
            # overwrite/restore contract, and all() here only made the test
            # flaky on real hosts (1 - (63/64)^8 ≈ 12% per run).
            assert (after != 0).any()  # randomized inside
        assert (ids == 0).all()  # zeroed on exit

    def test_randomize_embeds_overwrites_and_restores(self, monkeypatch):
        monkeypatch.setenv("VLLM_RANDOMIZE_DP_DUMMY_INPUTS", "1")
        runner, _, emb = self._runner()
        with MR.ModelRunnerFL.maybe_randomize_inputs(runner, None, emb):
            inside = emb.clone()
            assert (inside != 0).any()
        assert (emb == 0).all()

    def test_dp1_never_randomizes_even_with_env(self, monkeypatch):
        monkeypatch.setenv("VLLM_RANDOMIZE_DP_DUMMY_INPUTS", "1")
        runner, ids, _ = self._runner(dp_size=1)
        ids.fill_(5)
        with MR.ModelRunnerFL.maybe_randomize_inputs(
            runner, ids, None, randomize_inputs=False
        ):
            assert (ids == 5).all()
