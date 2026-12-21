from types import SimpleNamespace

import pytest
import torch

from vllm_fl.patches.flaggems_autotune import patch_flaggems_autotune


@pytest.mark.parametrize(
    "implementation,ordered",
    [
        ("triton_hip_graph_replay_v1", True),
        ("triton_cuda_graph_replay_v1", True),
        ("triton_do_bench", False),
        (None, False),
    ],
)
def test_replay_tuning_waits_before_warmup(monkeypatch, implementation, ordered):
    tuner = pytest.importorskip("flag_gems.utils.libentry").LibTuner
    calls = []
    stream = SimpleNamespace(synchronize=lambda: calls.append("wait"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)

    def bench(self, tensor, *, config):
        calls.append("warmup")
        return tensor, config

    monkeypatch.setattr(tuner, "_bench", bench)
    assert patch_flaggems_autotune()
    assert not patch_flaggems_autotune()
    protocol = (
        SimpleNamespace(implementation=implementation) if implementation else None
    )
    instance = SimpleNamespace(benchmark_protocol=protocol)
    assert tuner._bench(instance, "input", config=4) == ("input", 4)
    assert calls == (["wait", "warmup"] if ordered else ["warmup"])
