# Copyright (c) 2026 BAAI. All rights reserved.

"""The 0.36 NVIDIA factory must work without the removed 0.32 runner stack."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock


def test_nvidia_worker_constructs_upstream_runner(monkeypatch):
    from vllm.v1.worker.gpu import model_runner
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    assert NvidiaWorkerFL._make_model_runner is Worker._make_model_runner
    monkeypatch.setitem(sys.modules, "vllm_fl.worker.model_runner", None)
    factory = Mock(spec=model_runner.GPUModelRunner)
    monkeypatch.setattr(model_runner, "GPUModelRunner", factory)
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(is_mm_encoder_only=False), device=object()
    )
    assert NvidiaWorkerFL._make_model_runner(worker) is factory.return_value
    factory.assert_called_once_with(worker.vllm_config, worker.device)
