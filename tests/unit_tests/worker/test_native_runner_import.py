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


def test_native_vendor_capture_imports(monkeypatch):
    # Import vendor entry points against real 0.36 modules, including lazy
    # dependencies previously supplied by the deleted runner.
    from vllm import platforms
    from vllm.v1.worker.gpu import cudagraph_utils

    from vllm_fl.dispatch.backends.vendor.gcu.impl import mamba_copy
    from vllm_fl.dispatch.backends.vendor.kunlunxin import patch
    from vllm_fl.dispatch.backends.vendor.thead.patches import v2_runner_compat as thead
    from vllm_fl.dispatch.backends.vendor.txda.patches import (
        block_table_native,
        mamba_align,
        v2_runner_compat as txda,
    )
    from vllm_fl.worker.graph_capture import device_graph_capture

    # Exercise the real lazy imports and patch targets. Isolate only the
    # hardware probes and the unrelated TXDA memory/kernel installers.
    original = cudagraph_utils.graph_capture
    for installer in (thead, txda):
        with monkeypatch.context() as patcher:
            patcher.setattr(cudagraph_utils, "graph_capture", original)
            patcher.setattr(installer, "mapped_host_buffers_available", lambda: True)
            if installer is txda:
                patcher.setattr(txda, "_installed", False)
                patcher.setattr(txda, "install_cuda_aliases", lambda: None)
                patcher.setattr(mamba_align, "install_mamba_align_native", lambda: None)
                patcher.setattr(
                    block_table_native, "install_block_table_native", lambda: None
                )
            installer.install_v2_runner_compat()
            assert cudagraph_utils.graph_capture is device_graph_capture
        assert cudagraph_utils.graph_capture is original
    with monkeypatch.context() as patcher:
        patcher.setattr(
            platforms, "current_platform", SimpleNamespace(vendor_name="enflame")
        )
        patcher.setattr(
            mamba_copy, "_install_mamba_hooks", Mock(side_effect=AssertionError)
        )
        mamba_copy.apply_mamba_copy_gcu_patch()
    staged = []
    patch.patch_v2_graph_capture(staged)
    assert staged[0][:4] == (
        cudagraph_utils,
        "graph_capture",
        cudagraph_utils.graph_capture,
        device_graph_capture,
    )


def test_extensible_kv_negotiation():
    import pytest

    from vllm.v1.worker.gpu_worker import Worker

    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL
    from vllm_fl.worker.worker import WorkerFL

    cache = SimpleNamespace(enable_extensible_kv_cache=True)
    worker = object.__new__(WorkerFL)
    worker.vllm_config = SimpleNamespace(cache_config=cache)
    worker.cache_config = cache
    assert worker.extensible_kv_cache_unsupported_reason()
    with pytest.raises(NotImplementedError, match="fixed-size"):
        worker.compile_or_warm_up_model()
    worker.disable_extensible_kv_cache()
    assert not cache.enable_extensible_kv_cache
    for name in (
        "initialize_from_config",
        "compile_or_warm_up_model",
        "extend_kv_cache",
    ):
        assert getattr(NvidiaWorkerFL, name) is getattr(Worker, name)
