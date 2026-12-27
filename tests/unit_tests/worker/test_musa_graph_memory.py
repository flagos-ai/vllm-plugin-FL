# Copyright (c) 2026 BAAI. All rights reserved.
"""Check memory accounting in the worker independently of native capture."""

import __future__

import ast
from contextlib import nullcontext
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "vllm_fl/worker"

MIB = 1 << 20


class Mode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


def _method(filename, class_name, method_name, namespace):
    path = SOURCE / filename
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    cls = next(n for n in module.body if getattr(n, "name", None) == class_name)
    method = next(n for n in cls.body if getattr(n, "name", None) == method_name)
    method.decorator_list = []
    exec(
        compile(
            ast.Module(body=[method], type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        namespace,
    )
    return namespace[method_name]


@pytest.mark.parametrize(
    "device, non_kv_mib, estimate_enabled, expected_mib, error_count",
    [
        ("musa", 60, True, -10, 1),
        ("musa", 50, True, 0, 1),
        ("musa", 40, True, 10, 0),
        ("cuda", 60, True, -10, 0),
        ("musa", 60, False, 20, 0),
    ],
)
def test_exhausted_budget_diagnostics_preserve_accounting(
    device, non_kv_mib, estimate_enabled, expected_mib, error_count
):
    profile = NS(
        total_consumed=30 * MIB,
        transient_peak_headroom=(non_kv_mib - 30) * MIB,
        non_kv_cache_memory=non_kv_mib * MIB,
        after_profile=NS(free_memory=70 * MIB),
    )
    runner = NS(
        device=device + ":0",
        cache_config=NS(kv_cache_memory_bytes=None, gpu_memory_utilization=0.8),
        init_snapshot=NS(total_memory=100 * MIB, free_memory=100 * MIB),
        requested_memory=80 * MIB,
        model_runner=NS(
            model_memory_usage=30 * MIB,
            profile_run=Mock(),
            profile_cudagraph_memory=Mock(return_value=30 * MIB),
        ),
        vllm_config=NS(compilation_config=NS(cudagraph_mode=Mode.PIECEWISE)),
        model_config=NS(multimodal_config=object()),
        parallel_config=NS(_api_process_count=2),
    )
    logger = Mock()
    reserve = Mock(side_effect=lambda amount, *_: amount)
    method = _method(
        "worker.py",
        "WorkerFL",
        "determine_available_memory",
        {
            "current_platform": NS(
                device_type=device,
                is_cuda_alike=lambda: True,
                torch_device_fn=NS(
                    mem_get_info=Mock(return_value=(70 * MIB, 100 * MIB))
                ),
            ),
            "maybe_apply_startup_plan": Mock(),
            "memory_profiling": lambda *args, **kwargs: nullcontext(profile),
            "nullcontext": nullcontext,
            "CUDAGraphMode": Mode,
            "envs": NS(VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=estimate_enabled),
            "logger": logger,
            "init_logger": Mock(return_value=Mock()),
            "format_gib": str,
            "reserve_mm_ipc_gpu_memory": reserve,
        },
    )
    assert method(runner) == expected_mib * MIB
    runner.model_runner.profile_run.assert_called_once()
    runner.model_runner.profile_cudagraph_memory.assert_called_once()
    reserve.assert_called_once_with(
        expected_mib * MIB, runner.model_config.multimodal_config, 2
    )
    assert logger.error.call_count == error_count
    if error_count:
        message, *values = logger.error.call_args.args
        assert values == [
            runner.device,
            80 * MIB,
            non_kv_mib * MIB,
            30 * MIB,
            (non_kv_mib - 30) * MIB,
            30 * MIB,
            30 * MIB,
            expected_mib * MIB,
            100 * MIB,
            70 * MIB,
            100 * MIB,
        ]
        assert "MUSA KV cache memory budget exhausted" in message % tuple(values)
