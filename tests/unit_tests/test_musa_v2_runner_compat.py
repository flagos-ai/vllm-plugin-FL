# Copyright (c) 2026 BAAI. All rights reserved.

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

_WORKER_SOURCE = Path(__file__).resolve().parents[2] / "vllm_fl/worker/worker.py"


def _cuda_to_musa_map():
    parsed = ast.parse(_WORKER_SOURCE.read_text(encoding="utf-8"))
    for node in parsed.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_CUDA_TO_MUSA_FOR_V2"
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("_CUDA_TO_MUSA_FOR_V2 not found in worker.py")


def _compile_v2_compat():
    """Compile the V2 compat definitions without importing the vLLM stack."""
    parsed = ast.parse(_WORKER_SOURCE.read_text(encoding="utf-8"))
    body = [
        node
        for node in parsed.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in {"_distinct_cuda_alias", "_install_v2_runner_compat"}
        )
        or (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "_CUDA_TO_MUSA_FOR_V2"
        )
    ]
    return compile(ast.Module(body=body, type_ignores=[]), str(_WORKER_SOURCE), "exec")


@pytest.fixture
def v2_compat(monkeypatch):
    mapping = _cuda_to_musa_map()
    torch_module = ModuleType("torch")
    torch_module.cuda = SimpleNamespace(is_available=lambda: False)
    musa = SimpleNamespace(**{name: Mock(name=name) for name in set(mapping.values())})
    torch_module.musa = musa
    # ``patch_accelerator_missing_attrs`` runs at plugin registration, before the
    # worker is created, so the accelerator alias already points at torch_musa.
    torch_module.accelerator = SimpleNamespace(synchronize=musa.synchronize)

    vllm = ModuleType("vllm")
    vllm_v1 = ModuleType("vllm.v1")
    vllm_worker = ModuleType("vllm.v1.worker")
    vllm_gpu = ModuleType("vllm.v1.worker.gpu")
    vllm_gpu.buffer_utils = SimpleNamespace(is_uva_available=lambda: True)
    vllm.v1 = vllm_v1
    vllm_v1.worker = vllm_worker
    vllm_worker.gpu = vllm_gpu
    for name, module in {
        "torch": torch_module,
        "vllm": vllm,
        "vllm.v1": vllm_v1,
        "vllm.v1.worker": vllm_worker,
        "vllm.v1.worker.gpu": vllm_gpu,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)

    namespace = {
        "torch": torch_module,
        # The dispatch warmup is unrelated to the binding contract under test.
        "_install_v2_dispatch_warmup": Mock(),
    }
    exec(_compile_v2_compat(), namespace)
    namespace["_install_v2_runner_compat"]()
    return torch_module, musa


def test_synchronize_binding_is_distinct_from_the_accelerator_alias(v2_compat):
    torch_module, musa = v2_compat

    assert torch_module.accelerator.synchronize is musa.synchronize
    assert torch_module.cuda.synchronize is not torch_module.accelerator.synchronize
    assert torch_module.cuda.synchronize is not musa.synchronize
    assert torch_module.cuda.synchronize.__name__ == "synchronize"

    torch_module.cuda.synchronize(1, non_blocking=True)
    musa.synchronize.assert_called_once_with(1, non_blocking=True)


def test_dynamo_handler_table_accepts_both_synchronize_names(v2_compat):
    """Mirror the torch >= 2.12 ``register()`` block that asserts uniqueness."""
    torch_module, _ = v2_compat
    handlers = {}

    def register(*fns):
        for fn in fns:
            assert fn not in handlers, fn
            handlers[fn] = fn

    register(torch_module.accelerator.synchronize, torch_module.cuda.synchronize)
    assert len(handlers) == 2


def test_unaliased_cuda_names_keep_the_vendor_function(v2_compat):
    torch_module, musa = v2_compat

    assert torch_module.cuda.set_device is musa.set_device
    assert torch_module.cuda.current_stream is musa.current_stream
    assert torch_module.cuda.get_device_properties is musa.get_device_properties
