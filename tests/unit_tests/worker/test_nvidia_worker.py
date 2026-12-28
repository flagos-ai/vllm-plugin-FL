# Copyright (c) 2026 BAAI. All rights reserved.

"""NVIDIA worker/platform contracts for the native vLLM CUDA wheel."""

import pytest

from tests.utils.device_utils import get_backend

pytestmark = pytest.mark.skipif(
    get_backend() != "nvidia", reason="NVIDIA-specific test"
)


@pytest.fixture(scope="module", autouse=True)
def initialize_nvidia_platform():
    # Resolve the real plugin entry point before importing CUDA internals.
    from vllm.platforms import current_platform

    from vllm_fl.nvidia_platform import NvidiaPlatformFL

    assert isinstance(current_platform, NvidiaPlatformFL)


def test_nvidia_platform_keeps_native_cuda_semantics():
    from vllm.platforms import PlatformEnum
    from vllm.platforms.cuda import CudaPlatform

    from vllm_fl.nvidia_platform import NvidiaPlatformFL

    assert issubclass(NvidiaPlatformFL, CudaPlatform)
    assert NvidiaPlatformFL._enum == PlatformEnum.CUDA
    platform = NvidiaPlatformFL()
    assert platform.is_cuda()
    assert not platform.is_out_of_tree()


def test_nvidia_platform_selects_target_version_worker_wrapper(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm.platforms.cuda import CudaPlatform

    from vllm_fl.nvidia_platform import NvidiaPlatformFL

    parallel_config = SimpleNamespace(
        worker_cls=None,
        disable_custom_all_reduce=True,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(fuse_allreduce_rms=False)
        ),
    )

    with monkeypatch.context() as state:
        state.setattr(NvidiaPlatformFL, "dist_backend", NvidiaPlatformFL.dist_backend)
        state.delenv("FLAGCX_PATH", raising=False)
        with patch.object(CudaPlatform, "check_and_update_config") as native_update:
            NvidiaPlatformFL.check_and_update_config(vllm_config)

        assert NvidiaPlatformFL.dist_backend == CudaPlatform.dist_backend

    assert parallel_config.worker_cls == "vllm_fl.worker.nvidia_worker.NvidiaWorkerFL"
    assert parallel_config.disable_custom_all_reduce is True
    native_update.assert_called_once_with(vllm_config)


def test_nvidia_platform_keeps_native_cuda_communication(monkeypatch):
    from unittest.mock import patch

    from vllm.platforms.cuda import CudaPlatform

    from vllm_fl.nvidia_platform import NvidiaPlatformFL

    with monkeypatch.context() as state:
        state.setattr(NvidiaPlatformFL, "dist_backend", NvidiaPlatformFL.dist_backend)
        state.delenv("FLAGCX_PATH", raising=False)
        with (
            patch.object(
                CudaPlatform,
                "get_device_communicator_cls",
                return_value="native.cuda.Communicator",
            ) as native_communicator,
            patch.object(
                CudaPlatform,
                "use_custom_allreduce",
                return_value=True,
            ) as native_custom_allreduce,
        ):
            communicator = NvidiaPlatformFL.get_device_communicator_cls()
            use_custom_allreduce = NvidiaPlatformFL.use_custom_allreduce()

        assert NvidiaPlatformFL.dist_backend == CudaPlatform.dist_backend

    assert communicator == "native.cuda.Communicator"
    assert use_custom_allreduce is True
    native_communicator.assert_called_once_with()
    native_custom_allreduce.assert_called_once_with()


def test_nvidia_platform_uses_flagcx_when_configured(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm.platforms.cuda import CudaPlatform

    from vllm_fl.nvidia_platform import NvidiaPlatformFL

    parallel_config = SimpleNamespace(
        worker_cls=None,
        disable_custom_all_reduce=False,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(fuse_allreduce_rms=False)
        ),
    )

    # Importing the platform before changing the environment mirrors unit tests
    # that dynamically select FlagCX in an already-running Python process.
    with monkeypatch.context() as state:
        state.setattr(NvidiaPlatformFL, "dist_backend", NvidiaPlatformFL.dist_backend)
        state.setenv("FLAGCX_PATH", "/opt/flagcx")
        with patch.object(CudaPlatform, "check_and_update_config") as native_update:
            NvidiaPlatformFL.check_and_update_config(vllm_config)

        assert NvidiaPlatformFL.dist_backend == "flagcx"
        assert parallel_config.disable_custom_all_reduce is True
        assert (
            NvidiaPlatformFL.get_device_communicator_cls()
            == "vllm_fl.distributed.nvidia_communicator.NvidiaCommunicatorFL"
        )
        assert NvidiaPlatformFL.use_custom_allreduce() is False

    native_update.assert_called_once_with(vllm_config)


def test_nvidia_platform_uses_native_attention_by_default(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm.platforms.cuda import CudaPlatform

    from vllm_fl.nvidia_platform import NvidiaPlatformFL

    monkeypatch.delenv("VLLM_FL_USE_FLAGGEMS_ATTN", raising=False)
    selector = SimpleNamespace(use_mla=False, use_sparse=False)

    with patch.object(
        CudaPlatform,
        "get_attn_backend_cls",
        return_value="native.attention.Backend",
    ) as native_select:
        result = NvidiaPlatformFL.get_attn_backend_cls(None, selector, 32)

    assert result == "native.attention.Backend"
    native_select.assert_called_once_with(None, selector, 32)


def test_nvidia_platform_honors_explicit_flaggems_attention(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm_fl.dispatch.backends.flaggems.flaggems import FlagGemsBackend
    from vllm_fl.nvidia_platform import NvidiaPlatformFL

    monkeypatch.setenv("VLLM_FL_USE_FLAGGEMS_ATTN", "1")
    selector = SimpleNamespace(use_mla=False, use_sparse=False)
    backend_path = (
        "vllm_fl.dispatch.backends.flaggems.impl.attention.AttentionFLBackend"
    )

    with patch.object(
        FlagGemsBackend,
        "attention_backend",
        return_value=backend_path,
    ) as flaggems_select:
        result = NvidiaPlatformFL.get_attn_backend_cls(None, selector, 32)

    assert result == backend_path
    flaggems_select.assert_called_once_with(use_mla=False, use_sparse=False)


def test_nvidia_worker_delegates_to_target_version_gpu_worker():
    from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    assert issubclass(NvidiaWorkerFL, NativeGPUWorker)
    assert NvidiaWorkerFL.load_model is NativeGPUWorker.load_model


def test_native_runner_io_bridge_replaces_only_inference_mode():
    import torch

    from vllm_fl.dispatch.io_common import set_io_active
    from vllm_fl.dispatch.nvidia_io import _install_native_runner_io_methods

    class NativeRunner:
        @torch.inference_mode()
        def execute_model(self):
            return torch.is_inference_mode_enabled(), torch.is_grad_enabled()

        @torch.inference_mode()
        def sample_tokens(self):
            return torch.is_inference_mode_enabled(), torch.is_grad_enabled()

    runner = NativeRunner()
    _install_native_runner_io_methods(runner)

    try:
        set_io_active(True)
        assert runner.execute_model() == (False, False)
        assert runner.sample_tokens() == (False, False)

        set_io_active(False)
        assert runner.execute_model() == (True, False)
    finally:
        set_io_active(False)


def test_nvidia_worker_initializes_io_dump_once_after_model_load():
    from types import SimpleNamespace
    from unittest.mock import Mock, patch

    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    worker = object.__new__(NvidiaWorkerFL)
    worker._fl_io_dump_initialized = False
    worker.model_config = SimpleNamespace(enforce_eager=True)
    model = object()
    worker.model_runner = SimpleNamespace(get_model=Mock(return_value=model))

    with (
        patch("vllm_fl.dispatch.io_dumper.init_io_dump_from_env") as init_io_dump,
        patch("vllm_fl.dispatch.io_dumper.is_dump_enabled", return_value=True),
        patch("vllm_fl.dispatch.io_dumper.register_io_module_hooks") as register_hooks,
        patch(
            "vllm_fl.worker.nvidia_worker._install_native_runner_io_methods"
        ) as install_methods,
    ):
        worker._ensure_io_dump_initialized()
        worker._ensure_io_dump_initialized()

    init_io_dump.assert_called_once_with(True)
    install_methods.assert_called_once_with(worker.model_runner)
    register_hooks.assert_called_once_with(model)


def test_nvidia_worker_import_does_not_load_legacy_worker():
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class RejectLegacyWorker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in {
                    "vllm_fl.worker.worker",
                    "vllm_fl.worker.model_runner",
                }:
                    raise AssertionError(f"NVIDIA imported legacy module: {fullname}")
                return None

        sys.meta_path.insert(0, RejectLegacyWorker())
        from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL
        from vllm.v1.worker.gpu_worker import Worker
        assert issubclass(NvidiaWorkerFL, Worker)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("flagcx", [False, True])
def test_nvidia_compilation_preserves_supported_passes_and_graphs(monkeypatch, flagcx):
    from types import SimpleNamespace
    from unittest.mock import patch

    from vllm.config.compilation import (
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
    )
    from vllm.platforms.cuda import CudaPlatform

    from vllm_fl.nvidia_platform import NvidiaPlatformFL

    monkeypatch.setattr(NvidiaPlatformFL, "dist_backend", NvidiaPlatformFL.dist_backend)
    if flagcx:
        monkeypatch.setenv("FLAGCX_PATH", "/opt/flagcx")
    else:
        monkeypatch.delenv("FLAGCX_PATH", raising=False)
    compilation = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        pass_config={
            "fuse_norm_quant": True,
            "fuse_act_quant": True,
            "enable_qk_norm_rope_fusion": True,
            "fuse_rope_kvcache_cat_mla": True,
            "fuse_allreduce_rms": True,
            "fuse_attn_quant": True,
            "eliminate_noops": True,
        },
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            worker_cls="auto", disable_custom_all_reduce=False
        ),
        compilation_config=compilation,
    )
    with patch.object(CudaPlatform, "check_and_update_config"):
        NvidiaPlatformFL.check_and_update_config(config)

    for name in (
        "fuse_norm_quant",
        "fuse_act_quant",
        "enable_qk_norm_rope_fusion",
        "fuse_rope_kvcache_cat_mla",
    ):
        assert getattr(compilation.pass_config, name) is True
    assert compilation.pass_config.fuse_allreduce_rms is not flagcx
    assert compilation.pass_config.fuse_attn_quant is True
    assert compilation.pass_config.eliminate_noops is True
    assert compilation.mode == CompilationMode.VLLM_COMPILE
    assert compilation.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE


def test_qsa_patch_runs_after_native_device_selection(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

    from vllm_fl.patches import qsa_cache_hint
    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    worker = object.__new__(NvidiaWorkerFL)
    worker.local_rank = 0
    worker.model_config = SimpleNamespace(
        architecture="Qwen4ExpForConditionalGeneration"
    )
    runner = object()
    calls = []

    def native_init(actual_worker):
        assert actual_worker is worker
        calls.append("native")
        actual_worker.local_rank = 3
        actual_worker.device = torch.device("cuda:3")
        actual_worker.model_runner = runner

    def install(config, device):
        assert calls == ["native"]
        assert config is worker.model_config
        assert device == torch.device("cuda:3")
        assert worker.model_runner is runner
        calls.append("qsa")
        return True

    monkeypatch.setattr(NativeGPUWorker, "init_device", native_init)
    monkeypatch.setattr(qsa_cache_hint, "patch_qsa_cache_hint", install)
    worker.init_device()
    assert calls == ["native", "qsa"]
    assert worker.model_runner is runner
    assert NvidiaWorkerFL.load_model is NativeGPUWorker.load_model


def test_qsa_patch_does_not_run_after_native_device_failure(monkeypatch):
    from unittest.mock import Mock

    from vllm.v1.worker.gpu_worker import Worker as NativeGPUWorker

    from vllm_fl.patches import qsa_cache_hint
    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    worker = object.__new__(NvidiaWorkerFL)

    def fail(_worker):
        raise RuntimeError("native device unavailable")

    install = Mock()
    monkeypatch.setattr(NativeGPUWorker, "init_device", fail)
    monkeypatch.setattr(qsa_cache_hint, "patch_qsa_cache_hint", install)
    with pytest.raises(RuntimeError, match="native device unavailable"):
        worker.init_device()
    install.assert_not_called()


def test_flagcx_unavailable_fails_before_initializing_worker(monkeypatch):
    from unittest.mock import Mock

    import torch.distributed as dist

    from vllm.platforms import current_platform

    from vllm_fl.worker.nvidia_worker import NativeGPUWorker, NvidiaWorkerFL

    init = Mock()
    monkeypatch.setattr(current_platform, "dist_backend", "flagcx")
    monkeypatch.setattr(dist, "is_backend_available", lambda name: False)
    monkeypatch.setattr(NativeGPUWorker, "init_device", init)
    with pytest.raises(RuntimeError, match="FlagCX Torch backend"):
        NvidiaWorkerFL.init_device(object())
    init.assert_not_called()


def test_flagcx_library_failure_keeps_cause(monkeypatch):
    from types import SimpleNamespace

    from vllm_fl.distributed import nvidia_communicator as module

    error = OSError("library unavailable")
    monkeypatch.setattr(
        module,
        "_NvidiaFlagCX",
        lambda **kw: SimpleNamespace(disabled=True, init_error=error),
    )
    with pytest.raises(RuntimeError, match="FlagCX requested") as exc:
        module.NvidiaCommunicatorFL._create_flagcx_communicator(None, None)
    assert exc.value.__cause__ is error


@pytest.mark.parametrize("fail_warmup", [False, True])
def test_flagcx_native_handle_released_once(monkeypatch, fail_warmup):
    import threading
    from contextlib import nullcontext
    from unittest.mock import Mock

    import torch

    from vllm_fl.distributed import nvidia_communicator as module

    library = Mock()
    handle = object()

    def initialize(comm, group, device):
        comm.device = device
        comm._destroy_lock = threading.Lock()
        comm.flagcx = library
        comm.comm = handle
        if fail_warmup:
            raise RuntimeError("warmup failed")

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(module.PyFlagcxCommunicator, "__init__", initialize)
    if fail_warmup:
        with pytest.raises(RuntimeError, match="warmup failed"):
            module._NvidiaFlagCX(None, "cuda:0")
    else:
        comm = module._NvidiaFlagCX(None, "cuda:0")
        comm.destroy()
        comm.destroy()
        assert comm.disabled and not comm.available and comm.comm is None
    library.flagcxCommDestroy.assert_called_once_with(handle)


def test_native_io_decorator_contract():
    """Fail upgrade checks if IO would strip a different outer decorator."""
    import ast
    import inspect

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_fl.dispatch.nvidia_io import _NATIVE_RUNNER_IO_METHODS
    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    for cls, names in (
        (Worker, ("execute_model", "sample_tokens")),
        (GPUModelRunner, _NATIVE_RUNNER_IO_METHODS),
    ):
        body = ast.parse(inspect.getsource(cls)).body[0].body
        methods = {
            node.name: node for node in body if isinstance(node, ast.FunctionDef)
        }
        for name in names:
            outer = methods[name].decorator_list[0]
            assert ast.unparse(outer) == "torch.inference_mode()"
            assert hasattr(getattr(cls, name), "__wrapped__")
            if cls is Worker:
                expected = inspect.signature(getattr(Worker, name))
                actual = inspect.signature(getattr(NvidiaWorkerFL, name))
                assert list(actual.parameters) == list(expected.parameters)
                for key, parameter in expected.parameters.items():
                    assert actual.parameters[key].kind == parameter.kind
                    assert actual.parameters[key].default == parameter.default


@pytest.mark.parametrize("name", ["execute_model", "sample_tokens"])
def test_native_worker_without_io_calls_decorated_method_once(monkeypatch, name):
    from unittest.mock import Mock

    from vllm_fl.worker.nvidia_worker import NativeGPUWorker, NvidiaWorkerFL

    worker = object.__new__(NvidiaWorkerFL)
    worker._fl_io_dump_initialized = True
    monkeypatch.setattr("vllm_fl.dispatch.nvidia_io.is_io_active", lambda: False)
    upstream = Mock(side_effect=TypeError("step failed"))
    monkeypatch.setattr(NativeGPUWorker, name, upstream)
    argument = object()
    with pytest.raises(TypeError, match="step failed"):
        getattr(worker, name)(argument)
    upstream.assert_called_once_with(argument)


def test_active_io_keeps_inner_wrapper_and_advances_only_on_output(monkeypatch):
    from functools import wraps
    from unittest.mock import Mock

    import torch

    from vllm_fl.dispatch.io_common import is_io_active
    from vllm_fl.dispatch.nvidia_io import call_worker_step

    steps = Mock()
    monkeypatch.setattr("vllm_fl.dispatch.io_common._io_active", True)
    monkeypatch.setattr("vllm_fl.dispatch.io_dumper.advance_io_step", steps)
    calls = []

    def record(fn):
        @wraps(fn)
        def inner(*args):
            calls.append((torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
            return fn(*args)

        return inner

    class Worker:
        @torch.inference_mode()
        @record
        def execute_model(self, value):
            if value is not None:
                raise TypeError("step failed")
            return None

        @torch.inference_mode()
        @record
        def sample_tokens(self, value):
            return value

    worker = Worker()
    assert is_io_active()
    with pytest.raises(TypeError, match="step failed"):
        call_worker_step(worker.execute_model, object())
    steps.assert_not_called()
    assert call_worker_step(worker.execute_model, None) is None
    steps.assert_not_called()
    result = object()
    assert call_worker_step(worker.sample_tokens, result) is result
    steps.assert_called_once_with()
    assert calls == [(False, False)] * 3


def test_incompatible_runner_is_left_unchanged():
    import torch

    from vllm_fl.dispatch.nvidia_io import _install_native_runner_io_methods

    class Runner:
        @torch.inference_mode()
        def execute_model(self):
            pass

        def sample_tokens(self):
            pass

    runner = Runner()
    with pytest.raises(RuntimeError, match="sample_tokens"):
        _install_native_runner_io_methods(runner)
    assert "execute_model" not in vars(runner)


@pytest.mark.gpu
@pytest.mark.parametrize("limit,expected", [(0, 3), (1, 1), (2, 2)])
def test_native_runner_io_pairs_at_call_limit(tmp_path, monkeypatch, limit, expected):
    import json
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    from vllm_fl.dispatch import io_dumper
    from vllm_fl.dispatch.manager import OpManager
    from vllm_fl.worker.nvidia_worker import NvidiaWorkerFL

    worker = object.__new__(NvidiaWorkerFL)
    worker.model_config = SimpleNamespace(enforce_eager=True)
    worker.vllm_config = SimpleNamespace(is_mm_encoder_only=False)
    worker.device = torch.device("cuda:0")
    worker._fl_io_dump_initialized = False
    with patch.object(GPUModelRunner, "__init__", return_value=None):
        assert isinstance(worker._make_model_runner(), GPUModelRunner)

    class Runner:
        def get_model(self):
            return torch.nn.Identity()

        @torch.inference_mode()
        def execute_model(self, x):
            return [
                OpManager._call_with_hooks(None, "probe", lambda y: y + 1, (x,), {})
                for _ in range(3)
            ]

    @torch.inference_mode()
    def step(self, x):
        return self.model_runner.execute_model(x)

    worker.model_runner = Runner()
    monkeypatch.setattr(Worker, "execute_model", step)
    x = torch.tensor([1.0, 2.0], device=worker.device)
    io_dumper.enable_io_dump(
        dump_dir=str(tmp_path),
        ops=["probe"],
        max_calls=limit,
        with_metas=True,
        with_values=True,
        with_print=False,
        with_torch_funcs=False,
    )
    try:
        outputs = worker.execute_model(x)
    finally:
        io_dumper.disable_io_dump()
    assert len(outputs) == 3
    for result in outputs:
        torch.testing.assert_close(result, x + 1)
    calls = [f"call_{i + 1}" for i in range(expected)]
    for kind in ("input", "output"):
        (path,) = tmp_path.rglob(f"{kind}.json")
        assert [
            key for line in path.read_text().splitlines() for key in json.loads(line)
        ] == calls
        assert sorted(p.name for p in tmp_path.rglob(f"*_{kind}.pt")) == [
            f"{call}_{kind}.pt" for call in calls
        ]


@pytest.mark.parametrize(
    "env_key,operator,should_register",
    [
        (None, None, False),
        ("VLLM_FL_FLAGOS_BLACKLIST_APPEND", "abs", False),
        ("VLLM_FL_FLAGOS_BLACKLIST", "add", True),
    ],
)
@pytest.mark.serial
@pytest.mark.gpu
def test_nvidia_exclusion_registration(env_key, operator, should_register):
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_FL_FLAGOS_")}
    env["USE_FLAGGEMS"] = "1"
    if env_key:
        env[env_key] = operator
    # Inspect registration without executing excluded kernels under the
    # replacement policy. Use a fresh process for each global registry.
    code = """
import flag_gems
import sys
from vllm_fl.worker.runtime import _initialize_fl_runtime
_initialize_fl_runtime(0)
keys = set(flag_gems.all_registered_keys())
ops = set(flag_gems.all_registered_ops())
expected = sys.argv[1] == "True"
for key in ("im2col", "mul.Tensor", "mul.Scalar"):
    assert (key in keys) == expected, key
for op in ("im2col", "mul"):
    assert (op in ops) == expected, op
assert {"mul_.Tensor", "mul_.Scalar"} <= keys
assert "mul_" in ops
"""
    subprocess.run(
        [sys.executable, "-c", code, str(should_register)],
        env=env,
        check=True,
        timeout=180,
    )
