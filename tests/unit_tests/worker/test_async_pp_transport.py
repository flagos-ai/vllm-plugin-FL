"""CPU-only regression tests for async PP send/recv in WorkerFL.execute_model."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

_ASYNC_PP_PROBE = textwrap.dedent(
    r"""
    import contextlib
    import enum
    import importlib.util
    import json
    import os
    import sys
    import types
    from pathlib import Path

    root = Path(os.environ["VLLM_FL_REPO_ROOT"])

    # Lightweight stub modules so WorkerFL can be imported without GPU/vLLM.
    fl_pkg = types.ModuleType("vllm_fl")
    fl_pkg.__path__ = [str(root / "vllm_fl")]
    fl_envs = types.ModuleType("vllm_fl.envs")
    fl_dispatch = types.ModuleType("vllm_fl.dispatch")
    fl_dispatch.__path__ = []
    fl_io = types.ModuleType("vllm_fl.dispatch.io_common")
    fl_io.managed_inference_mode = lambda: (lambda fn: fn)
    fl_utils = types.ModuleType("vllm_fl.utils")
    fl_utils.get_flag_gems_whitelist_blacklist = lambda **kwargs: ([], [])

    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.Tensor = object
    torch_nn = types.ModuleType("torch.nn")
    torch_nn.Module = object
    torch.nn = torch_nn
    torch.distributed = types.ModuleType("torch.distributed")

    np_mod = types.ModuleType("numpy")
    np_mod.int32 = int
    np_mod.array = lambda x, dtype=None: x

    vllm = types.ModuleType("vllm")
    vllm.__path__ = []
    vllm.envs = types.SimpleNamespace(VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=False)

    class CUDAGraphMode(enum.Enum):
        NONE = "NONE"

    class CompilationMode(enum.Enum):
        NONE = "NONE"

    vllm_config = types.ModuleType("vllm.config")
    vllm_config.CUDAGraphMode = CUDAGraphMode
    vllm_config.VllmConfig = object
    vllm_config.set_current_vllm_config = lambda _c: contextlib.nullcontext()
    vllm_comp = types.ModuleType("vllm.config.compilation")
    vllm_comp.CompilationMode = CompilationMode

    vllm_dist = types.ModuleType("vllm.distributed")
    vllm_dist.__path__ = []
    vllm_dist.ensure_model_parallel_initialized = lambda *a, **k: None
    vllm_dist.init_distributed_environment = lambda *a, **k: None
    vllm_dist.set_custom_all_reduce = lambda *a, **k: None

    vllm_ec = types.ModuleType("vllm.distributed.ec_transfer")
    vllm_ec.ensure_ec_transfer_initialized = lambda *a, **k: None

    vllm_kv = types.ModuleType("vllm.distributed.kv_transfer")
    vllm_kv.ensure_kv_transfer_initialized = lambda *a, **k: None
    vllm_kv.ensure_kv_transfer_shutdown = lambda *a, **k: None
    vllm_kv.get_kv_transfer_group = lambda: None
    vllm_kv.has_kv_transfer_group = lambda: False

    vllm_ps = types.ModuleType("vllm.distributed.parallel_state")
    vllm_ps.get_pcp_group = lambda: None
    vllm_ps.get_pp_group = lambda: None
    vllm_ps.get_tp_group = lambda: "tp_group"

    vllm_logger = types.ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda _name: types.SimpleNamespace(
        debug=lambda *a, **k: None,
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
    )
    vllm_lora = types.ModuleType("vllm.lora")
    vllm_lora.__path__ = []
    vllm_lora_req = types.ModuleType("vllm.lora.request")
    vllm_lora_req.LoRARequest = object

    vllm_me = types.ModuleType("vllm.model_executor")
    vllm_me.__path__ = []
    vllm_me_models = types.ModuleType("vllm.model_executor.models")
    vllm_me_models.__path__ = []
    vllm_me_iface = types.ModuleType("vllm.model_executor.models.interfaces")
    vllm_me_iface.is_mixture_of_experts = lambda _m: False

    vllm_platforms = types.ModuleType("vllm.platforms")
    vllm_platforms.current_platform = types.SimpleNamespace()

    vllm_prof = types.ModuleType("vllm.profiler")
    vllm_prof.__path__ = []
    vllm_prof_wrap = types.ModuleType("vllm.profiler.wrapper")
    vllm_prof_wrap.CudaProfilerWrapper = object
    vllm_prof_wrap.TorchProfilerWrapper = object

    class IntermediateTensors:
        def __init__(self, tensors):
            self.tensors = tensors
            self.kv_connector_output = None

    vllm_seq = types.ModuleType("vllm.sequence")
    vllm_seq.IntermediateTensors = IntermediateTensors

    vllm_tasks = types.ModuleType("vllm.tasks")
    vllm_tasks.SupportedTask = object

    vllm_utils = types.ModuleType("vllm.utils")
    vllm_utils.__path__ = []
    vllm_mem = types.ModuleType("vllm.utils.mem_utils")
    vllm_mem.GiB_bytes = 1 << 30
    vllm_tu = types.ModuleType("vllm.utils.torch_utils")
    vllm_tu.set_random_seed = lambda _s: None

    vllm_v1 = types.ModuleType("vllm.v1")
    vllm_v1.__path__ = []
    vllm_v1_core = types.ModuleType("vllm.v1.core")
    vllm_v1_core.__path__ = []
    vllm_v1_sched = types.ModuleType("vllm.v1.core.sched")
    vllm_v1_sched.__path__ = []
    vllm_v1_sched_out = types.ModuleType("vllm.v1.core.sched.output")
    vllm_v1_sched_out.GrammarOutput = object
    vllm_v1_sched_out.SchedulerOutput = object

    vllm_v1_engine = types.ModuleType("vllm.v1.engine")
    vllm_v1_engine.ReconfigureDistributedRequest = object
    vllm_v1_engine.ReconfigureRankType = object

    vllm_v1_kv = types.ModuleType("vllm.v1.kv_cache_interface")
    vllm_v1_kv.KVCacheConfig = object
    vllm_v1_kv.KVCacheSpec = object

    class ModelRunnerOutput:
        pass

    vllm_v1_out = types.ModuleType("vllm.v1.outputs")
    vllm_v1_out.AsyncModelRunnerOutput = object
    vllm_v1_out.DraftTokenIds = object
    vllm_v1_out.ModelRunnerOutput = ModelRunnerOutput

    vllm_v1_utils = types.ModuleType("vllm.v1.utils")
    vllm_v1_utils.report_usage_stats = lambda _c: None

    vllm_v1_worker = types.ModuleType("vllm.v1.worker")
    vllm_v1_worker.__path__ = []
    vllm_v1_wu = types.ModuleType("vllm.v1.worker.utils")
    vllm_v1_wu.is_residual_scattered_for_sp = lambda *a, **k: False
    vllm_v1_wb = types.ModuleType("vllm.v1.worker.worker_base")
    vllm_v1_wb.CompilationTimes = object
    vllm_v1_wb.WorkerBase = object
    vllm_v1_ws = types.ModuleType("vllm.v1.worker.workspace")
    vllm_v1_ws.init_workspace_manager = lambda *a, **k: None

    sys.modules.update(
        {
            "numpy": np_mod,
            "torch": torch,
            "torch.nn": torch_nn,
            "torch.distributed": torch.distributed,
            "vllm": vllm,
            "vllm.config": vllm_config,
            "vllm.config.compilation": vllm_comp,
            "vllm.distributed": vllm_dist,
            "vllm.distributed.ec_transfer": vllm_ec,
            "vllm.distributed.kv_transfer": vllm_kv,
            "vllm.distributed.parallel_state": vllm_ps,
            "vllm.logger": vllm_logger,
            "vllm.lora": vllm_lora,
            "vllm.lora.request": vllm_lora_req,
            "vllm.model_executor": vllm_me,
            "vllm.model_executor.models": vllm_me_models,
            "vllm.model_executor.models.interfaces": vllm_me_iface,
            "vllm.platforms": vllm_platforms,
            "vllm.profiler": vllm_prof,
            "vllm.profiler.wrapper": vllm_prof_wrap,
            "vllm.sequence": vllm_seq,
            "vllm.tasks": vllm_tasks,
            "vllm.utils": vllm_utils,
            "vllm.utils.mem_utils": vllm_mem,
            "vllm.utils.torch_utils": vllm_tu,
            "vllm.v1": vllm_v1,
            "vllm.v1.core": vllm_v1_core,
            "vllm.v1.core.sched": vllm_v1_sched,
            "vllm.v1.core.sched.output": vllm_v1_sched_out,
            "vllm.v1.engine": vllm_v1_engine,
            "vllm.v1.kv_cache_interface": vllm_v1_kv,
            "vllm.v1.outputs": vllm_v1_out,
            "vllm.v1.utils": vllm_v1_utils,
            "vllm.v1.worker": vllm_v1_worker,
            "vllm.v1.worker.utils": vllm_v1_wu,
            "vllm.v1.worker.worker_base": vllm_v1_wb,
            "vllm.v1.worker.workspace": vllm_v1_ws,
            "vllm_fl": fl_pkg,
            "vllm_fl.envs": fl_envs,
            "vllm_fl.dispatch": fl_dispatch,
            "vllm_fl.dispatch.io_common": fl_io,
            "vllm_fl.utils": fl_utils,
        }
    )

    worker_spec = importlib.util.spec_from_file_location(
        "vllm_fl.worker.worker", root / "vllm_fl" / "worker" / "worker.py"
    )
    worker_mod = importlib.util.module_from_spec(worker_spec)
    sys.modules["vllm_fl.worker.worker"] = worker_mod
    worker_spec.loader.exec_module(worker_mod)

    events = []

    class _Work:
        def __init__(self, tag):
            self.tag = tag
            self.wait_calls = 0

        def wait(self):
            self.wait_calls += 1
            events.append(f"wait:{self.tag}")

    # 1. Verify AsyncIntermediateTensors lazy wait semantics.
    lazy_work = _Work("lazy")
    post_calls = [0]
    ait = worker_mod.AsyncIntermediateTensors(
        {"h": [1, 2]},
        comm_handles=[lazy_work],
        comm_postprocess=[lambda: post_calls.__setitem__(0, post_calls[0] + 1)],
    )
    assert ait.kv_connector_output is None
    assert lazy_work.wait_calls == 0
    assert post_calls[0] == 0
    _ = ait.tensors
    assert lazy_work.wait_calls == 1
    assert post_calls[0] == 1
    _ = ait.tensors
    assert lazy_work.wait_calls == 1
    assert post_calls[0] == 1
    events.clear()

    # 2. Verify two in-flight PP batches overlap recv/prep and defer send wait.
    send_handles = []
    batch_idx = [0]

    class _FakePPGroup:
        is_first_rank = False
        is_last_rank = False

        def irecv_tensor_dict(self, all_gather_group=None, all_gather_tensors=None):
            b = batch_idx[0]
            events.append(f"b{b}:irecv")
            h = _Work(f"b{b}:recv")
            return (
                {"hidden_states": f"in_b{b}"},
                [h],
                [lambda b=b: events.append(f"b{b}:postprocess")],
            )

        def isend_tensor_dict(
            self, tensor_dict, all_gather_group=None, all_gather_tensors=None
        ):
            b = batch_idx[0]
            events.append(f"b{b}:isend")
            h = _Work(f"b{b}:send")
            send_handles.append(h)
            return [h]

        def recv_tensor_dict(self, *args, **kwargs):
            raise AssertionError("blocking recv_tensor_dict must not be used")

        def send_tensor_dict(self, *args, **kwargs):
            raise AssertionError("blocking send_tensor_dict must not be used")

    class _FakeModelRunner:
        def execute_model(self, scheduler_output, intermediate_tensors):
            b = scheduler_output.batch_id
            events.append(f"b{b}:prep_inputs")
            # Accessing non-tensor metadata must not trigger recv wait yet.
            _ = intermediate_tensors.kv_connector_output
            events.append(f"b{b}:access_tensors")
            _ = intermediate_tensors.tensors
            return IntermediateTensors({"hidden_states": f"out_b{b}"})

    pp_group = _FakePPGroup()
    worker_mod.get_pp_group = lambda: pp_group
    worker_mod.get_tp_group = lambda: "tp_group"

    worker = worker_mod.WorkerFL.__new__(worker_mod.WorkerFL)
    worker._pp_send_work = []
    worker.profiler = None
    worker.model_runner = _FakeModelRunner()
    worker.vllm_config = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(
            pass_config=types.SimpleNamespace(enable_sp=False)
        ),
        parallel_config=types.SimpleNamespace(
            pipeline_parallel_size=2,
            distributed_executor_backend="mp",
        ),
    )

    batch_idx[0] = 0
    out0 = worker.execute_model(
        types.SimpleNamespace(batch_id=0, total_num_scheduled_tokens=4)
    )
    assert out0 is None
    # Batch 0 send handle must still be deferred after execute_model returns.
    assert send_handles[0].wait_calls == 0

    batch_idx[0] = 1
    out1 = worker.execute_model(
        types.SimpleNamespace(batch_id=1, total_num_scheduled_tokens=4)
    )
    assert out1 is None
    # Batch 0 send was waited at start of Batch 1; Batch 1 send remains deferred.
    assert send_handles[0].wait_calls == 1
    assert send_handles[1].wait_calls == 0

    print(json.dumps({"events": events}))
    """
)


def test_worker_async_pp_send_recv_across_in_flight_batches():
    """Verify WorkerFL issues irecv before prep and defers isend wait."""
    root = Path(__file__).resolve().parents[3]
    env = os.environ.copy()
    env["VLLM_FL_REPO_ROOT"] = str(root)
    result = subprocess.run(
        [sys.executable, "-c", _ASYNC_PP_PROBE],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert payload["events"] == [
        "b0:irecv",
        "b0:prep_inputs",
        "b0:access_tensors",
        "wait:b0:recv",
        "b0:postprocess",
        "b0:isend",
        "wait:b0:send",
        "b1:irecv",
        "b1:prep_inputs",
        "b1:access_tensors",
        "wait:b1:recv",
        "b1:postprocess",
        "b1:isend",
    ]
