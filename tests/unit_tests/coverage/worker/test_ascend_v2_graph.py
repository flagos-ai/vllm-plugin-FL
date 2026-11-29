# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the Ascend V2 graph manager's validation surface.

``vllm_fl/dispatch/backends/vendor/ascend/worker/ascend_v2_graph.py``
specializes V2 graph capture/replay for the NPU. The pure validation
and bridging logic runs unmodified via ``spec_from_file_location``
under a stubbed vllm graph (no NPU is required):

* ``_validate_uniform_decode_batch`` — every rejection (None batch,
  not decode-eligible, no active requests, any scheduled length ≠ 1)
  plus the pass-through for a uniform one-token batch;
* ``install_graph_metadata_bridge`` — wraps the model state's
  prepare_attn: FULL mode validates the batch, stages the metadata on
  the Ascend manager (and the non-manager RuntimeError), other modes
  pass through untouched, and a second install is a no-op (the
  original is preserved for unwrapping);
* ``AscendModelGraphManager.__init__`` — mode gate (NONE/
  FULL_DECODE_ONLY only; PIECELESS rejected), the NPU device
  requirement, the speculative and ubatching rejections when graphs
  are enabled, and the counter initialization.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

_STUB_ROOTS = ("vllm", "vllm_fl")
_MISSING = object()


# The exact stub module names the module fixture installs; the autouse
# fixture removes them at each test's teardown so a scheduling quirk in
# fixture-teardown ordering can never leak them into a later file.
_V2_STUB_PREFIXES = (
    "vllm.compilation",
    "vllm.config",
    "vllm.distributed",
    "vllm.forward_context",
    "vllm.model_executor",
    "vllm.sequence",
    "vllm.v1.worker",
    "vllm_fl.compilation.graph_runtime",
    "vllm_fl.dispatch.backends.vendor.ascend.worker.ascend_v2_graph",
)


# Pre-stub REAL module objects, captured at file import time (before any
# fixture can install stubs). The teardown restores these, so a stub can
# never outlive a test even if pytest reorders fixture teardowns. The
# snapshot covers the ENTIRE vllm/vllm_fl namespaces: the _leaf helper
# stubs intermediate parents (vllm.v1 etc.) whose empty __path__ would
# otherwise break later lazy imports of sibling submodules.
_REAL_BEFORE = {}
for _name in list(sys.modules):
    if _name.split(".")[0] in ("vllm", "vllm_fl"):
        _REAL_BEFORE[_name] = sys.modules.get(_name)


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Guarantee the v2 stub graph never outlives a single test.

    The module fixture installs stub modules under vllm*/vllm_fl*. On
    CI (16 xdist workers, alphabetical file order) later files on the
    same worker import the REAL vllm.config and getattr OffloadConfig —
    any surviving stub breaks them. After each test, every stub-prefix
    entry is either popped (no pre-stub real) or replaced with the
    real module captured at file import time.
    """
    try:
        yield {}
    finally:
        for name in [
            n for n in list(sys.modules) if n.split(".")[0] in ("vllm", "vllm_fl")
        ]:
            real = _REAL_BEFORE.get(name)
            if real is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = real


def _leaf(modules, name, **attrs):
    parts = name.split(".")
    for length in range(1, len(parts) + 1):
        partial = ".".join(parts[:length])
        if partial not in modules:
            module = ModuleType(partial)
            module.__path__ = []
            modules[partial] = module
    for length in range(1, len(parts)):
        setattr(
            modules[".".join(parts[:length])],
            parts[length],
            modules[".".join(parts[: length + 1])],
        )
    for key, value in attrs.items():
        setattr(modules[name], key, value)
    return modules[name]


class _CUDAGraphMode:
    NONE = "none"
    FULL = "full"
    FULL_DECODE_ONLY = "full_decode_only"


@pytest.fixture(scope="module")
def v2_graph():
    """Load the real ascend v2 graph module under a stubbed vllm graph."""
    modules = {}

    class _Manager:
        def __init__(self, vllm_config, device, cudagraph_mode, *args, **kwargs):
            self.initialized = True

    _leaf(
        modules,
        "vllm.v1.worker.gpu.cudagraph_utils",
        ModelCudaGraphManager=_Manager,
        BatchExecutionDescriptor=type("BatchExecutionDescriptor", (), {}),
        CreateForwardFn=type("CreateForwardFn", (), {}),
        has_compiled_submodule=lambda *a: False,
        prepare_inputs_to_capture=lambda *a, **k: None,
    )
    _leaf(modules, "vllm.compilation.counter", compilation_counter=None)
    _leaf(
        modules,
        "vllm.compilation.cudagraph_pool",
        capture_pool=SimpleNamespace(get_context=lambda *a: None),
    )
    _leaf(
        modules,
        "vllm.config",
        VllmConfig=type("VllmConfig", (), {}),
        CUDAGraphMode=_CUDAGraphMode,
        set_current_vllm_config=lambda *a, **k: None,
        # Downstream files getattr these off vllm.config; a lingering stub
        # must not break them.
        OffloadConfig=type("OffloadConfig", (), {}),
        get_current_vllm_config=lambda: None,
        get_current_vllm_config_or_none=lambda: None,
    )
    _leaf(modules, "vllm.config.compilation", CUDAGraphMode=_CUDAGraphMode)
    _leaf(
        modules,
        "vllm.distributed.parallel_state",
        get_pp_group=lambda: None,
        is_global_first_rank=lambda: True,
    )
    _leaf(
        modules,
        "vllm.forward_context",
        set_forward_context=lambda *a, **k: None,
        BatchDescriptor=type("BatchDescriptor", (), {}),
        get_forward_context=lambda *a, **k: SimpleNamespace(),
    )
    _leaf(modules, "vllm.logger", init_logger=lambda name: SimpleNamespace())
    _leaf(
        modules,
        "vllm.model_executor.offloader.base",
        get_offloader=lambda *a, **k: None,
    )
    _leaf(
        modules,
        "vllm.sequence",
        IntermediateTensors=type("IntermediateTensors", (), {}),
    )
    _leaf(
        modules,
        "vllm.v1.kv_cache_interface",
        KVCacheConfig=type("KVCacheConfig", (), {}),
    )
    _leaf(
        modules,
        "vllm.v1.worker.gpu.block_table",
        BlockTables=type("BlockTables", (), {}),
    )
    _leaf(
        modules,
        "vllm.v1.worker.gpu.input_batch",
        InputBatch=type("InputBatch", (), {}),
        InputBuffers=type("InputBuffers", (), {}),
    )
    _leaf(
        modules,
        "vllm.v1.worker.gpu.model_states.interface",
        ModelState=type("ModelState", (), {}),
    )
    _leaf(
        modules, "vllm.v1.worker.utils", AttentionGroup=type("AttentionGroup", (), {})
    )
    _leaf(
        modules,
        "vllm_fl.compilation.graph_runtime",
        GraphRuntimeController=type(
            "GraphRuntimeController",
            (),
            {"__init__": lambda self, vllm_config=None: None},
        ),
    )

    sys.modules.update(modules)
    try:
        source = (
            Path(__file__).resolve().parents[4]
            / "vllm_fl/dispatch/backends/vendor/ascend/worker/ascend_v2_graph.py"
        )
        fq = "vllm_fl.dispatch.backends.vendor.ascend.worker.ascend_v2_graph"
        spec = importlib.util.spec_from_file_location(fq, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[fq] = module
        spec.loader.exec_module(module)
        yield module
    finally:
        # Full-namespace restore from the file-import-time snapshot plus
        # popping the fq module: the _leaf helper stubbed not only the
        # listed leaves but every intermediate parent (vllm.v1 etc.),
        # and only restoring the whole pre-stub namespace keeps later
        # files' lazy imports working.
        for name in [
            n for n in list(sys.modules) if n.split(".")[0] in ("vllm", "vllm_fl")
        ]:
            real = _REAL_BEFORE.get(name)
            if real is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = real
        sys.modules.pop(fq, None)


def _batch(num_reqs=2, eligible=True, tokens=(1, 1)):
    scheduled = list(tokens)[:num_reqs]
    return SimpleNamespace(
        decode_graph_eligible=eligible,
        num_reqs=num_reqs,
        num_scheduled_tokens=scheduled,
    )


class TestValidateUniformDecodeBatch:
    """Every rejection and the pass-through."""

    def test_none_batch_rejected(self, v2_graph):
        with pytest.raises(ValueError, match="cannot replay a prefill batch"):
            v2_graph._validate_uniform_decode_batch(None)

    def test_not_eligible_rejected(self, v2_graph):
        with pytest.raises(ValueError, match="cannot replay a prefill batch"):
            v2_graph._validate_uniform_decode_batch(_batch(eligible=False))

    def test_no_active_requests_rejected(self, v2_graph):
        batch = SimpleNamespace(
            decode_graph_eligible=True, num_reqs=0, num_scheduled_tokens=[]
        )
        with pytest.raises(ValueError, match="requires active requests"):
            v2_graph._validate_uniform_decode_batch(batch)

    def test_multi_token_scheduled_rejected(self, v2_graph):
        with pytest.raises(ValueError, match="one query per active request"):
            v2_graph._validate_uniform_decode_batch(_batch(tokens=(1, 3)))

    def test_uniform_one_token_passes(self, v2_graph):
        v2_graph._validate_uniform_decode_batch(_batch(tokens=(1, 1, 1)))


class TestGraphMetadataBridge:
    """install_graph_metadata_bridge's wrapper contract."""

    def _state(self):
        state = SimpleNamespace()

        def prepare_attn(*args, **kwargs):
            return "metadata"

        state.prepare_attn = prepare_attn
        return state

    def test_full_mode_stages_metadata(self, v2_graph):
        state = self._state()
        manager = v2_graph.AscendModelGraphManager(
            SimpleNamespace(
                speculative_config=None,
                parallel_config=SimpleNamespace(use_ubatching=False),
            ),
            SimpleNamespace(type="npu"),
            _CUDAGraphMode.NONE,
        )
        staged = []
        manager.stage_replay_metadata = lambda metadata: staged.append(metadata)
        v2_graph.install_graph_metadata_bridge(state, lambda: manager)
        result = state.prepare_attn(_batch(), cudagraph_mode=_CUDAGraphMode.FULL)
        assert result == "metadata"
        assert staged == ["metadata"]

    def test_full_mode_validates_batch(self, v2_graph):
        state = self._state()
        v2_graph.install_graph_metadata_bridge(state, lambda: SimpleNamespace())
        with pytest.raises(ValueError, match="one query per active request"):
            state.prepare_attn(
                _batch(tokens=(1, 2)), cudagraph_mode=_CUDAGraphMode.FULL
            )

    def test_non_full_mode_passthrough(self, v2_graph):
        state = self._state()
        staged = []
        v2_graph.install_graph_metadata_bridge(
            state,
            lambda: SimpleNamespace(stage_replay_metadata=lambda m: staged.append(m)),
        )
        result = state.prepare_attn(
            _batch(tokens=(4, 4)), cudagraph_mode=_CUDAGraphMode.NONE
        )
        assert result == "metadata"
        assert staged == []  # never staged outside FULL

    def test_non_ascend_manager_rejected(self, v2_graph):
        state = self._state()
        v2_graph.install_graph_metadata_bridge(state, lambda: "not-a-manager")
        with pytest.raises(RuntimeError, match="no graph manager"):
            state.prepare_attn(_batch(), cudagraph_mode=_CUDAGraphMode.FULL)

    def test_second_install_is_noop(self, v2_graph):
        state = self._state()
        v2_graph.install_graph_metadata_bridge(state, lambda: SimpleNamespace())
        first = state.prepare_attn
        v2_graph.install_graph_metadata_bridge(state, lambda: SimpleNamespace())
        assert state.prepare_attn is first


class TestManagerInit:
    """AscendModelGraphManager's construction gates."""

    def _config(self, speculative=None, ubatching=False):
        return SimpleNamespace(
            speculative_config=speculative,
            parallel_config=SimpleNamespace(use_ubatching=ubatching),
        )

    def _device(self, dtype="npu"):
        return SimpleNamespace(type=dtype)

    def test_piecewise_mode_rejected(self, v2_graph):
        with pytest.raises(NotImplementedError, match="NONE/FULL_DECODE_ONLY"):
            v2_graph.AscendModelGraphManager(
                self._config(),
                self._device(),
                "piecewise",
            )

    def test_non_npu_device_rejected(self, v2_graph):
        with pytest.raises(ValueError, match="requires an NPU"):
            v2_graph.AscendModelGraphManager(
                self._config(),
                self._device("cuda"),
                _CUDAGraphMode.NONE,
            )

    def test_speculation_rejected_with_graphs(self, v2_graph):
        with pytest.raises(NotImplementedError, match="do not support speculation"):
            v2_graph.AscendModelGraphManager(
                self._config(speculative="mtp"),
                self._device(),
                _CUDAGraphMode.FULL_DECODE_ONLY,
            )

    def test_ubatching_rejected_with_graphs(self, v2_graph):
        with pytest.raises(NotImplementedError, match="do not support ubatching"):
            v2_graph.AscendModelGraphManager(
                self._config(ubatching=True),
                self._device(),
                _CUDAGraphMode.FULL_DECODE_ONLY,
            )

    def test_none_mode_on_npu_constructs(self, v2_graph):
        manager = v2_graph.AscendModelGraphManager(
            self._config(), self._device(), _CUDAGraphMode.NONE
        )
        assert manager.capture_count == 0
        assert manager.replay_count == 0
        assert manager._pending_metadata is None
        assert manager._capturing is False
