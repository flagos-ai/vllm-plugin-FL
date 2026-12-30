# Copyright (c) 2026 BAAI. All rights reserved.
"""WorkerFL pure helpers, sleep/wake, and the weight-update state machine.

The methods under test are dispatch logic over worker state: the
``AsyncIntermediateTensors`` lazy-comm gate, the hybrid-KV predicate, the
process-group backend normalization table, the memory-pool context gates,
sleep/wake buffer roundtrips, and the full weight-transfer session state
machine (start / update / finish with the engine-exception rollback
contract). Workers are hand-built ``SimpleNamespace`` graphs; every
device boundary (torch.accelerator, the sleep-mode backend, the weight
transfer engine) is a recording double. Expectations are restated from
each branch's documented contract, not from the code under test.
"""

import builtins
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm", reason="requires real vllm")

from vllm_fl.worker import worker as worker_mod  # noqa: E402,I001


# ---------------------------------------------------------------------------
# _num_workspace_lanes
# ---------------------------------------------------------------------------


class TestNumWorkspaceLanes:
    @pytest.mark.parametrize(
        "spec,expected",
        [
            (None, 1),
            (SimpleNamespace(uses_separate_workspace_lane=False), 1),
            (SimpleNamespace(uses_separate_workspace_lane=True), 2),
        ],
    )
    def test_speculative_workspace_lanes(self, spec, expected):
        config = SimpleNamespace(speculative_config=spec)
        assert worker_mod._num_workspace_lanes(config) == expected


# ---------------------------------------------------------------------------
# _normalize_process_group_backend
# ---------------------------------------------------------------------------


class TestNormalizeProcessGroupBackend:
    @pytest.mark.parametrize(
        "device_type,vendor,backend,expected",
        [
            ("ptpu", "sunrise", "flagcx", "pccl"),
            ("ptpu", "sunrise", "nccl", "pccl"),
            ("ptpu", "sunrise", "gloo", "gloo"),
            ("npu", "ascend", "flagcx", "hccl"),
            ("npu", "ascend", "nccl", "nccl"),
            ("cuda", "amd", "flagcx", "nccl"),
            ("cuda", "nvidia", "flagcx", "flagcx"),
            ("cuda", "nvidia", "nccl", "nccl"),
        ],
    )
    def test_backend_matrix(self, monkeypatch, device_type, vendor, backend, expected):
        stub = SimpleNamespace(device_type=device_type, vendor_name=vendor)
        monkeypatch.setattr(worker_mod, "current_platform", stub)
        assert worker_mod._normalize_process_group_backend(backend) == expected


# ---------------------------------------------------------------------------
# _is_hybrid_kv_model
# ---------------------------------------------------------------------------


class TestIsHybridKvModel:
    def test_mamba_align_mode_forces_hybrid(self):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(mamba_cache_mode="align"),
            model_config=SimpleNamespace(is_hybrid=False, hf_text_config=None),
        )
        assert worker_mod._is_hybrid_kv_model(config) is True

    def test_mamba_all_mode_forces_hybrid(self):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(mamba_cache_mode="all"),
            model_config=SimpleNamespace(is_hybrid=False, hf_text_config=None),
        )
        assert worker_mod._is_hybrid_kv_model(config) is True

    def test_is_hybrid_flag_wins(self):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(mamba_cache_mode="none"),
            model_config=SimpleNamespace(is_hybrid=True, hf_text_config=None),
        )
        assert worker_mod._is_hybrid_kv_model(config) is True

    def test_non_full_attention_layer_types_are_hybrid(self):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(mamba_cache_mode="none"),
            model_config=SimpleNamespace(
                is_hybrid=False,
                hf_text_config=SimpleNamespace(
                    layer_types=["full_attention", "linear_attention"]
                ),
            ),
        )
        assert worker_mod._is_hybrid_kv_model(config) is True

    def test_all_full_attention_not_hybrid(self):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(mamba_cache_mode="none"),
            model_config=SimpleNamespace(
                is_hybrid=False,
                hf_text_config=SimpleNamespace(layer_types=["full_attention"]),
            ),
        )
        assert worker_mod._is_hybrid_kv_model(config) is False

    def test_raising_is_hybrid_falls_back_to_layer_types(self):
        class _Raising:
            @property
            def is_hybrid(self):
                raise RuntimeError("unresolved")

            hf_text_config = SimpleNamespace(layer_types=["linear_attention"])

        config = SimpleNamespace(
            cache_config=SimpleNamespace(mamba_cache_mode="none"),
            model_config=_Raising(),
        )
        assert worker_mod._is_hybrid_kv_model(config) is True

    def test_missing_configs_are_not_hybrid(self):
        config = SimpleNamespace(cache_config=None, model_config=None)
        assert worker_mod._is_hybrid_kv_model(config) is False


# ---------------------------------------------------------------------------
# _apply_worker_vendor_patches
# ---------------------------------------------------------------------------


class TestApplyWorkerVendorPatches:
    def test_non_iluvatar_returns_early(self, monkeypatch):
        monkeypatch.setattr(
            worker_mod, "current_platform", SimpleNamespace(vendor_name="nvidia")
        )
        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if "iluvatar" in name:
                raise AssertionError("iluvatar import must not happen")
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        worker_mod._apply_worker_vendor_patches()  # no raise

    def test_iluvatar_patch_failure_is_swallowed(self, monkeypatch, caplog):
        monkeypatch.setattr(
            worker_mod, "current_platform", SimpleNamespace(vendor_name="iluvatar")
        )
        real_import = builtins.__import__

        def _blocked(name, *a, **k):
            if name.startswith("vllm_fl.dispatch.backends.vendor.iluvatar"):
                raise ImportError(name)
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        with caplog.at_level("WARNING"):
            worker_mod._apply_worker_vendor_patches()
        assert any("Iluvatar worker patch failed" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# AsyncIntermediateTensors
# ---------------------------------------------------------------------------


class TestAsyncIntermediateTensors:
    def _handles(self):
        waited = []
        post = []

        class _Handle:
            def wait(self):
                waited.append(1)

        return _Handle(), waited, post

    def test_tensors_access_waits_for_comm(self):
        handle, waited, _ = self._handles()
        it = worker_mod.AsyncIntermediateTensors(
            {"a": torch.zeros(1)}, comm_handles=[handle]
        )
        assert waited == []  # not yet waited
        assert it.tensors["a"].shape == (1,)
        assert waited == [1]  # access triggered the wait

    def test_wait_is_idempotent(self):
        handle, waited, _ = self._handles()
        it = worker_mod.AsyncIntermediateTensors(
            {"a": torch.zeros(1)}, comm_handles=[handle]
        )
        it.wait_for_comm()
        it.wait_for_comm()
        _ = it.tensors
        assert waited == [1]

    def test_postprocess_runs_after_handles(self):
        handle, waited, post = self._handles()
        order = []

        class _Handle:
            def wait(self):
                order.append("handle")

        it = worker_mod.AsyncIntermediateTensors(
            {"a": torch.zeros(1)},
            comm_handles=[_Handle()],
            comm_postprocess=[lambda: order.append("post")],
        )
        _ = it.tensors
        assert order == ["handle", "post"]

    def test_no_handles_still_marks_waited(self):
        it = worker_mod.AsyncIntermediateTensors({"a": torch.zeros(1)})
        assert it._comm_waited is False
        _ = it.tensors
        assert it._comm_waited is True

    def test_non_tensors_attribute_does_not_wait(self):
        handle, waited, _ = self._handles()
        it = worker_mod.AsyncIntermediateTensors(
            {"a": torch.zeros(1)}, comm_handles=[handle]
        )
        assert it._comm_waited is False  # direct attribute read, no wait
        assert waited == []


# ---------------------------------------------------------------------------
# sleep / wake_up / checkpoint helpers
# ---------------------------------------------------------------------------


def _sleep_worker(*, level_mode_backend=None, rocm=False):
    """A worker with model buffers and a recording sleep backend."""

    model = torch.nn.Module()
    model.register_buffer("buf", torch.ones(3))
    model.register_parameter("weight", torch.nn.Parameter(torch.ones(1)))
    draft = torch.nn.Module()
    draft.register_buffer("dbuf", torch.full((2,), 2.0))

    class _Backend:
        def __init__(self):
            self.suspended = []
            self.resumed = []

        def suspend(self, level):
            self.suspended.append(level)

        def resume(self, tags):
            self.resumed.append(tags)

    backend = _Backend()
    WorkerFL = worker_mod.WorkerFL
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            model=model,
            get_draft_model=lambda: draft,
        ),
        get_draft_model=lambda: draft,
        _sleep_mode_backend=backend,
        model_config=SimpleNamespace(sleep_preserve_parameter_names=[]),
    )
    # sleep/wake call helpers through ``self.``; bind the class methods the
    # way a real WorkerFL instance provides them.
    from types import MethodType

    for name in ("_get_sleep_mode_backend", "_get_sleep_parameters"):
        setattr(worker, name, MethodType(getattr(WorkerFL, name), worker))
    worker._sleep_saved_buffers = {}
    worker._sleep_saved_draft_buffers = {}
    return worker, backend, model, draft


class TestSleepWake:
    def test_level1_sleep_suspends_and_reports(self, monkeypatch):
        worker, backend, model, _ = _sleep_worker()

        class _Acc:
            @staticmethod
            def synchronize():
                pass

            @staticmethod
            def get_memory_info():
                return (1000, 4096)

        monkeypatch.setattr(torch, "accelerator", _Acc)
        monkeypatch.setattr(
            worker_mod, "current_platform", SimpleNamespace(is_rocm=lambda: rocm_stub())
        )
        worker_mod.WorkerFL.sleep(worker, 1)
        assert backend.suspended == [set()]
        assert worker._sleep_saved_buffers == {}

    def test_level2_sleep_saves_buffers(self, monkeypatch):
        worker, backend, model, draft = _sleep_worker()

        class _Acc:
            @staticmethod
            def synchronize():
                pass

            @staticmethod
            def get_memory_info():
                return (1000, 4096)

        monkeypatch.setattr(torch, "accelerator", _Acc)
        monkeypatch.setattr(
            worker_mod, "current_platform", SimpleNamespace(is_rocm=lambda: False)
        )
        worker_mod.WorkerFL.sleep(worker, 2)
        assert backend.suspended == [{model.weight.untyped_storage().data_ptr()}]
        assert "buf" in worker._sleep_saved_buffers
        assert "dbuf" in worker._sleep_saved_draft_buffers
        # Saved copies are detached CPU clones with the same values.
        assert torch.equal(worker._sleep_saved_buffers["buf"], torch.ones(3))

    def test_wake_up_restores_buffers(self, monkeypatch):
        worker, backend, model, draft = _sleep_worker()

        class _Acc:
            @staticmethod
            def synchronize():
                pass

            @staticmethod
            def get_memory_info():
                return (1000, 4096)

        monkeypatch.setattr(torch, "accelerator", _Acc)
        monkeypatch.setattr(
            worker_mod, "current_platform", SimpleNamespace(is_rocm=lambda: False)
        )
        worker_mod.WorkerFL.sleep(worker, 2)
        # Simulate the device losing buffer content while suspended.
        with torch.no_grad():
            model.buf.zero_()
            draft.dbuf.zero_()
        worker_mod.WorkerFL.wake_up(worker)
        assert backend.resumed == [None]
        # Independent oracle: the buffer is restored to the pre-sleep ones.
        assert torch.equal(model.buf, torch.ones(3))
        assert torch.equal(draft.dbuf, torch.full((2,), 2.0))
        assert worker._sleep_saved_buffers == {}

    def test_wake_up_with_weights_tag_restores_weights_only(self, monkeypatch):
        worker, backend, model, draft = _sleep_worker()

        class _Acc:
            @staticmethod
            def synchronize():
                pass

            @staticmethod
            def get_memory_info():
                return (1000, 4096)

        monkeypatch.setattr(torch, "accelerator", _Acc)
        monkeypatch.setattr(
            worker_mod, "current_platform", SimpleNamespace(is_rocm=lambda: False)
        )
        worker_mod.WorkerFL.sleep(worker, 2)
        draft.dbuf.data = torch.zeros(2)
        woke_kv = []
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: True)
        connector = SimpleNamespace(restore_kv_caches=lambda: woke_kv.append(1))
        monkeypatch.setattr(worker_mod, "get_kv_transfer_group", lambda: connector)
        worker_mod.WorkerFL.wake_up(worker, tags=["weights"])
        assert backend.resumed == [["weights"]]
        assert torch.equal(model.buf, torch.ones(3))  # weights restored
        assert woke_kv == []  # kv tag absent: no post-wake hook
        assert worker._sleep_saved_draft_buffers == {}

    def test_wake_up_with_kv_tag_runs_post_hook(self, monkeypatch):
        worker, backend, model, draft = _sleep_worker()

        class _Acc:
            @staticmethod
            def synchronize():
                pass

            @staticmethod
            def get_memory_info():
                return (1000, 4096)

        monkeypatch.setattr(torch, "accelerator", _Acc)
        monkeypatch.setattr(
            worker_mod, "current_platform", SimpleNamespace(is_rocm=lambda: False)
        )
        woke = []
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: True)
        connector = SimpleNamespace(restore_kv_caches=lambda: woke.append(1))
        monkeypatch.setattr(worker_mod, "get_kv_transfer_group", lambda: connector)
        worker_mod.WorkerFL.wake_up(worker, tags=["kv_cache"])
        assert woke == [1]

    def test_get_sleep_mode_backend_cached(self, monkeypatch):
        worker, _, _, _ = _sleep_worker()
        created = []

        class _Factory:
            @staticmethod
            def create_backend(model_config):
                created.append(model_config)
                return "backend-1"

        import sys as _sys
        from types import ModuleType

        module = ModuleType("vllm.device_allocator.sleep_mode_backend")
        module.SleepModeBackendFactory = _Factory
        monkeypatch.setitem(
            _sys.modules, "vllm.device_allocator.sleep_mode_backend", module
        )
        worker._sleep_mode_backend = None
        worker.vllm_config = SimpleNamespace(model_config="cfg")
        first = worker_mod.WorkerFL._get_sleep_mode_backend(worker)
        second = worker_mod.WorkerFL._get_sleep_mode_backend(worker)
        assert first is second == "backend-1"
        assert created == ["cfg"]

    def test_checkpoint_delegates(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            worker_mod,
            "checkpoint_prepare_distributed_state",
            lambda: calls.append("p"),
        )
        monkeypatch.setattr(
            worker_mod,
            "checkpoint_restore_distributed_state",
            lambda: calls.append("r"),
        )
        worker_mod.WorkerFL.checkpoint_prepare(SimpleNamespace())
        worker_mod.WorkerFL.checkpoint_restore(SimpleNamespace())
        assert calls == ["p", "r"]


def rocm_stub():
    return False


# ---------------------------------------------------------------------------
# _maybe_get_memory_pool_context
# ---------------------------------------------------------------------------


class TestMemoryPoolContext:
    def _worker(self, *, enable_cumem=True, enable_sleep=True):
        return SimpleNamespace(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(
                    enable_cumem_allocator=enable_cumem,
                    enable_sleep_mode=enable_sleep,
                )
            ),
        )

    def test_npu_uses_nullcontext(self, monkeypatch):
        monkeypatch.setattr(
            worker_mod, "current_platform", SimpleNamespace(device_type="npu")
        )
        worker = self._worker()
        ctx = worker_mod.WorkerFL._maybe_get_memory_pool_context(worker, "kv_cache")
        assert isinstance(ctx, type(nullcontext()))

    def test_cuda_alike_without_cumem_nullcontext(self, monkeypatch):
        monkeypatch.setattr(
            worker_mod,
            "current_platform",
            SimpleNamespace(
                device_type="cuda",
                is_cuda_alike=lambda: True,
                is_xpu=lambda: False,
                is_cpu=lambda: False,
                is_sleep_mode_available=lambda: True,
            ),
        )
        worker = self._worker(enable_cumem=False)
        ctx = worker_mod.WorkerFL._maybe_get_memory_pool_context(worker, "kv_cache")
        assert isinstance(ctx, type(nullcontext()))

    def test_cpu_nullcontext(self, monkeypatch):
        monkeypatch.setattr(
            worker_mod,
            "current_platform",
            SimpleNamespace(
                device_type="cuda",
                is_cuda_alike=lambda: False,
                is_xpu=lambda: False,
                is_cpu=lambda: True,
            ),
        )
        worker = self._worker()
        ctx = worker_mod.WorkerFL._maybe_get_memory_pool_context(worker, "kv_cache")
        assert isinstance(ctx, type(nullcontext()))

    def test_xpu_without_sleep_nullcontext(self, monkeypatch):
        monkeypatch.setattr(
            worker_mod,
            "current_platform",
            SimpleNamespace(
                device_type="xpu",
                is_cuda_alike=lambda: False,
                is_xpu=lambda: True,
                is_cpu=lambda: False,
                is_sleep_mode_available=lambda: True,
            ),
        )
        worker = self._worker(enable_sleep=False)
        ctx = worker_mod.WorkerFL._maybe_get_memory_pool_context(worker, "kv_cache")
        assert isinstance(ctx, type(nullcontext()))

    def test_no_sleep_support_without_flag_nullcontext(self, monkeypatch):
        monkeypatch.setattr(
            worker_mod,
            "current_platform",
            SimpleNamespace(
                device_type="cuda",
                is_cuda_alike=lambda: False,
                is_xpu=lambda: False,
                is_cpu=lambda: False,
                is_sleep_mode_available=lambda: False,
            ),
        )
        worker = self._worker(enable_sleep=False)
        ctx = worker_mod.WorkerFL._maybe_get_memory_pool_context(worker, "kv_cache")
        assert isinstance(ctx, type(nullcontext()))

    def test_weights_tag_asserts_zero_usage(self, monkeypatch):
        class _Allocator:
            @staticmethod
            def get_current_usage():
                return 5

            @staticmethod
            def use_memory_pool(tag):
                return nullcontext()

        monkeypatch.setattr(
            worker_mod,
            "current_platform",
            SimpleNamespace(
                device_type="cuda",
                is_cuda_alike=lambda: False,
                is_xpu=lambda: False,
                is_cpu=lambda: False,
                is_sleep_mode_available=lambda: True,
            ),
        )
        monkeypatch.setattr(
            worker_mod, "get_mem_allocator_instance", lambda: _Allocator
        )
        worker = self._worker()
        with pytest.raises(AssertionError, match="one instance per process"):
            worker_mod.WorkerFL._maybe_get_memory_pool_context(worker, "weights")

    def test_allocator_pool_used_when_supported(self, monkeypatch):
        pool_ctxs = []

        class _Allocator:
            @staticmethod
            def get_current_usage():
                return 0

            @staticmethod
            def use_memory_pool(tag):
                pool_ctxs.append(tag)
                return nullcontext()

        monkeypatch.setattr(
            worker_mod,
            "current_platform",
            SimpleNamespace(
                device_type="cuda",
                is_cuda_alike=lambda: True,
                is_xpu=lambda: False,
                is_cpu=lambda: False,
                is_sleep_mode_available=lambda: True,
            ),
        )
        monkeypatch.setattr(
            worker_mod, "get_mem_allocator_instance", lambda: _Allocator
        )
        worker = self._worker()
        ctx = worker_mod.WorkerFL._maybe_get_memory_pool_context(worker, "weights")
        assert pool_ctxs == ["weights"]
        assert isinstance(ctx, type(nullcontext()))


# ---------------------------------------------------------------------------
# Weight-transfer state machine
# ---------------------------------------------------------------------------


class _RecordingEngine:
    """A weight-transfer engine double recording the session protocol."""

    def __init__(
        self,
        *,
        supports_draft=False,
        fail_on=None,
        fail_set_target=False,
        fail_update=False,
        fail_finish=False,
    ):
        self.supports_draft_weight_update = supports_draft
        self.calls = []
        self.fail_on = fail_on or set()
        self.fail_set_target = fail_set_target
        self.fail_update = fail_update
        self.fail_finish = fail_finish

    def parse_init_info(self, info):
        self.calls.append(("parse_init_info", info))
        return ("typed", info)

    def init_transfer_engine(self, typed):
        self.calls.append(("init_transfer_engine", typed))

    def start_weight_update(self):
        self.calls.append(("start_weight_update",))

    def update_weights(self, info):
        self.calls.append(("update_weights", info))
        if self.fail_update:
            raise RuntimeError("engine update failure")

    def finish_weight_update(self):
        self.calls.append(("finish_weight_update",))
        if self.fail_finish:
            raise RuntimeError("engine finish failure")

    def reset_weight_update_target(self):
        self.calls.append(("reset_target",))

    def set_weight_update_target(self, model, config):
        self.calls.append(("set_target", model, config))
        if self.fail_set_target:
            raise RuntimeError("set target failure")

    def shutdown(self):
        self.calls.append(("shutdown",))


def _engine_worker(engine, **overrides):
    """A WorkerFL-shaped namespace wired to a recording engine.

    The weight-update methods call each other through ``self.`` lookups
    (``self._check_weight_transfer_engine()``, ``self._set_draft_weight_update_target()``),
    which resolve through the instance — so the class methods are bound
    onto the namespace the way a real WorkerFL instance would provide them.
    """
    from types import SimpleNamespace as NS

    WorkerFL = worker_mod.WorkerFL
    reset_calls = []
    worker = NS(
        weight_transfer_engine=engine,
        _weight_update_active=False,
        _weight_update_is_draft=False,
        vllm_config=NS(model_config=None, speculative_config=None),
        model_runner=NS(
            get_draft_model=lambda: None,
            on_target_weights_replaced=lambda: reset_calls.append(1),
        ),
        speculative_config=SimpleNamespace(draft_model_config=None),
        get_draft_model=lambda: None,
    )
    # Bind every class method the session protocol dispatches through so the
    # ``self.`` lookups resolve on this namespace exactly as on a real instance.
    from types import MethodType

    for name in (
        "_check_weight_transfer_engine",
        "_set_draft_weight_update_target",
        "_start_weight_update",
        "start_weight_update",
        "start_draft_weight_update",
        "update_weights",
        "finish_weight_update",
        "init_weight_transfer_engine",
        "supports_draft_weight_updates",
    ):
        setattr(worker, name, MethodType(getattr(WorkerFL, name), worker))
    for key, value in overrides.items():
        setattr(worker, key, value)
    return worker, reset_calls


class TestWeightUpdateStateMachine:
    def test_missing_engine_raises(self):
        worker, _ = _engine_worker(None)
        with pytest.raises(RuntimeError, match="weight_transfer_config"):
            worker_mod.WorkerFL._check_weight_transfer_engine(worker)

    def test_full_session_protocol(self, monkeypatch):
        """start -> update -> finish follows the engine protocol in order."""
        engine = _RecordingEngine()
        worker, reset_calls = _engine_worker(engine)
        worker_mod.WorkerFL.start_weight_update(worker)
        worker_mod.WorkerFL.update_weights(worker, {"chunk": 1})
        worker_mod.WorkerFL.finish_weight_update(worker)
        assert [c[0] for c in engine.calls] == [
            "start_weight_update",
            "update_weights",
            "finish_weight_update",
            "reset_target",
        ]
        assert engine.calls[1][1] == {"chunk": 1}
        assert reset_calls == [1]  # lora state reset on non-draft finish
        assert worker._weight_update_active is False

    def test_update_without_start_raises(self, monkeypatch):
        engine = _RecordingEngine()
        worker, _ = _engine_worker(engine)
        with pytest.raises(RuntimeError, match="start_weight_update must be called"):
            worker_mod.WorkerFL.update_weights(worker, {})

    def test_finish_without_start_raises(self, monkeypatch):
        engine = _RecordingEngine()
        worker, _ = _engine_worker(engine)
        with pytest.raises(RuntimeError, match="without a matching start"):
            worker_mod.WorkerFL.finish_weight_update(worker)

    def test_double_start_raises(self, monkeypatch):
        engine = _RecordingEngine()
        worker, _ = _engine_worker(engine)
        worker_mod.WorkerFL.start_weight_update(worker)
        with pytest.raises(RuntimeError, match="already active"):
            worker_mod.WorkerFL.start_weight_update(worker)

    def test_engine_failure_resets_target_and_reraises(self, monkeypatch):
        """A failing engine start resets the target and surfaces the error."""
        engine = _RecordingEngine()

        # Make start itself fail.
        def failing_start():
            raise RuntimeError("engine start failure")

        engine.start_weight_update = failing_start
        worker, _ = _engine_worker(engine)
        with pytest.raises(RuntimeError, match="engine start failure"):
            worker_mod.WorkerFL.start_weight_update(worker)
        # The rollback ran: reset_weight_update_target was invoked.
        assert ("reset_target",) in engine.calls
        assert worker._weight_update_active is False

    def test_update_failure_deactivates_session(self, monkeypatch):
        """A failing update deactivates the session and resets the target."""
        engine = _RecordingEngine(fail_update=True)
        worker, _ = _engine_worker(engine)
        worker_mod.WorkerFL.start_weight_update(worker)
        with pytest.raises(RuntimeError, match="engine update failure"):
            worker_mod.WorkerFL.update_weights(worker, {"chunk": 1})
        assert worker._weight_update_active is False
        assert ("reset_target",) in engine.calls
        # A subsequent update without a fresh start is rejected.
        with pytest.raises(RuntimeError, match="must be called before"):
            worker_mod.WorkerFL.update_weights(worker, {})

    def test_draft_session_requires_engine_support(self, monkeypatch):
        engine = _RecordingEngine(supports_draft=False)
        worker, _ = _engine_worker(engine)
        with pytest.raises(RuntimeError, match="does not support"):
            worker_mod.WorkerFL.start_draft_weight_update(worker)

    def test_draft_session_retargets_engine(self, monkeypatch):
        engine = _RecordingEngine(supports_draft=True)
        draft_model = SimpleNamespace(named_buffers=lambda: iter([]))
        worker, reset_calls = _engine_worker(engine)
        worker.model_runner.get_draft_model = lambda: draft_model
        worker.get_draft_model = lambda: draft_model
        worker.speculative_config = SimpleNamespace(draft_model_config="draft-cfg")
        worker_mod.WorkerFL.start_draft_weight_update(worker)
        assert ("set_target", draft_model, "draft-cfg") in engine.calls
        assert worker._weight_update_is_draft is True
        worker_mod.WorkerFL.finish_weight_update(worker)
        # Draft sessions skip the lora reset.
        assert reset_calls == []

    def test_draft_without_draft_model_raises(self, monkeypatch):
        engine = _RecordingEngine(supports_draft=True)
        worker, _ = _engine_worker(engine)
        with pytest.raises(RuntimeError, match="no draft model is configured"):
            worker_mod.WorkerFL._set_draft_weight_update_target(worker)

    def test_draft_without_draft_config_raises(self, monkeypatch):
        engine = _RecordingEngine(supports_draft=True)
        worker, _ = _engine_worker(engine)
        worker.speculative_config = SimpleNamespace(draft_model_config=None)
        draft_model = SimpleNamespace(named_buffers=lambda: iter([]))
        worker.get_draft_model = lambda: draft_model
        with pytest.raises(RuntimeError, match="no draft model"):
            worker_mod.WorkerFL._set_draft_weight_update_target(worker)

    def test_supports_draft_weight_updates_matrix(self, monkeypatch):
        engine = _RecordingEngine(supports_draft=True)
        worker, _ = _engine_worker(engine)
        # No draft model loaded: False.
        assert worker_mod.WorkerFL.supports_draft_weight_updates(worker) is False
        # With a draft model AND draft config: True.
        draft_model = SimpleNamespace(named_buffers=lambda: iter([]))
        worker.model_runner.get_draft_model = lambda: draft_model
        worker.get_draft_model = lambda: draft_model
        worker.speculative_config = SimpleNamespace(draft_model_config="cfg")
        assert worker_mod.WorkerFL.supports_draft_weight_updates(worker) is True
        # Engine without draft support: False.
        worker.weight_transfer_engine = _RecordingEngine(supports_draft=False)
        assert worker_mod.WorkerFL.supports_draft_weight_updates(worker) is False

    def test_init_engine_parses_and_forwards(self, monkeypatch):
        engine = _RecordingEngine()
        worker, _ = _engine_worker(engine)
        worker_mod.WorkerFL.init_weight_transfer_engine(worker, {"be": "nccl"})
        assert engine.calls[0] == ("parse_init_info", {"be": "nccl"})
        assert engine.calls[1] == ("init_transfer_engine", ("typed", {"be": "nccl"}))

    def test_init_engine_without_engine_raises(self, monkeypatch):
        worker, _ = _engine_worker(None)
        with pytest.raises(RuntimeError, match="weight_transfer_config"):
            worker_mod.WorkerFL.init_weight_transfer_engine(worker, {})


# ---------------------------------------------------------------------------
# Small delegate methods
# ---------------------------------------------------------------------------


class TestDelegateMethods:
    def _worker(self):
        calls = []

        class _Runner:
            reset_mm_cache = lambda self: calls.append("mm")  # noqa: E731
            reset_encoder_cache = lambda self: calls.append("enc")  # noqa: E731
            get_model = lambda self: "model"  # noqa: E731
            get_draft_model = lambda self: "draft"  # noqa: E731
            get_supported_tasks = lambda self: ("generate",)  # noqa: E731
            get_encoder_timing_stats = lambda self: {"e": 1}  # noqa: E731
            take_draft_token_ids = lambda self: "draft-ids"  # noqa: E731
            add_lora = lambda self, r: calls.append(("add", r)) or True  # noqa: E731
            remove_lora = lambda self, i: calls.append(("rm", i)) or True  # noqa: E731
            list_loras = lambda self: {1, 2}  # noqa: E731
            pin_lora = lambda self, i: True  # noqa: E731
            update_max_model_len = lambda self, n: calls.append(("len", n))  # noqa: E731
            get_kv_cache_spec = lambda self: {"k": "v"}  # noqa: E731

        worker = SimpleNamespace(
            model_runner=_Runner(),
            model_config=SimpleNamespace(max_model_len=10),
            profiler=None,
        )
        return worker, calls

    def test_delegates_forward(self):
        worker, calls = self._worker()
        WorkerFL = worker_mod.WorkerFL
        WorkerFL.reset_mm_cache(worker)
        WorkerFL.reset_encoder_cache(worker)
        assert WorkerFL.get_model(worker) == "model"
        assert WorkerFL.get_draft_model(worker) == "draft"
        assert WorkerFL.get_supported_tasks(worker) == ("generate",)
        assert WorkerFL.get_encoder_timing_stats(worker) == {"e": 1}
        assert WorkerFL.take_draft_token_ids(worker) == "draft-ids"
        assert WorkerFL.add_lora(worker, "req") is True
        assert WorkerFL.remove_lora(worker, 5) is True
        assert WorkerFL.list_loras(worker) == {1, 2}
        assert WorkerFL.pin_lora(worker, 1) is True
        assert WorkerFL.check_health(worker) is None
        WorkerFL.update_max_model_len(worker, 99)
        assert worker.model_config.max_model_len == 99
        assert ("len", 99) in calls

    def test_update_max_model_len_without_runner(self):
        worker = SimpleNamespace(
            model_config=SimpleNamespace(max_model_len=1), model_runner=None
        )
        worker_mod.WorkerFL.update_max_model_len(worker, 7)
        assert worker.model_config.max_model_len == 7

    def test_get_kv_cache_spec_non_txda(self, monkeypatch):
        monkeypatch.setattr(
            worker_mod, "current_platform", SimpleNamespace(device_type="cuda")
        )
        worker, _ = self._worker()
        assert worker_mod.WorkerFL.get_kv_cache_spec(worker) == {"k": "v"}

    def test_get_kv_connector_handshake_metadata_no_group(self, monkeypatch):
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: False)
        worker, _ = self._worker()
        assert worker_mod.WorkerFL.get_kv_connector_handshake_metadata(worker) is None

    def test_get_kv_connector_handshake_metadata_returns_mapping(self, monkeypatch):
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: True)
        metadata = SimpleNamespace(meta=1)
        monkeypatch.setattr(
            worker_mod,
            "get_kv_transfer_group",
            lambda: SimpleNamespace(get_handshake_metadata=lambda: metadata),
        )
        monkeypatch.setattr(
            worker_mod,
            "get_pp_group",
            lambda: SimpleNamespace(rank_in_group=2),
        )
        monkeypatch.setattr(
            worker_mod,
            "get_tp_group",
            lambda: SimpleNamespace(rank_in_group=3),
        )
        worker, _ = self._worker()
        result = worker_mod.WorkerFL.get_kv_connector_handshake_metadata(worker)
        assert result == {(2, 3): metadata}

    def test_get_kv_connector_handshake_metadata_none_metadata(self, monkeypatch):
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(
            worker_mod,
            "get_kv_transfer_group",
            lambda: SimpleNamespace(get_handshake_metadata=lambda: None),
        )
        worker, _ = self._worker()
        assert worker_mod.WorkerFL.get_kv_connector_handshake_metadata(worker) is None
