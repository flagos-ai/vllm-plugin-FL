# Copyright (c) 2026 BAAI. All rights reserved.
"""WorkerFL helper functions and RPC-state machines on CPU.

The worker constructor wires the distributed executor and vendor patches;
these tests target the pure helpers and the weight-transfer / sleep-mode /
RPC surfaces that only need a SimpleNamespace-shaped worker.
"""

from importlib import import_module
from types import MethodType, SimpleNamespace

import pytest

pytest.importorskip("vllm", reason="requires real vllm")

worker_mod = import_module("vllm_fl.worker.worker")


def _ns(**attrs):
    return SimpleNamespace(**attrs)


# ---------------------------------------------------------------------------
# _normalize_process_group_backend
# ---------------------------------------------------------------------------


class TestNormalizeProcessGroupBackend:
    @pytest.mark.parametrize(
        "device_type,vendor,backend,expected",
        [
            ("ptpu", "sunrise", "flagcx", "pccl"),
            ("ptpu", "sunrise", "nccl", "pccl"),
            ("npu", "ascend", "flagcx", "hccl"),
            ("cuda", "amd", "flagcx", "nccl"),
            ("cuda", "nvidia", "nccl", "nccl"),
            ("xpu", "kunlunxin", "flagcx", "flagcx"),
            ("ptpu", "sunrise", "gloo", "gloo"),
        ],
    )
    def test_matrix(self, monkeypatch, device_type, vendor, backend, expected):
        fake_platforms = _ns(
            current_platform=_ns(device_type=device_type, vendor_name=vendor)
        )
        import sys

        monkeypatch.setitem(sys.modules, "vllm.platforms", fake_platforms)
        # The worker module imported current_platform already; patch the bound name.
        monkeypatch.setattr(
            worker_mod, "current_platform", fake_platforms.current_platform
        )
        assert worker_mod._normalize_process_group_backend(backend) == expected


# ---------------------------------------------------------------------------
# _is_hybrid_kv_model
# ---------------------------------------------------------------------------


class TestIsHybridKvModel:
    def test_mamba_align_mode_forces_hybrid(self):
        cfg = _ns(cache_config=_ns(mamba_cache_mode="align"))
        assert worker_mod._is_hybrid_kv_model(cfg) is True

    def test_model_is_hybrid_flag(self):
        cfg = _ns(
            cache_config=_ns(mamba_cache_mode="none"),
            model_config=_ns(is_hybrid=True),
        )
        assert worker_mod._is_hybrid_kv_model(cfg) is True

    def test_hf_layer_types_detect_hybrid(self):
        cfg = _ns(
            cache_config=_ns(mamba_cache_mode="none"),
            model_config=_ns(
                is_hybrid=False,
                hf_text_config=_ns(layer_types=["linear", "full_attention"]),
            ),
        )
        assert worker_mod._is_hybrid_kv_model(cfg) is True

    def test_all_full_attention_is_not_hybrid(self):
        cfg = _ns(
            cache_config=_ns(mamba_cache_mode="none"),
            model_config=_ns(
                is_hybrid=False,
                hf_text_config=_ns(layer_types=["full_attention", "full_attention"]),
            ),
        )
        assert worker_mod._is_hybrid_kv_model(cfg) is False

    def test_missing_config_pieces_default_false(self):
        cfg = _ns()
        assert worker_mod._is_hybrid_kv_model(cfg) is False

    def test_raising_is_hybrid_falls_back_to_layer_types(self):
        class _Raising:
            @property
            def is_hybrid(self):
                raise RuntimeError("unresolved")

        cfg = _ns(
            cache_config=_ns(mamba_cache_mode="none"),
            model_config=_Raising(),
        )
        cfg.model_config.hf_text_config = _ns(layer_types=["linear"])
        assert worker_mod._is_hybrid_kv_model(cfg) is True


# ---------------------------------------------------------------------------
# AsyncIntermediateTensors
# ---------------------------------------------------------------------------


class TestAsyncIntermediateTensors:
    def _make(self, handles=None, post=None):
        return worker_mod.AsyncIntermediateTensors(
            {"a": "tensor"}, comm_handles=handles, comm_postprocess=post
        )

    def test_tensors_attribute_triggers_wait(self):
        waited = []
        handle = _ns(wait=lambda: waited.append(1))
        ait = self._make(handles=[handle])
        assert ait.tensors == {"a": "tensor"}
        assert waited == [1]

    def test_wait_runs_postprocess(self):
        ran = []
        ait = self._make(post=[lambda: ran.append(1)])
        _ = ait.tensors
        assert ran == [1]

    def test_wait_is_idempotent(self):
        waited = []
        handle = _ns(wait=lambda: waited.append(1))
        ait = self._make(handles=[handle])
        _ = ait.tensors
        _ = ait.tensors
        assert waited == [1]

    def test_getattr_of_other_names_does_not_wait(self):
        waited = []
        handle = _ns(wait=lambda: waited.append(1))
        ait = self._make(handles=[handle])
        assert ait._comm_waited is False
        assert waited == []

    def test_no_handles_wait_still_marks(self):
        ait = self._make()
        _ = ait.tensors
        assert ait._comm_waited is True


# ---------------------------------------------------------------------------
# WorkerFL weight-transfer state machine
# ---------------------------------------------------------------------------


class _RecordingEngine:
    def __init__(self, supports_draft=True):
        self.supports_draft_weight_update = supports_draft
        self.calls = []

    def parse_init_info(self, info):
        self.calls.append(("parse", info))
        return info

    def init_transfer_engine(self, typed):
        self.calls.append(("init", typed))

    def start_weight_update(self):
        self.calls.append(("start",))

    def update_weights(self, info):
        self.calls.append(("update", info))

    def finish_weight_update(self):
        self.calls.append(("finish",))

    def reset_weight_update_target(self):
        self.calls.append(("reset",))

    def set_weight_update_target(self, model, config):
        self.calls.append(("target", model, config))


def _weight_worker(engine, draft_model=None, spec_cfg=None):
    runner = _ns(
        get_draft_model=lambda: draft_model,
        reset_lora_state=lambda: None,
    )
    w = _ns(
        weight_transfer_engine=engine,
        model_runner=runner,
        speculative_config=spec_cfg,
        vllm_config=_ns(),
        _weight_update_active=False,
        _weight_update_is_draft=False,
    )
    # Bind the real private helpers the RPC surface calls on self.
    for name in (
        "_check_weight_transfer_engine",
        "_set_draft_weight_update_target",
        "_start_weight_update",
        "get_draft_model",
    ):
        setattr(w, name, MethodType(getattr(worker_mod.WorkerFL, name), w))
    return w


class TestWeightTransferSession:
    def test_start_then_finish(self):
        engine = _RecordingEngine()
        w = _weight_worker(engine)
        worker_mod.WorkerFL._start_weight_update(w)
        assert w._weight_update_active is True
        assert ("start",) in engine.calls
        worker_mod.WorkerFL.finish_weight_update(w)
        assert w._weight_update_active is False
        assert ("finish",) in engine.calls and ("reset",) in engine.calls

    def test_double_start_raises(self):
        engine = _RecordingEngine()
        w = _weight_worker(engine)
        w._weight_update_active = True
        with pytest.raises(RuntimeError, match="already"):
            worker_mod.WorkerFL._start_weight_update(w)

    def test_update_without_start_raises(self):
        engine = _RecordingEngine()
        w = _weight_worker(engine)
        with pytest.raises(RuntimeError, match="start_weight_update must be called"):
            worker_mod.WorkerFL.update_weights(w, {})

    def test_update_failure_resets_session(self):
        class _Failing(_RecordingEngine):
            def update_weights(self, info):
                raise ValueError("chunk corrupt")

        engine = _Failing()
        w = _weight_worker(engine)
        w._weight_update_active = True
        with pytest.raises(ValueError):
            worker_mod.WorkerFL.update_weights(w, {})
        assert w._weight_update_active is False
        assert ("reset",) in engine.calls

    def test_start_failure_resets_target(self):
        class _Failing(_RecordingEngine):
            def start_weight_update(self):
                raise RuntimeError("engine refused")

        engine = _Failing()
        w = _weight_worker(engine)
        with pytest.raises(RuntimeError):
            worker_mod.WorkerFL._start_weight_update(w)
        assert ("reset",) in engine.calls
        assert w._weight_update_active is False

    def test_finish_without_start_raises(self):
        engine = _RecordingEngine()
        w = _weight_worker(engine)
        with pytest.raises(RuntimeError, match="without a matching start"):
            worker_mod.WorkerFL.finish_weight_update(w)

    def test_draft_requires_engine_support(self):
        engine = _RecordingEngine(supports_draft=False)
        w = _weight_worker(engine)
        with pytest.raises(RuntimeError, match="does not support"):
            worker_mod.WorkerFL._start_weight_update(w, is_draft=True)

    def test_draft_without_draft_model_raises_and_resets(self):
        engine = _RecordingEngine()
        w = _weight_worker(
            engine, draft_model=None, spec_cfg=_ns(draft_model_config=_ns())
        )
        with pytest.raises(RuntimeError, match="no draft model"):
            worker_mod.WorkerFL._start_weight_update(w, is_draft=True)
        assert ("reset",) in engine.calls

    def test_draft_session_skips_lora_reset_on_finish(self):
        engine = _RecordingEngine()
        lora_resets = []
        w = _weight_worker(
            engine,
            draft_model=_ns(),
            spec_cfg=_ns(draft_model_config=_ns()),
        )
        w.model_runner.reset_lora_state = lambda: lora_resets.append(1)
        worker_mod.WorkerFL._start_weight_update(w, is_draft=True)
        assert w._weight_update_is_draft is True
        worker_mod.WorkerFL.finish_weight_update(w)
        # Draft sessions must not reset the target model's LoRA state.
        assert lora_resets == []

    def test_non_draft_finish_resets_lora(self):
        engine = _RecordingEngine()
        lora_resets = []
        w = _weight_worker(engine)
        w.model_runner.reset_lora_state = lambda: lora_resets.append(1)
        worker_mod.WorkerFL._start_weight_update(w)
        worker_mod.WorkerFL.finish_weight_update(w)
        assert lora_resets == [1]


# ---------------------------------------------------------------------------
# supports_draft_weight_updates / init_weight_transfer_engine
# ---------------------------------------------------------------------------


class TestDraftWeightGate:
    def test_requires_every_condition(self):
        engine = _RecordingEngine()
        w = _weight_worker(
            engine, draft_model=_ns(), spec_cfg=_ns(draft_model_config=_ns())
        )
        assert worker_mod.WorkerFL.supports_draft_weight_updates(w) is True

    def test_missing_engine_is_false(self):
        w = _weight_worker(
            None, draft_model=_ns(), spec_cfg=_ns(draft_model_config=_ns())
        )
        assert worker_mod.WorkerFL.supports_draft_weight_updates(w) is False

    def test_no_draft_model_is_false(self):
        engine = _RecordingEngine()
        w = _weight_worker(
            engine, draft_model=None, spec_cfg=_ns(draft_model_config=_ns())
        )
        assert worker_mod.WorkerFL.supports_draft_weight_updates(w) is False

    def test_no_spec_config_is_false(self):
        engine = _RecordingEngine()
        w = _weight_worker(engine, draft_model=_ns(), spec_cfg=None)
        assert worker_mod.WorkerFL.supports_draft_weight_updates(w) is False

    def test_init_engine_parses_and_inits(self):
        engine = _RecordingEngine()
        w = _weight_worker(engine)
        worker_mod.WorkerFL.init_weight_transfer_engine(w, {"backend": "nccl"})
        assert ("parse", {"backend": "nccl"}) in engine.calls
        assert ("init", {"backend": "nccl"}) in engine.calls

    def test_init_without_engine_raises(self):
        w = _weight_worker(None)
        with pytest.raises(RuntimeError, match="Weight transfer not configured"):
            worker_mod.WorkerFL.init_weight_transfer_engine(w, {})


# ---------------------------------------------------------------------------
# update_max_model_len / simple delegations
# ---------------------------------------------------------------------------


class TestSimpleDelegations:
    def _worker(self):
        return _ns(
            model_config=_ns(max_model_len=64),
            model_runner=_ns(
                update_max_model_len=lambda n: n,
                reset_mm_cache=lambda: None,
                reset_encoder_cache=lambda: None,
                get_model=lambda: "model",
                get_draft_model=lambda: "draft",
                add_lora=lambda r: True,
                remove_lora=lambda i: True,
                list_loras=lambda: {1, 2},
                pin_lora=lambda i: False,
                get_supported_tasks=lambda: ("generate",),
                get_encoder_timing_stats=lambda: {},
                sample_tokens=lambda g: "sampled",
                take_draft_token_ids=lambda: "draft-ids",
            ),
        )

    def test_update_max_model_len_propagates(self, caplog):
        w = self._worker()
        worker_mod.WorkerFL.update_max_model_len(w, 128)
        assert w.model_config.max_model_len == 128

    @pytest.mark.parametrize(
        "method,args,expected",
        [
            ("sample_tokens", (None,), "sampled"),
            ("take_draft_token_ids", (), "draft-ids"),
            ("get_model", (), "model"),
            ("get_draft_model", (), "draft"),
            ("get_supported_tasks", (), ("generate",)),
            ("get_encoder_timing_stats", (), {}),
            ("list_loras", (), {1, 2}),
        ],
    )
    def test_delegation(self, method, args, expected):
        w = self._worker()
        assert getattr(worker_mod.WorkerFL, method)(w, *args) == expected

    def test_lora_delegations(self):
        w = self._worker()
        assert worker_mod.WorkerFL.add_lora(w, "req") is True
        assert worker_mod.WorkerFL.remove_lora(w, 1) is True
        assert worker_mod.WorkerFL.pin_lora(w, 1) is False

    def test_check_health_is_noop(self):
        assert worker_mod.WorkerFL.check_health(_ns()) is None

    def test_reset_caches_delegate(self):
        calls = []
        w = _ns(
            model_runner=_ns(
                reset_mm_cache=lambda: calls.append("mm"),
                reset_encoder_cache=lambda: calls.append("enc"),
            )
        )
        worker_mod.WorkerFL.reset_mm_cache(w)
        worker_mod.WorkerFL.reset_encoder_cache(w)
        assert calls == ["mm", "enc"]


# ---------------------------------------------------------------------------
# _num_workspace_lanes
# ---------------------------------------------------------------------------


class TestNumWorkspaceLanes:
    def test_v2_runner_with_supported(self):
        cfg = _ns(
            speculative_config=None,
            scheduler_config=_ns(mamba_cache_mode="align"),
            parallel_config=_ns(tensor_parallel_size=1),
            model_config=_ns(
                is_hybrid=True, hf_text_config=_ns(layer_types=["linear"])
            ),
        )
        lanes = worker_mod._num_workspace_lanes(cfg, use_v2_model_runner=True)
        assert isinstance(lanes, int)

    def test_v1_runner_defaults(self):
        cfg = _ns(
            speculative_config=None,
            scheduler_config=_ns(mamba_cache_mode="none"),
            parallel_config=_ns(tensor_parallel_size=4),
            model_config=_ns(is_hybrid=False),
        )
        lanes = worker_mod._num_workspace_lanes(cfg, use_v2_model_runner=False)
        assert isinstance(lanes, int)
