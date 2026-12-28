# Copyright 2026 BAAI. All rights reserved.

"""Stage-4 supplementary coverage: ModelRunnerFL method bodies via AST exec.

``vllm_fl/worker/model_runner.py`` is the single largest gap of the
applicable caliber (~2,700 missing statements, 42% of the whole gap): the
constructor requires a fully resolved ``VllmConfig`` whose ``ModelConfig``
reaches the model hub — unavailable on CPU CI. Following the stage-3
pattern (``test_worker_stage3._method``), this file extracts method bodies
verbatim from the class AST, compiles and executes them against state
doubles. The executed code is the **production body**; only external
collaborators (device functions, attention backends, streams, loggers)
are doubled, and every test asserts on the observable result.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

mr_mod = pytest.importorskip("vllm_fl.worker.model_runner")

SOURCE = Path(mr_mod.__file__).resolve()
_TREE: dict[str, ast.Module] = {}


def _resolve_type_name(name):
    """Find a type annotation name from the module that defines it.

    model_runner imports these under TYPE_CHECKING only (vllm.v1.core.sched
    .output), so extracted method bodies need them seeded explicitly.
    ExecuteModelState is defined in the module itself and is therefore always
    present in the namespace copy.
    """
    try:
        from vllm.v1.core.sched import output as _sched

        resolved = getattr(_sched, name, None)
        if resolved is not None:
            return resolved
    except Exception:
        pass
    return name


def _method(class_name: str, method_name: str, patches: dict | None = None):
    """Extract, compile and execute one method into a callable.

    The code object is the verbatim production body compiled from the
    source tree; it resolves free names from a copy of the real module
    globals so production helpers behave exactly as at runtime.
    """
    if "tree" not in _TREE:
        _TREE["tree"] = ast.parse(
            SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE)
        )
    tree = _TREE["tree"]
    cls = next(n for n in tree.body if getattr(n, "name", None) == class_name)
    method = next(
        (n for n in cls.body if getattr(n, "name", None) == method_name), None
    )
    if method is None:
        pytest.skip(f"{class_name}.{method_name} absent")
    method.decorator_list = []
    module = ast.Module(body=[method], type_ignores=[])
    code = compile(module, str(SOURCE), "exec", dont_inherit=True)
    namespace = dict(mr_mod.__dict__)
    # Upstream moved some type annotations to method-local imports; bodies
    # exec'd outside the module need those names seeded explicitly.
    for _missing in ("SchedulerOutput", "GrammarOutput", "ExecuteModelState"):
        if _missing not in namespace:
            namespace[_missing] = _resolve_type_name(_missing)
    if patches:
        namespace.update(patches)
    exec(code, namespace)
    return namespace[method_name]


def _runner(**attrs) -> NS:
    """A ModelRunnerFL-shaped state double for driving method bodies."""
    runner = NS(
        vllm_config=NS(
            model_config=NS(
                dtype=torch.float16,
                seed=0,
                max_model_len=128,
                is_multimodal=False,
                disable_clip=True,
            ),
            cache_config=NS(
                cache_dtype="auto",
                num_gpu_blocks=None,
                block_size=16,
                enable_prefix_caching=True,
                calculate_kv_scales=False,
                kv_cache_memory_bytes=None,
            ),
            scheduler_config=NS(
                max_num_seqs=4,
                max_num_batched_tokens=64,
                chunked_prefill_enabled=True,
                send_scheduler_output_before_kv_transfer=False,
            ),
            parallel_config=NS(tensor_parallel_size=1),
            compilation_config=NS(compilation_mode=None, cudagraph_capture_sizes=[]),
            speculative_config=None,
            lora_config=None,
            observability_config=NS(collect_model_forward_time=False),
        ),
        model_config=NS(
            dtype=torch.float16, seed=0, max_model_len=128, is_multimodal=False
        ),
        cache_config=NS(
            cache_dtype="auto",
            num_gpu_blocks=None,
            block_size=16,
            enable_prefix_caching=True,
        ),
        scheduler_config=NS(
            max_num_seqs=4, max_num_batched_tokens=64, chunked_prefill_enabled=True
        ),
        parallel_config=NS(tensor_parallel_size=1),
        compilation_config=NS(cudagraph_capture_sizes=[]),
        speculative_config=None,
        lora_config=None,
        observability_config=NS(collect_model_forward_time=False),
        device=torch.device("cpu"),
        dtype=torch.float16,
        _dummy_run_states=[],
        is_multimodal=False,
        positions=torch.arange(64),
        uses_mrope=False,
    )
    for key, value in attrs.items():
        setattr(runner, key, value)
    return runner


class TestModuleHelpersStage4:
    """Module-level helpers executed directly."""

    def test_accelerator_synchronize_dispatches_to_torch(self, monkeypatch):
        # musa hosts read device_type == "musa" and take the torch_musa arm;
        # pin the generic arm explicitly so the assertion holds everywhere.
        monkeypatch.setattr(mr_mod, "current_platform", NS(device_type="cuda"))
        calls = []
        monkeypatch.setattr(
            torch.accelerator, "synchronize", lambda: calls.append("sync")
        )
        mr_mod._accelerator_synchronize()
        assert calls == ["sync"]

    def test_accelerator_synchronize_musa_arm(self, monkeypatch):
        import types

        calls = []
        musa = types.ModuleType("torch_musa")
        musa.synchronize = lambda: calls.append("musa")
        monkeypatch.setitem(sys.modules, "torch_musa", musa)
        platform = NS(device_type="musa")
        monkeypatch.setattr(mr_mod, "current_platform", platform)
        mr_mod._accelerator_synchronize()
        assert calls == ["musa"]

    def test_device_graph_capture_builds_context(self, monkeypatch):
        import contextlib

        made = []
        new_stream = Mock()
        new_stream.__ne__ = Mock(return_value=True)
        entered = contextlib.nullcontext()

        def stream_ctx(s):
            made.append(("enter", s))
            return entered

        streams = NS(
            current_stream=lambda: "curr",
            Stream=lambda device: made.append("stream") or new_stream,
            stream=stream_ctx,
        )
        monkeypatch.setattr(mr_mod.current_platform, "torch_device_fn", streams)
        with mr_mod._device_graph_capture(torch.device("cpu"), None):
            pass
        assert made[0] == "stream"
        assert made[1] == ("enter", new_stream)

    def test_device_graph_capture_supplied_context_no_new_stream(self, monkeypatch):
        import contextlib

        made = []
        stream = Mock()
        stream.__ne__ = Mock(return_value=True)
        entered = contextlib.nullcontext()

        def stream_ctx(s):
            made.append(("enter", s))
            return entered

        streams = NS(
            current_stream=lambda: "curr",
            Stream=lambda device: made.append("BAD") or Mock(),
            stream=stream_ctx,
        )
        monkeypatch.setattr(mr_mod.current_platform, "torch_device_fn", streams)
        with mr_mod._device_graph_capture(torch.device("cpu"), NS(stream=stream)):
            pass
        assert made == [("enter", stream)]

    def test_get_parameter_for_reload_unwraps_lora(self):
        from vllm.lora.layers import BaseLayerWithLoRA

        base = torch.nn.Linear(4, 4)
        holder = BaseLayerWithLoRA.__new__(BaseLayerWithLoRA)
        torch.nn.Module.__init__(holder)
        holder.base_layer = base
        module = torch.nn.Module()
        module.holder = holder
        assert mr_mod._get_parameter_for_reload(module, "holder.weight") is base.weight

    def test_get_parameter_for_reload_plain(self):
        module = torch.nn.Linear(4, 4)
        assert mr_mod._get_parameter_for_reload(module, "weight") is module.weight

    def test_count_nans_per_row_counts_last_dim(self):
        logits = torch.tensor([[1.0, float("nan"), 2.0], [float("nan")] * 3])
        assert mr_mod.count_nans_per_row(logits).tolist() == [1, 3]

    def test_nans_to_dict_empty_and_mapping(self):
        # Production semantics: every request in the map gets an entry;
        # rows without counts report 0 (requests and rows need not match).
        assert mr_mod.nans_to_dict([], {}) == {}
        assert mr_mod.nans_to_dict([0, 2], {"a": 0, "b": 1}) == {
            "a": 0,
            "b": 2,
        }
        assert mr_mod.nans_to_dict([5], {"short": 0, "beyond": 1}) == {
            "short": 5,
            "beyond": 0,
        }

    def test_prepare_comm_buffer_passthrough(self):
        assert mr_mod._prepare_comm_buffer(1, 2, k=3) is None


class TestSmallMethodsStage4:
    """Small state-mutating methods driven with the real body."""

    def test_update_max_model_len_sets_attribute(self):
        fn = _method("ModelRunnerFL", "update_max_model_len")
        runner = _runner()
        fn(runner, 512)
        assert runner.max_model_len == 512

    def test_update_max_model_len_with_draft_config_none(self):
        fn = _method("ModelRunnerFL", "update_max_model_len")
        runner = _runner(
            speculative_config=NS(draft_model_config=None),
            max_model_len=64,
        )
        fn(runner, 512)
        assert runner.effective_drafter_max_model_len == 512

    def test_update_max_model_len_draft_has_own_len(self):
        fn = _method("ModelRunnerFL", "update_max_model_len")
        runner = _runner(
            speculative_config=NS(draft_model_config=NS(max_model_len=256))
        )
        fn(runner, 512)
        assert not hasattr(runner, "effective_drafter_max_model_len")

    def test_reset_mm_cache_clears_budget_and_runner(self):
        fn = _method("ModelRunnerFL", "reset_mm_cache")
        budget = NS(reset_cache=lambda: cleared.append(True))
        cleared = []
        late = NS(clear=lambda: cleared.append("late"))
        runner = _runner(mm_budget=budget, late_interaction_runner=late)
        fn(runner)
        assert cleared == [True, "late"]

    def test_reset_encoder_cache_clears(self):
        fn = _method("ModelRunnerFL", "reset_encoder_cache")
        cleared = []
        late = NS(clear=lambda: cleared.append("late"))
        runner = _runner(encoder_cache={1: 2}, late_interaction_runner=late)
        fn(runner)
        assert runner.encoder_cache == {}
        assert cleared == ["late"]

    def test_post_kv_cache_wake_up_calls_init_fp8(self):
        fn = _method("ModelRunnerFL", "post_kv_cache_wake_up")
        runner = _runner()
        calls = []
        runner.init_fp8_kv_scales = lambda: calls.append(True)
        fn(runner)
        assert calls == [True]

    def test_get_positions_int_slice(self):
        fn = _method("ModelRunnerFL", "_get_positions")
        runner = _runner()
        out = fn(runner, 5)
        assert out.tolist() == [0, 1, 2, 3, 4]

    def test_get_positions_tensor_slice(self):
        fn = _method("ModelRunnerFL", "_get_positions")
        runner = _runner()
        out = fn(runner, torch.arange(4))
        assert out.tolist() == [0, 1, 2, 3]

    def test_get_positions_mrope_int(self):
        # mrope positions are [3, max_len]; the int branch returns
        # gpu[:, :num_tokens] — a 2D per-axis slice.
        fn = _method("ModelRunnerFL", "_get_positions")
        runner = _runner(uses_mrope=True)
        gpu = torch.arange(18).reshape(3, 6)
        runner.mrope_positions = NS(gpu=gpu)
        out = fn(runner, 5)
        assert out.shape == (3, 5)
        assert out.tolist() == [[0, 1, 2, 3, 4], [6, 7, 8, 9, 10], [12, 13, 14, 15, 16]]

    def test_get_positions_mrope_tensor(self):
        # tensor index: gpu[:, idx] gathers per-axis positions column-wise.
        fn = _method("ModelRunnerFL", "_get_positions")
        runner = _runner(uses_mrope=True)
        gpu = torch.arange(18).reshape(3, 6)
        runner.mrope_positions = NS(gpu=gpu)
        out = fn(runner, torch.arange(4))
        assert out.shape == (3, 4)
        assert out.tolist() == [[0, 1, 2, 3], [6, 7, 8, 9], [12, 13, 14, 15]]

    def test_jit_warmup_registry_setter(self):
        fn = _method("ModelRunnerFL", "jit_warmup_registry")
        # fn is the property getter extracted as a function
        runner = NS(__dict__={})
        reg = Mock()
        runner.__dict__["_jit_warmup_registry"] = reg
        assert fn(runner) is reg
