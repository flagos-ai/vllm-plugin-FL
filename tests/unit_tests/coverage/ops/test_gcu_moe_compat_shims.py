# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the GCU ``_moe_C`` ABI compatibility shims.

``vllm_fl/dispatch/backends/vendor/gcu/impl/moe_align_block_size.py``
adapts vLLM 0.32's wider ``moe_align_block_size`` / ``topk_softmax``
signatures to the 7-argument and 6-argument Enflame ``_moe_C`` schemas.
The shims are exercised here with a fake ``vllm._custom_ops`` module, a
recording ``torch.ops._moe_C`` namespace, and real CPU tensors: the
align wrapper must drop the unused ``scatter_idx`` and forward exactly
the seven positional schema arguments, the topk wrapper must forward
six arguments and zero the padded rows itself, both installers must be
idempotent, and an import failure must degrade to a warning without
marking the patch applied. Every global touch (sys.modules entries,
``torch.ops`` namespace, patch-state dictionaries, logger handler) is
restored by monkeypatch or the autouse fixture.
"""

import importlib.util
import logging
import sys
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = (
    _REPOSITORY_ROOT
    / "vllm_fl/dispatch/backends/vendor/gcu/impl/moe_align_block_size.py"
)

_LOADED = False


def _load_under_test():
    """Load ``moe_align_block_size`` under test once, at test time."""
    global _LOADED, gcu_compat
    if _LOADED:
        return
    spec = importlib.util.spec_from_file_location("gcu_moe_compat_under_test", _SOURCE)
    gcu_compat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gcu_compat)
    _LOADED = True


@pytest.fixture(autouse=True)
def _fresh_patch_state(monkeypatch):
    """Give every test fresh, restorable patch-state dictionaries."""
    _load_under_test()
    monkeypatch.setattr(gcu_compat, "_PATCH_STATE", {"applied": False})
    monkeypatch.setattr(gcu_compat, "_TOP_K_STATE", {"applied": False})


@contextmanager
def _captured_logger_records(logger):
    """Capture INFO+ logger output with a temporary handler and level.

    Both the handler and the logger level are restored on exit. INFO also
    lets the failure-path WARNING records through.
    """
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    previous_level = logger.level
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)


def _install_fake_custom_ops(monkeypatch):
    """Install a fake ``vllm._custom_ops`` target for the patch installers.

    The stubs live only in ``sys.modules`` for the duration of the test
    and the submodule is linked on the parent package as well.
    """
    vllm = ModuleType("vllm")
    vllm.__path__ = []
    custom_ops = ModuleType("vllm._custom_ops")
    custom_ops.moe_align_block_size = lambda *args, **kwargs: None
    custom_ops.topk_softmax = lambda *args, **kwargs: None
    vllm._custom_ops = custom_ops
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", custom_ops)
    return custom_ops


def _install_fake_moe_c(monkeypatch):
    """Replace ``torch.ops._moe_C`` with recorders; returns calls + sentinel."""
    recorded = {"moe_align_block_size": [], "topk_softmax": []}
    sentinel = object()

    def moe_align_block_size(*args, **kwargs):
        recorded["moe_align_block_size"].append((args, kwargs))
        return sentinel

    def topk_softmax(*args, **kwargs):
        recorded["topk_softmax"].append((args, kwargs))
        return sentinel

    namespace = SimpleNamespace(
        moe_align_block_size=moe_align_block_size, topk_softmax=topk_softmax
    )
    monkeypatch.setattr(torch.ops, "_moe_C", namespace, raising=False)
    return recorded, sentinel


def _assert_recorded_call(recorded_call, expected_args):
    args, kwargs = recorded_call
    assert len(args) == len(expected_args)
    for actual, expected in zip(args, expected_args):
        assert actual is expected
    assert kwargs == {}


def test_moe_align_patch_installs_compat_wrapper_and_logs(monkeypatch):
    custom_ops = _install_fake_custom_ops(monkeypatch)
    original = custom_ops.moe_align_block_size

    with _captured_logger_records(gcu_compat.logger) as stream:
        gcu_compat.apply_moe_align_block_size_gcu_patch()

    wrapper = custom_ops.moe_align_block_size
    assert wrapper is not original
    assert wrapper.__name__ == "moe_align_block_size_compat"
    assert gcu_compat._PATCH_STATE["applied"] is True
    assert (
        "Patched vLLM moe_align_block_size for the GCU 7-argument _moe_C schema"
        in stream.getvalue()
    )


def test_moe_align_compat_drops_scatter_idx_and_keeps_seven_schema_args(monkeypatch):
    custom_ops = _install_fake_custom_ops(monkeypatch)
    recorded, sentinel = _install_fake_moe_c(monkeypatch)
    gcu_compat.apply_moe_align_block_size_gcu_patch()

    topk_ids = torch.tensor([[0, 1], [1, 2]])
    num_experts, block_size = 4, 2
    sorted_token_ids = torch.zeros(10, dtype=torch.int32)
    experts_ids = torch.zeros(5, dtype=torch.int32)
    num_tokens_post_pad = torch.zeros(1, dtype=torch.int32)
    expert_map = torch.tensor([0, 1, 2, -1], dtype=torch.int32)

    with_expert_map = custom_ops.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        expert_map,
        None,
    )
    assert with_expert_map is sentinel
    _assert_recorded_call(
        recorded["moe_align_block_size"][-1],
        (
            topk_ids,
            num_experts,
            block_size,
            sorted_token_ids,
            experts_ids,
            num_tokens_post_pad,
            expert_map,
        ),
    )

    # The vLLM 0.32 wrapper appends a None expert_map positionally as
    # well; the shim must forward it unchanged.
    without_expert_map = custom_ops.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_token_ids,
        experts_ids,
        num_tokens_post_pad,
        None,
        None,
    )
    assert without_expert_map is sentinel
    args, kwargs = recorded["moe_align_block_size"][-1]
    assert len(args) == 7
    assert args[-1] is None
    assert kwargs == {}
    assert len(recorded["moe_align_block_size"]) == 2


def test_moe_align_compat_rejects_scatter_idx(monkeypatch):
    custom_ops = _install_fake_custom_ops(monkeypatch)
    recorded, _ = _install_fake_moe_c(monkeypatch)
    gcu_compat.apply_moe_align_block_size_gcu_patch()

    with pytest.raises(NotImplementedError, match="does not support scatter_idx"):
        custom_ops.moe_align_block_size(
            torch.zeros(2, 2),
            4,
            2,
            torch.zeros(10, dtype=torch.int32),
            torch.zeros(5, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            None,
            torch.tensor(0),
        )
    assert recorded["moe_align_block_size"] == []


def test_moe_align_patch_is_idempotent(monkeypatch):
    custom_ops = _install_fake_custom_ops(monkeypatch)

    with _captured_logger_records(gcu_compat.logger) as stream:
        gcu_compat.apply_moe_align_block_size_gcu_patch()
        wrapper = custom_ops.moe_align_block_size
        gcu_compat.apply_moe_align_block_size_gcu_patch()

    assert custom_ops.moe_align_block_size is wrapper
    assert stream.getvalue().count("Patched vLLM moe_align_block_size") == 1


def test_topk_softmax_compat_masks_padded_rows_and_forwards_six_args(monkeypatch):
    custom_ops = _install_fake_custom_ops(monkeypatch)
    recorded, _ = _install_fake_moe_c(monkeypatch)
    gcu_compat.apply_topk_softmax_gcu_patch()

    topk_weights = torch.arange(1.0, 7.0).reshape(3, 2)
    topk_ids = torch.zeros(3, 2, dtype=torch.int32)
    token_expert_indices = torch.zeros(3, 2, dtype=torch.int64)
    gating_output = torch.zeros(3, 5)
    e_score_correction_bias = torch.linspace(-0.5, 0.5, 5)
    is_padding = torch.tensor([1, 0, 1], dtype=torch.int32)

    custom_ops.topk_softmax(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        True,
        e_score_correction_bias,
        is_padding,
    )

    _assert_recorded_call(
        recorded["topk_softmax"][-1],
        (
            topk_weights,
            topk_ids,
            token_expert_indices,
            gating_output,
            True,
            e_score_correction_bias,
        ),
    )
    # The GCU schema has no is_padding argument, so the shim zeroes the
    # padded rows itself: rows 0 and 2 vanish, row 1 survives untouched.
    assert torch.equal(topk_weights, torch.tensor([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]]))


def test_topk_softmax_compat_without_padding_leaves_weights_untouched(monkeypatch):
    custom_ops = _install_fake_custom_ops(monkeypatch)
    recorded, _ = _install_fake_moe_c(monkeypatch)
    gcu_compat.apply_topk_softmax_gcu_patch()

    topk_weights = torch.arange(1.0, 7.0).reshape(3, 2)
    weights_before = topk_weights.clone()
    topk_ids = torch.zeros(3, 2, dtype=torch.int32)
    token_expert_indices = torch.zeros(3, 2, dtype=torch.int64)
    gating_output = torch.zeros(3, 5)

    custom_ops.topk_softmax(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        False,
        None,
        None,
    )

    assert torch.equal(topk_weights, weights_before)
    args, kwargs = recorded["topk_softmax"][-1]
    assert len(args) == 6
    assert args[4] is False
    assert args[5] is None
    assert kwargs == {}


def test_topk_softmax_patch_is_idempotent(monkeypatch):
    custom_ops = _install_fake_custom_ops(monkeypatch)

    with _captured_logger_records(gcu_compat.logger) as stream:
        gcu_compat.apply_topk_softmax_gcu_patch()
        wrapper = custom_ops.topk_softmax
        gcu_compat.apply_topk_softmax_gcu_patch()

    assert custom_ops.topk_softmax is wrapper
    assert stream.getvalue().count("Patched vLLM topk_softmax") == 1
    assert gcu_compat._TOP_K_STATE["applied"] is True


@pytest.mark.parametrize(
    ("which", "log_prefix", "state_key"),
    [
        ("align", "Failed to patch moe_align_block_size for GCU", "_PATCH_STATE"),
        ("topk", "Failed to patch topk_softmax for GCU", "_TOP_K_STATE"),
    ],
)
def test_import_failure_logs_warning_and_keeps_state_unapplied(
    monkeypatch, which, log_prefix, state_key
):
    # A vllm stub without the _custom_ops submodule makes the installer's
    # import raise; the installer must degrade to a warning.
    vllm = ModuleType("vllm")
    vllm.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", None)

    apply = {
        "align": gcu_compat.apply_moe_align_block_size_gcu_patch,
        "topk": gcu_compat.apply_topk_softmax_gcu_patch,
    }[which]

    with _captured_logger_records(gcu_compat.logger) as stream:
        apply()

    log_text = stream.getvalue()
    assert log_text.startswith(log_prefix)
    assert "vllm._custom_ops" in log_text
    assert getattr(gcu_compat, state_key)["applied"] is False
