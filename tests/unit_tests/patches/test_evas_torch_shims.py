# Copyright (c) 2026 BAAI. All rights reserved.
"""Contract probes for EVAS pure-torch shims and their shared skeleton."""

from __future__ import annotations

import re
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches import (
    _patch_utils,
    _torch_shim,
    buffer_writes,
    logprob,
    mamba_align,
    mamba_num_accepted,
    rope_positions,
    structured_output,
)


@dataclass
class ProbeCall:
    """Positional and keyword arguments for one contract probe call."""

    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)


def _as_call(value: Any) -> ProbeCall:
    if isinstance(value, ProbeCall):
        return value
    if isinstance(value, dict):
        return ProbeCall(kwargs=dict(value))
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], dict):
        return ProbeCall(tuple(value[0]), dict(value[1]))
    if isinstance(value, tuple):
        return ProbeCall(args=value)
    return ProbeCall(args=(value,))


def assert_contract_equal(
    left: Any,
    right: Any,
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    path: str = "value",
) -> None:
    """Recursively compare outputs and mutated inputs from two probe arms."""
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        assert isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor), (
            f"{path}: tensor vs {type(right).__name__}"
        )
        assert left.dtype == right.dtype, f"{path}: dtype {left.dtype} != {right.dtype}"
        assert left.shape == right.shape, f"{path}: shape {left.shape} != {right.shape}"
        if left.is_floating_point():
            assert torch.allclose(left, right, rtol=rtol, atol=atol, equal_nan=True), (
                f"{path}: tensor mismatch\nleft={left}\nright={right}"
            )
        else:
            assert torch.equal(left, right), (
                f"{path}: tensor mismatch\nleft={left}\nright={right}"
            )
        return
    if isinstance(left, dict) and isinstance(right, dict):
        assert set(left) == set(right), f"{path}: keys {set(left)} != {set(right)}"
        for key in left:
            assert_contract_equal(
                left[key], right[key], atol=atol, rtol=rtol, path=f"{path}.{key}"
            )
        return
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        assert len(left) == len(right), f"{path}: length {len(left)} != {len(right)}"
        for index, (a, b) in enumerate(zip(left, right)):
            assert_contract_equal(a, b, atol=atol, rtol=rtol, path=f"{path}[{index}]")
        return
    if (
        hasattr(left, "__dict__")
        and hasattr(right, "__dict__")
        and type(left) is type(right)
    ):
        assert_contract_equal(vars(left), vars(right), atol=atol, rtol=rtol, path=path)
        return
    assert left == right, f"{path}: {left!r} != {right!r}"


def run_contract_probe(
    shim: Callable[..., Any],
    reference: Callable[..., Any],
    make_inputs: Callable[[Any], Any],
    cases: list[Any],
    *,
    atol: float = 0.0,
    rtol: float = 0.0,
    compare: Callable[[Any, Any, ProbeCall, ProbeCall, Any], None] | None = None,
) -> None:
    """Run every case on the shim and reference and compare both arms.

    ``make_inputs(case)`` must return fresh arguments for one call (a
    ``ProbeCall``, a dict of kwargs, or a tuple of args).  It is called once
    per arm so in-place writes cannot leak between the shim and reference.
    """
    for case in cases:
        shim_call = _as_call(make_inputs(case))
        ref_call = _as_call(make_inputs(case))
        shim_out = shim(*shim_call.args, **shim_call.kwargs)
        ref_out = reference(*ref_call.args, **ref_call.kwargs)
        if compare is not None:
            compare(shim_out, ref_out, shim_call, ref_call, case)
            continue
        assert_contract_equal(shim_out, ref_out, atol=atol, rtol=rtol, path="output")
        assert_contract_equal(shim_call, ref_call, atol=atol, rtol=rtol, path="inputs")


def test_install_shim_binds_marks_latches_and_rolls_back():
    module = types.ModuleType("fake_torch_shim")
    module._PATCHED = False
    owner = SimpleNamespace(value="original")

    def replacement():
        return "new"

    mark = _patch_utils.undo_mark()
    _patch_utils.record_binding(module, "_PATCHED")
    _torch_shim.install_shim(
        module.__dict__,
        bindings=[(owner, "value", replacement)],
        markers=[(replacement, "_evas_probe")],
    )
    assert owner.value is replacement
    assert _patch_utils.is_patched(replacement, "_evas_probe")
    assert module._PATCHED is True

    _patch_utils.undo_to(mark)
    assert owner.value == "original"
    assert not hasattr(replacement, "_evas_probe")
    assert module._PATCHED is False

    _torch_shim.install_shim(module.__dict__, bindings=[(owner, "value", replacement)])
    assert owner.value is replacement and module._PATCHED is True

    marker_only = types.ModuleType("marker_only_shim")
    _torch_shim.install_shim(
        marker_only.__dict__,
        bindings=[],
        markers=[(replacement, "_evas_torch")],
    )
    assert _patch_utils.is_patched(replacement, "_evas_torch")
    assert not hasattr(marker_only, "_PATCHED")


def test_kernel_shim_normalizes_grid_and_forwards_call():
    class _ProbeShim(_torch_shim.KernelShim):
        def run(self, grid, *args, **kwargs):
            return grid, args, kwargs

    shim = _ProbeShim()
    assert shim[(3,)](1, flag=True) == ((3,), (1,), {"flag": True})
    assert shim[2](1) == ((2,), (1,), {})


class _FakeStagedWrite:
    def __init__(self, rows: int, cols: int):
        self.gpu = torch.zeros(rows, cols, dtype=torch.int32)
        self._staged_write_indices: list[int] = []
        self._staged_write_starts: list[int] = []
        self._staged_write_contents: list[int] = []
        self._staged_write_cu_lens: list[int] = []

    def stage(self, index: int, start: int, values: list[int]) -> None:
        self._staged_write_indices.append(index)
        self._staged_write_starts.append(start)
        self._staged_write_contents.extend(values)
        self._staged_write_cu_lens.append(len(self._staged_write_contents))

    def apply_write(self) -> None:
        buffer_writes._apply_write(self)

    def clear_staged_writes(self) -> None:
        self._staged_write_indices.clear()
        self._staged_write_starts.clear()
        self._staged_write_contents.clear()
        self._staged_write_cu_lens.clear()


def _reference_apply_write(staged: _FakeStagedWrite) -> None:
    prev = 0
    for index, start, cu in zip(
        staged._staged_write_indices,
        staged._staged_write_starts,
        staged._staged_write_cu_lens,
    ):
        values = staged._staged_write_contents[prev:cu]
        prev = cu
        if values:
            end = start + len(values)
            staged.gpu[index, start:end] = torch.tensor(values, dtype=staged.gpu.dtype)
    staged.clear_staged_writes()


def _staged_inputs(case):
    writes, shape = case
    staged = _FakeStagedWrite(*shape)
    for index, start, values in writes:
        staged.stage(index, start, values)
    return ProbeCall(args=(staged,))


def test_staged_writes_torch_contract_and_fused_apply():
    run_contract_probe(
        buffer_writes._apply_write,
        _reference_apply_write,
        _staged_inputs,
        [
            ([], (2, 4)),
            ([(0, 1, [7, 8])], (3, 5)),
            ([(0, 0, [1, 2]), (2, 2, [3, 4, 5])], (3, 6)),
        ],
    )

    first = _FakeStagedWrite(2, 4)
    second = _FakeStagedWrite(2, 5)
    first.stage(1, 2, [9])
    second.stage(0, 3, [6, 7])
    buffer_writes._fused_apply(None, [first, second], None, None)
    assert first.gpu[1, 2].item() == 9
    assert second.gpu[0, 3:].tolist() == [6, 7]
    assert not first._staged_write_indices and not second._staged_write_indices


def _mamba_align_reference(*args, **kwargs):
    return mamba_align._preprocess(*args, kwargs["MAMBA_BLOCK_SIZE"])


def _mamba_align_inputs(case):
    num_reqs, block_size = case
    return ProbeCall(
        args=(
            torch.tensor([2, 0], dtype=torch.int64),
            torch.tensor([5, 3, 0], dtype=torch.int32),
            torch.tensor([0, 7, 0], dtype=torch.int32),
            torch.tensor([0, 3, 5, 5], dtype=torch.int32),
            torch.tensor([4, 2, 0], dtype=torch.int32),
            torch.tensor([-1, -1, -1], dtype=torch.int32),
            torch.tensor([0, 0, 0], dtype=torch.int32),
            num_reqs,
        ),
        kwargs={"BLOCK_SIZE": 2, "MAMBA_BLOCK_SIZE": block_size},
    )


def test_mamba_align_kernel_shim_contract_and_expected_state():
    launch = lambda *args, **kwargs: mamba_align.SHIM[(2,)](*args, **kwargs)
    run_contract_probe(launch, _mamba_align_reference, _mamba_align_inputs, [(2, 4)])

    inputs = _mamba_align_inputs((2, 4))
    launch(*inputs.args, **inputs.kwargs)
    (
        _,
        state_idx,
        _,
        _,
        accepted,
        src_col,
        src_off,
        _,
    ) = inputs.args
    assert state_idx.tolist() == [0, 3, 0]
    assert accepted.tolist() == [1, 2, 0]
    assert src_col.tolist() == [5, -1, 0]
    assert src_off.tolist() == [3, 0, 0]


def _mamba_num_accepted_reference(idx, sampled, accepted):
    mamba_num_accepted._scatter_num_accepted(idx, sampled, accepted, (3,))


def _mamba_num_accepted_inputs(case):
    idx, sampled = case
    return ProbeCall(
        args=(
            torch.tensor(idx, dtype=torch.int64),
            torch.tensor(sampled, dtype=torch.int32),
            torch.zeros(4, dtype=torch.int32),
        )
    )


def test_mamba_num_accepted_shim_contract_and_expected_values():
    shim = mamba_num_accepted._ScatterShim()
    launch = lambda *args: shim[(3,)](*args)
    run_contract_probe(
        launch,
        _mamba_num_accepted_reference,
        _mamba_num_accepted_inputs,
        [([-1, 2, 0], [0, 5, 3])],
    )

    inputs = _mamba_num_accepted_inputs(([-1, 2, 0], [0, 5, 3]))
    launch(*inputs.args)
    assert inputs.args[2].tolist() == [3, 0, 5, 0]

    bad = _mamba_num_accepted_inputs(([-1, 2, 0], [0, 5, 3]))
    try:
        shim[(2,)](*bad.args)
    except ValueError as exc:
        assert "grid" in str(exc)
    else:  # pragma: no cover - grid mismatch must fail loud
        raise AssertionError("grid mismatch must raise")


def _rope_inputs(case):
    del case
    num_dims = 2
    prefill_positions = torch.arange(20, dtype=torch.int32).reshape(4, 5)
    positions = torch.full((num_dims, 6), -9, dtype=torch.int64)
    state = SimpleNamespace(
        prefill_delta=SimpleNamespace(np=torch.tensor([7, -2], dtype=torch.int64)),
        prefill_positions=SimpleNamespace(gpu=prefill_positions),
        positions=positions,
        num_dims=num_dims,
    )
    return ProbeCall(
        args=(
            state,
            torch.tensor([0, 1, -1], dtype=torch.int64),
            torch.tensor([0, 2, 4, 4], dtype=torch.int64),
            torch.tensor([3, 2], dtype=torch.int64),
            torch.tensor([1, 2], dtype=torch.int64),
        )
    )


def _reference_prepare_positions(
    state, idx_mapping, query_start_loc, prefill_lens, num_computed_tokens
):
    mapping = idx_mapping.tolist()
    starts = query_start_loc.tolist()
    prefill_lens_list = prefill_lens.tolist()
    computed_list = num_computed_tokens.tolist()
    deltas = state.prefill_delta.np.tolist()
    for batch_idx, req in enumerate(mapping):
        if req < 0:
            continue
        start = starts[batch_idx]
        end = starts[batch_idx + 1]
        width = end - start
        if width <= 0:
            continue
        computed = computed_list[req]
        if computed < prefill_lens_list[req]:
            rows = state.prefill_positions.gpu[
                req * state.num_dims : (req + 1) * state.num_dims,
                computed : computed + width,
            ]
            state.positions[:, start:end] = rows.to(torch.int64)
        else:
            offsets = torch.arange(computed, computed + width, dtype=torch.int64)
            state.positions[:, start:end] = (offsets + deltas[req]).expand(
                state.num_dims, width
            )


def test_rope_positions_torch_contract():
    run_contract_probe(
        rope_positions.prepare_positions,
        _reference_prepare_positions,
        _rope_inputs,
        [None],
    )
    inputs = _rope_inputs(None)
    state = inputs.args[0]
    rope_positions.prepare_positions(*inputs.args)
    expected = torch.full((2, 6), -9, dtype=torch.int64)
    expected[:, 0:2] = inputs.args[0].prefill_positions.gpu[0:2, 1:3].to(torch.int64)
    expected[:, 2:4] = torch.tensor([[0, 1], [0, 1]], dtype=torch.int64)
    assert torch.equal(state.positions, expected)


def test_bad_words_torch_contract():
    from vllm_fl.dispatch.backends.vendor.evas.patches import bad_words

    logits = torch.zeros(1, 128)
    bad_words.apply_bad_words(
        logits,
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([[21, 99, 0, 0], [0, 0, 0, 0]], dtype=torch.int64),
        torch.tensor([[0, 2, 0], [0, 0, 0]], dtype=torch.int64),
        torch.tensor([1, 0], dtype=torch.int32),
        torch.tensor(
            [[10, 11, 12, 20, 21, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]],
            dtype=torch.int64,
        ),
        torch.tensor([3, 0], dtype=torch.int32),
        torch.tensor([5, 0], dtype=torch.int32),
        torch.tensor([10, 11, 12], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int32),
        2,
    )
    assert torch.isneginf(logits[0, 99])
    assert torch.isfinite(logits[0, 21]) and logits[0, 21].item() == 0.0


def test_logit_bias_torch_contract(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.evas.patches import logit_bias

    monkeypatch.setattr(logit_bias, "_ids", lambda tensor: tensor.to(torch.int64))
    logits = torch.zeros(2, 6)
    logit_bias.apply_logit_bias(
        logits,
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([0, 0], dtype=torch.int32),
        torch.tensor([1, 0], dtype=torch.int32),
        torch.tensor([[2, 0], [0, 0]], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([[0, 0], [3, 0]], dtype=torch.int32),
        torch.tensor([[0.0, 0.0], [2.0, 0.0]], dtype=torch.float32),
        torch.tensor([0, 3], dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([False, False], dtype=torch.bool),
        torch.tensor([[0, 0], [4, 0]], dtype=torch.int32),
    )
    assert torch.isneginf(logits[0, 0]) and torch.isneginf(logits[0, 5])
    assert logits[0, 2].item() == 0.0
    assert logits[1, 3].item() == 2.0
    assert torch.isneginf(logits[1, 4])


def test_logprob_torch_contracts():
    logits = torch.tensor([[1.0, 3.0, 2.0, 0.0], [0.5, -1.0, 2.5, 1.5]])
    ids = torch.tensor([[1, 3], [0, 2]], dtype=torch.int32)
    expected = torch.log_softmax(logits.float(), dim=-1).gather(-1, ids.to(torch.int64))
    assert torch.allclose(logprob.compute_token_logprobs(logits, ids), expected)

    token_ids = logprob.get_prompt_logprobs_token_ids(
        4,
        torch.tensor([0, 2, 4], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([0, 1], dtype=torch.int64),
        torch.tensor([[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]], dtype=torch.int64),
    )
    assert token_ids.tolist() == [11, 12, 22, 23]


def test_structured_output_torch_contract(monkeypatch):
    import vllm.v1.worker.gpu.structured_outputs as structured_mod

    monkeypatch.setattr(structured_mod, "_build_grammar_mapping", lambda *args: [0, 4])
    logits = torch.zeros(3, 4)
    input_batch = SimpleNamespace(
        req_ids=["a", "b"],
        cu_num_logits_np=[0, 2, 3],
        cu_num_logits=torch.tensor([0, 2, 3], dtype=torch.int64),
        num_draft_tokens_per_req=[0, 0],
    )
    worker = SimpleNamespace(num_bonus_tokens=0, mask_stride=4)
    structured_output._apply_grammar_bitmask_lpu(
        worker,
        logits,
        input_batch,
        ["a", "b"],
        np.array([[0b1010], [0b0101]], dtype=np.uint32),
    )
    assert torch.isneginf(logits[0, 0]) and torch.isneginf(logits[0, 2])
    assert logits[0, 1].item() == 0.0 and logits[0, 3].item() == 0.0
    assert torch.equal(logits[1], torch.zeros(4))
    assert torch.isneginf(logits[2, 1]) and torch.isneginf(logits[2, 3])
    assert logits[2, 0].item() == 0.0 and logits[2, 2].item() == 0.0


@pytest.mark.skipif(
    sys.version_info >= (3, 13), reason="sre_constants removed in Python 3.13"
)
def test_py310_re_compat_aliases_resolve_sre_symbols(monkeypatch):
    monkeypatch.setattr(sys, "version_info", (3, 10, 20))
    monkeypatch.delattr(re, "_constants", raising=False)
    monkeypatch.delattr(re, "_parser", raising=False)
    monkeypatch.delitem(sys.modules, "re._constants", raising=False)
    monkeypatch.delitem(sys.modules, "re._parser", raising=False)

    structured_output._ensure_re_compat_modules()

    import sre_constants
    import sre_parse

    _constants = re._constants
    _parser = re._parser

    assert _constants is sre_constants
    assert _parser is sre_parse
    assert _constants.MAXREPEAT == sre_constants.MAXREPEAT
    assert _parser.parse("a+b") is not None


@pytest.mark.skipif(sys.version_info < (3, 11), reason="guards the >=3.11 no-op path")
def test_py311_plus_re_compat_is_noop(monkeypatch):
    sentinel_c, sentinel_p = object(), object()
    monkeypatch.setattr(re, "_constants", sentinel_c, raising=False)
    monkeypatch.setattr(re, "_parser", sentinel_p, raising=False)
    monkeypatch.setattr(sys, "version_info", (3, 11, 0))

    structured_output._ensure_re_compat_modules()

    assert re._constants is sentinel_c
    assert re._parser is sentinel_p


def test_patch_structured_output_calls_re_compat(monkeypatch):
    calls = []
    monkeypatch.setattr(
        structured_output, "_ensure_re_compat_modules", lambda: calls.append(1)
    )
    monkeypatch.setattr(structured_output, "_PATCHED", True)
    structured_output.patch_structured_output()
    assert calls == [1]
