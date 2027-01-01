# Copyright (c) 2026 BAAI. All rights reserved.

"""Numerical contracts of the TXDA capture-safe operator rewrites."""

import os

import pytest
import torch

# Defense-in-depth alongside the conftest gating: skip the whole module when a
# CI job pins a non-TXDA platform (``tests/run.py`` exports FL_TEST_PLATFORM
# from --platform), even if the conftest hook is ever bypassed. An unset value
# means a direct pytest run on a TXDA host, so the tests still run.
_platform = os.environ.get("FL_TEST_PLATFORM")
if _platform and _platform != "txda":
    pytest.skip("TXDA-only contract test", allow_module_level=True)

from vllm_fl.dispatch.backends.vendor.txda.patches import capture_safe_ops


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32])
def test_masked_fill_matches_torch(dtype):
    values = torch.arange(24, dtype=dtype).reshape(4, 6)
    mask = torch.zeros(4, 1, dtype=torch.bool)
    mask[1] = True
    mask[3] = True

    got = capture_safe_ops._masked_fill_impl(mask, values, 7)

    torch.testing.assert_close(got, torch.masked_fill(values, mask, 7))
    assert got.dtype == dtype


def test_masked_fill_inplace_mutates_and_returns_the_same_tensor():
    values = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    mask = torch.tensor([[True, False, False, False]] * 3)

    out = capture_safe_ops._masked_fill_inplace_impl(mask, values, 0.0)

    assert out is values
    torch.testing.assert_close(
        values,
        torch.masked_fill(
            torch.arange(12, dtype=torch.float32).reshape(3, 4), mask, 0.0
        ),
    )


def test_masked_fill_handles_tensor_value():
    values = torch.ones(2, 3)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    mask[0, 0] = True

    got = capture_safe_ops._masked_fill_impl(mask, values, torch.tensor(5.0))

    torch.testing.assert_close(got, torch.masked_fill(values, mask, 5.0))


def test_masked_fill_uses_only_pointwise_ops(monkeypatch):
    """The rewrite must not call ``masked_fill`` again (that is the broken op).

    The implementation now uses ``torch.where``; either way, re-entering
    ``masked_fill`` would fall back to the CPU kernel and sync.
    """
    calls = []
    original = torch.masked_fill

    def guard(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "masked_fill", guard)
    values = torch.zeros(2, 2)
    mask = torch.ones(2, 2, dtype=torch.bool)

    capture_safe_ops._masked_fill_impl(mask, values, 1.0)

    assert calls == []


def test_masked_fill_materializes_broadcast_operands(monkeypatch):
    """Expanded mask/fill reach ``torch.where`` contiguous.

    FlagGems' ``where`` calls ``.contiguous()`` on non-contiguous inputs, which
    lowers to a strided copy and invalidates a TXDA capture stream.
    """
    seen = []
    original = torch.where

    def spy(condition, input=None, other=None):
        if isinstance(condition, torch.Tensor) and condition.dtype == torch.bool:
            seen.append(
                (
                    condition.is_contiguous(),
                    input is not None and input.is_contiguous(),
                )
            )
        if other is None:
            return original(condition)
        return original(condition, input, other)

    monkeypatch.setattr(torch, "where", spy)
    values = torch.zeros(2, 3)
    mask = torch.tensor([[True], [False]])
    fill = torch.tensor([[1.0], [2.0]])
    got = capture_safe_ops._masked_fill_impl(mask, values, fill)
    expected = values.clone()
    expected[0] = fill[0, 0]
    torch.testing.assert_close(got, expected)

    mask_full = torch.zeros(2, 1, dtype=torch.bool)
    mask_full[1] = True
    got = capture_safe_ops._masked_fill_impl(mask_full, values, 5.0)
    torch.testing.assert_close(got, torch.masked_fill(values, mask_full, 5.0))
    assert len(seen) == 2
    assert seen == [(True, True), (True, True)]


def _install_and_capture_comparisons(monkeypatch):
    """Register the lt/le overrides on a stub Library and return them.

    The real kernels are closures inside ``install_capture_safe_ops``; the
    stub records what would be registered with the PrivateUse1 key so the
    tests can exercise the exact callables.
    """
    captured = {}

    class _StubLib:
        def impl(self, op, fn, key):
            captured[op] = fn

    monkeypatch.setattr(capture_safe_ops, "_install_masked_fill", lambda lib: None)
    for name in (
        "_install_pow_square",
        "_install_gdn_split_ba",
        "_install_moe_meta_ondevice",
        "_install_gdn_qkv_gate",
        "_install_capture_safe_where",
        "_install_new_zeros_device",
    ):
        monkeypatch.setattr(capture_safe_ops, name, lambda *a, **k: None)
    monkeypatch.setattr(capture_safe_ops, "_installed", False)

    import flag_gems

    monkeypatch.setattr(flag_gems, "aten_lib", _StubLib(), raising=False)
    capture_safe_ops.install_capture_safe_ops()
    return captured


def test_comparison_rewrites_preserve_nan_semantics(monkeypatch):
    """NaN must compare False, as ``torch.lt``/``torch.le`` do."""
    ops = _install_and_capture_comparisons(monkeypatch)
    lt = ops["aten::lt.Scalar"]
    le = ops["aten::le.Scalar"]

    a = torch.tensor([float("nan"), -1.0, 0.0, 1.0])
    # The old ``~ge`` form returned True for NaN; the fix must not.
    assert torch.equal(lt(a, 0.0), torch.lt(a, 0.0))
    assert torch.equal(le(a, 0.0), torch.le(a, 0.0))

    # Same length as ``a``; a shorter tensor would not broadcast.
    b = torch.tensor([float("nan"), 1.0, 0.0, -1.0])
    assert torch.equal(ops["aten::lt.Tensor"](a, b), torch.lt(a, b))
    assert torch.equal(ops["aten::le.Tensor"](a, b), torch.le(a, b))


def test_comparison_rewrites_match_reference(monkeypatch):
    ops = _install_and_capture_comparisons(monkeypatch)
    x = torch.randn(32)
    y = torch.randn(32)
    assert torch.equal(ops["aten::lt.Tensor"](x, y), torch.lt(x, y))
    assert torch.equal(ops["aten::le.Tensor"](x, y), torch.le(x, y))
    assert torch.equal(ops["aten::lt.Scalar"](x, 0.5), torch.lt(x, 0.5))
    assert torch.equal(ops["aten::le.Scalar"](x, 0.5), torch.le(x, 0.5))


def test_comparison_out_overload_writes_the_caller_buffer(monkeypatch):
    ops = _install_and_capture_comparisons(monkeypatch)
    x = torch.tensor([1.0, -1.0])
    out = torch.empty(2, dtype=torch.bool)
    ret = ops["aten::lt.Scalar_out"](x, 0.0, out=out)
    assert ret is out
    assert out.tolist() == [False, True]


# --- Contracts fixed per review 4715513875 / 4715513878 / 4715513883 -------
# These exercise the module-level helpers on CPU; nothing touches a device.


def test_masked_fill_matches_reference_for_special_values():
    """`where`-based fill must equal `torch.masked_fill`, unlike `a*(1-m)+m*v`."""
    from vllm_fl.dispatch.backends.vendor.txda.patches import capture_safe_ops as c

    mask = torch.tensor([True, False])
    cases = [
        (torch.tensor([1.0, 2.0]), float("-inf")),
        (torch.tensor([float("nan"), 2.0]), 0.0),
        (torch.tensor([1.0, float("nan")]), float("inf")),
        (torch.tensor([1, 2], dtype=torch.int64), 5),
        (torch.tensor([1, 2], dtype=torch.int32), 7.0),
        (torch.tensor([True, False]), True),
    ]
    for inp, value in cases:
        got = c._masked_fill_impl(mask, inp, value)
        want = torch.masked_fill(inp, mask, value)
        assert got.dtype == want.dtype, (inp.dtype, got.dtype, want.dtype)
        # A NaN fill makes plain ``torch.equal`` False on matching tensors.
        assert torch.equal(got, want) or (
            torch.allclose(got.float(), want.float(), rtol=0, atol=0, equal_nan=True)
        ), (inp.tolist(), value, got.tolist(), want.tolist())


def test_masked_fill_inplace_returns_same_tensor():
    from vllm_fl.dispatch.backends.vendor.txda.patches import capture_safe_ops as c

    inp = torch.tensor([1.0, 2.0])
    out = c._masked_fill_inplace_impl(torch.tensor([False, True]), inp, 9.0)
    assert out is inp
    assert inp.tolist() == [1.0, 9.0]


def test_masked_fill_never_produces_nan_from_inf():
    """Regression for `0 * -inf == nan` in the old multiply-add form."""
    from vllm_fl.dispatch.backends.vendor.txda.patches import capture_safe_ops as c

    inp = torch.tensor([1.0, 2.0])
    got = c._masked_fill_impl(torch.tensor([True, False]), inp, float("-inf"))
    assert not torch.isnan(got).any()
    assert got.tolist() == [float("-inf"), 2.0]


# --- TXDA guard and partial-rotary M-RoPE forward_native rewrite -----------


@pytest.fixture
def mrope_module(monkeypatch):
    """Yield a clean, unpatched ``mrope`` module and restore it afterwards."""
    from vllm.model_executor.layers.rotary_embedding import mrope

    cls = mrope.MRotaryEmbedding
    had_interleave = hasattr(mrope, "_fl_txda_interleave")
    had_idx = hasattr(cls, "_fl_txda_idx")
    if had_interleave:
        monkeypatch.delattr(mrope, "_fl_txda_interleave")
    if had_idx:
        monkeypatch.delattr(cls, "_fl_txda_idx")
    yield mrope
    # The installer sets these flags; drop them if they did not exist before
    # so a later test (or another test file) still sees an unpatched module.
    if not had_interleave and hasattr(mrope, "_fl_txda_interleave"):
        delattr(mrope, "_fl_txda_interleave")
    if not had_idx and hasattr(cls, "_fl_txda_idx"):
        delattr(cls, "_fl_txda_idx")


def test_capture_safe_where_skips_non_txda_platforms(monkeypatch, mrope_module):
    """The M-RoPE rewrite must not leak onto other vendors' vLLM classes."""
    from vllm.platforms import current_platform

    original = mrope_module.MRotaryEmbedding.forward_native
    monkeypatch.setattr(current_platform, "device_type", "cuda")
    capture_safe_ops._install_capture_safe_where()
    assert mrope_module.MRotaryEmbedding.forward_native is original
    assert not getattr(mrope_module.MRotaryEmbedding, "_fl_txda_idx", False)


def _install_partial_rotary_patch(monkeypatch, mrope_module):
    """Install the rewrite on a clean module and return (patched, original)."""
    from vllm.platforms import current_platform

    original = mrope_module.MRotaryEmbedding.forward_native
    monkeypatch.setattr(current_platform, "device_type", "txda")
    capture_safe_ops._install_capture_safe_where()
    patched = mrope_module.MRotaryEmbedding.forward_native
    assert patched is not original
    # Keep ``original`` usable as the reference implementation.
    monkeypatch.setattr(mrope_module.MRotaryEmbedding, "forward_native", original)
    return patched, original


@pytest.mark.parametrize("interleaved", [True, False])
def test_partial_rotary_mrope_matches_upstream(monkeypatch, mrope_module, interleaved):
    """The partial-rotary rewrite must be numerically identical to upstream."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationConfig, CompilationMode

    patched, original = _install_partial_rotary_patch(monkeypatch, mrope_module)
    cfg = VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE))
    with set_current_vllm_config(cfg):
        emb = mrope_module.MRotaryEmbedding(
            head_size=256,
            rotary_dim=64,
            max_position_embeddings=64,
            base=1e7,
            is_neox_style=True,
            dtype=torch.float32,
            mrope_section=[11, 11, 10],
            mrope_interleaved=interleaved,
        )
    pos_1d = torch.arange(4, dtype=torch.int64)
    pos_2d = torch.stack([torch.arange(4), torch.arange(4) + 10, torch.arange(4) + 20])
    q = torch.randn(4, 4 * 256, dtype=torch.float32)
    k = torch.randn(4, 2 * 256, dtype=torch.float32)
    for positions in (pos_1d, pos_2d):
        got = patched(emb, positions, q, k)
        want = original(emb, positions, q, k)
        torch.testing.assert_close(got[0], want[0], rtol=0, atol=0)
        torch.testing.assert_close(got[1], want[1], rtol=0, atol=0)


def test_partial_rotary_mrope_falls_back_for_full_rotary_and_offsets(
    monkeypatch, mrope_module
):
    """Rotary that does not need the pass-through materialisation falls back."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationConfig, CompilationMode

    patched, original = _install_partial_rotary_patch(monkeypatch, mrope_module)
    cfg = VllmConfig(compilation_config=CompilationConfig(mode=CompilationMode.NONE))
    pos = torch.arange(4, dtype=torch.int64)
    q = torch.randn(4, 4 * 256, dtype=torch.float32)
    k = torch.randn(4, 2 * 256, dtype=torch.float32)
    with set_current_vllm_config(cfg):
        full = mrope_module.MRotaryEmbedding(
            head_size=256,
            rotary_dim=256,
            max_position_embeddings=64,
            base=1e7,
            is_neox_style=True,
            dtype=torch.float32,
            mrope_section=[43, 43, 42],
            mrope_interleaved=True,
        )
        partial = mrope_module.MRotaryEmbedding(
            head_size=256,
            rotary_dim=64,
            max_position_embeddings=64,
            base=1e7,
            is_neox_style=True,
            dtype=torch.float32,
            mrope_section=[11, 11, 10],
            mrope_interleaved=True,
        )
    for emb, kwargs in (
        (full, {}),
        (partial, {"offsets": torch.zeros(4, dtype=torch.int64)}),
    ):
        got = patched(emb, pos, q, k, **kwargs)
        want = original(emb, pos, q, k, **kwargs)
        torch.testing.assert_close(got[0], want[0], rtol=0, atol=0)
        torch.testing.assert_close(got[1], want[1], rtol=0, atol=0)
