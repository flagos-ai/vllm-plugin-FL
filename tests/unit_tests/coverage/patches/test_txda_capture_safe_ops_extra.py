# Copyright (c) 2026 BAAI. All rights reserved.
"""CPU tests for the TXDA capture-safe operator rewrites.

``vllm_fl/dispatch/backends/vendor/txda/patches/capture_safe_ops.py``
installs capture-safe rewrites into FlagGems' aten Library on TXDA. The
module imports ``vllm.logger`` at module scope, so each test imports it
against fabricated ``vllm``/``vllm.logger`` entries (installed with
monkeypatch inside the fixture, zero teardown residue).

Everything runs on pure CPU torch with deterministic tensors:

* ``lt``/``le`` semantics: reversed-comparison form for tensor operands,
  ``full_like`` materialisation for scalars on integer tensors, the
  negated-``ge``/``gt`` NaN mask for scalars on floating tensors, and the
  ``*_out`` overloads writing into the caller's buffer;
* ``install_capture_safe_ops``: missing ``aten_lib`` downgrade, full
  registration, zero-registered downgrade that still installs the
  independent rewrites, and the ``_installed`` short-circuit;
* ``masked_fill`` (``where`` form) equivalence against ``torch.masked_fill``
  across dtypes, tensor/scalar/-inf fills and the ``_out``/in-place forms;
* ``pow(2) -> square`` routing with non-square exponents redispatched
  below the PrivateUse1 registration;
* the GDN ``split_ba``/qkv-gate patches, the on-device MoE meta counting
  sort, the M-RoPE ``where`` replacement and the ``new_zeros`` device fill.
"""

import importlib
import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

MODULE_NAME = "vllm_fl.dispatch.backends.vendor.txda.patches.capture_safe_ops"

_LT_LE_OPS = (
    "aten::lt.Tensor",
    "aten::lt.Scalar",
    "aten::le.Tensor",
    "aten::le.Scalar",
    "aten::lt.Tensor_out",
    "aten::lt.Scalar_out",
    "aten::le.Tensor_out",
    "aten::le.Scalar_out",
)

_MASKED_FILL_OPS = (
    "aten::masked_fill.Scalar",
    "aten::masked_fill.Tensor",
    "aten::masked_fill_.Scalar",
    "aten::masked_fill_.Tensor",
    "aten::masked_fill.Scalar_out",
    "aten::masked_fill.Tensor_out",
)

_POW_OPS = (
    "aten::pow.Tensor_Scalar",
    "aten::pow.Tensor_Tensor",
    "aten::pow_.Scalar",
    "aten::pow_.Tensor",
)


class _FakeAtenLib:
    """Recording stand-in for flag_gems' aten Library.

    ``impl`` either records the registration or raises for ops listed in
    ``fail_ops`` so the try/except downgrade branches can be exercised
    without touching the real torch dispatcher.
    """

    def __init__(self, fail_ops=()):
        self.calls = []
        self.fail_ops = set(fail_ops)

    def impl(self, op, fn, dispatch_key="PrivateUse1"):
        if op in self.fail_ops:
            raise RuntimeError(f"no overload: {op}")
        self.calls.append((op, fn, dispatch_key))

    def fn_for(self, op):
        for name, fn, _key in self.calls:
            if name == op:
                return fn
        raise KeyError(op)

    def ops(self):
        return [name for name, _fn, _key in self.calls]


class _FakeGdnAttention:
    """QwenGatedDeltaNetAttention-shaped class with an original split_ba."""

    _fl_txda_contig_ba = False

    def split_ba(self, ba):
        # Mirrors the upstream: chunk + head-range slice yields strided views.
        b, a = ba.chunk(2, -1)
        return b[:, : ba.shape[-1] // 4], a[:, : ba.shape[-1] // 4]


class _FakeQwen3NextAttention:
    """Qwen3NextAttention-shaped class with an original _project_qkv_gate."""

    _fl_txda_qkv_gate = False

    def _project_qkv_gate(self, qkv, positions):
        return "original"

    # Attribute knobs the patched path reads on self.
    use_fused_qk_norm_rope_gate = False
    attn_output_gate = True
    q_size = 8
    num_heads = 2
    head_dim = 4
    num_kv_heads = 1
    kv_size = 4

    def q_norm(self, t):
        return t

    def k_norm(self, t):
        return t

    def rotary_emb(self, positions, q, k):
        return q, k


class _FakeMRotaryEmbedding:
    """MRotaryEmbedding-shaped class with an original forward_native."""

    _fl_txda_idx = False

    def forward_native(self, positions, query, key=None, offsets=None):
        self.seen_positions = positions
        return "native"


# The installers rewrite methods and flags on the (module-level) fake
# classes; snapshot the pristine versions so every test starts clean.
_GDN_SPLIT_BA = _FakeGdnAttention.__dict__["split_ba"]
_QKV_PROJECT = _FakeQwen3NextAttention.__dict__["_project_qkv_gate"]
_MROPE_NATIVE = _FakeMRotaryEmbedding.__dict__["forward_native"]


@pytest.fixture(autouse=True)
def _reset_fake_attention_classes():
    """Restore the fake vLLM attention classes around every test."""
    _FakeGdnAttention.split_ba = _GDN_SPLIT_BA
    _FakeGdnAttention._fl_txda_contig_ba = False
    _FakeQwen3NextAttention._project_qkv_gate = _QKV_PROJECT
    _FakeQwen3NextAttention._fl_txda_qkv_gate = False
    _FakeMRotaryEmbedding.forward_native = _MROPE_NATIVE
    _FakeMRotaryEmbedding._fl_txda_idx = False
    yield
    _FakeGdnAttention.split_ba = _GDN_SPLIT_BA
    _FakeGdnAttention._fl_txda_contig_ba = False
    _FakeQwen3NextAttention._project_qkv_gate = _QKV_PROJECT
    _FakeQwen3NextAttention._fl_txda_qkv_gate = False
    _FakeMRotaryEmbedding.forward_native = _MROPE_NATIVE
    _FakeMRotaryEmbedding._fl_txda_idx = False


@pytest.fixture
def cso(monkeypatch):
    """Import capture_safe_ops against a fabricated ``vllm.logger``.

    The real module imports ``vllm.logger`` at module scope, which does not
    exist on this host. Fabricated ``vllm`` / ``vllm.logger`` entries are
    installed with monkeypatch (restored on teardown) and the module is
    imported fresh; the coverage conftest evicts the first-imported
    ``vllm_fl`` delta afterwards, so nothing leaks between tests.
    """
    vllm = ModuleType("vllm")
    vllm_logger = ModuleType("vllm.logger")
    vllm_logger.init_logger = lambda name: logging.getLogger(name)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.logger", vllm_logger)
    mod = importlib.import_module(MODULE_NAME)
    std_logger = logging.getLogger("caplog_capture_safe_ops")
    monkeypatch.setattr(std_logger, "propagate", True)
    monkeypatch.setattr(mod, "logger", std_logger)
    return mod


def _install_flag_gems(monkeypatch, aten_lib):
    """Fabricate ``flag_gems`` exposing the given aten Library."""
    flag_gems = ModuleType("flag_gems")
    flag_gems.aten_lib = aten_lib
    monkeypatch.setitem(sys.modules, "flag_gems", flag_gems)
    return flag_gems


def _install_flag_gems_without_lib(monkeypatch):
    flag_gems = ModuleType("flag_gems")
    monkeypatch.setitem(sys.modules, "flag_gems", flag_gems)
    return flag_gems


def _install_fused_moe_utils(monkeypatch, public_module):
    """Fabricate ``vllm_fl.ops.fused_moe.fused_moe_utils``.

    The real module imports vllm and is unavailable on a CPU-only host; the
    from-import resolves directly through sys.modules so the fabricated
    entry is enough.
    """
    utils = ModuleType("vllm_fl.ops.fused_moe.fused_moe_utils")
    utils._public_fused_moe_module = public_module
    monkeypatch.setitem(sys.modules, "vllm_fl.ops.fused_moe.fused_moe_utils", utils)
    return utils


@pytest.fixture
def installed(cso, monkeypatch):
    """Run a full install against a recording aten Library.

    Returns ``(module, aten_lib)``; every registered implementation can be
    retrieved from the recording library to test its behaviour directly.
    """
    aten_lib = _FakeAtenLib()
    _install_flag_gems(monkeypatch, aten_lib)
    _install_fused_moe_utils(monkeypatch, lambda: None)
    cso.install_capture_safe_ops()
    assert cso._installed is True
    return cso, aten_lib


# =============================================================================
# install_capture_safe_ops
# =============================================================================


class TestInstallCaptureSafeOps:
    def test_missing_aten_lib_warns_and_stays_uninstalled(
        self, cso, monkeypatch, caplog
    ):
        _install_flag_gems_without_lib(monkeypatch)
        caplog.set_level(logging.DEBUG)
        cso.install_capture_safe_ops()
        assert "FlagGems does not expose its aten Library" in caplog.text
        assert cso._installed is False

    def test_already_installed_short_circuits_before_flag_gems(self, cso, monkeypatch):
        monkeypatch.setattr(cso, "_installed", True)
        # flag_gems is deliberately absent: reaching ``import flag_gems``
        # would raise ModuleNotFoundError on this host.
        cso.install_capture_safe_ops()

    def test_full_install_registers_comparison_overloads(
        self, cso, monkeypatch, caplog
    ):
        aten_lib = _FakeAtenLib()
        _install_flag_gems(monkeypatch, aten_lib)
        _install_fused_moe_utils(monkeypatch, lambda: None)
        caplog.set_level(logging.DEBUG)

        cso.install_capture_safe_ops()

        assert aten_lib.ops()[:8] == list(_LT_LE_OPS)
        keys = {key for _op, _fn, key in aten_lib.calls}
        assert keys == {"PrivateUse1"}
        assert (
            "Installed capture-safe TXDA comparisons (lt->gt, le->ge; 8 ops)"
            in caplog.text
        )
        # The independent rewrites were installed too.
        assert _MASKED_FILL_OPS[-1] in aten_lib.ops()
        assert _POW_OPS[0] in aten_lib.ops()
        # Dependent installers whose modules are unavailable degrade quietly.
        assert "MoE meta patch skipped: public fused_experts_impl unavailable" in (
            caplog.text
        )
        assert cso._installed is True

    def test_zero_registered_warns_but_still_installs_the_rest(
        self, cso, monkeypatch, caplog
    ):
        aten_lib = _FakeAtenLib(fail_ops=_LT_LE_OPS)
        _install_flag_gems(monkeypatch, aten_lib)
        _install_fused_moe_utils(monkeypatch, lambda: None)
        caplog.set_level(logging.DEBUG)

        cso.install_capture_safe_ops()

        assert "Could not override aten lt/le on PrivateUse1" in caplog.text
        # Independent rewrites are still registered despite the failure.
        assert _MASKED_FILL_OPS[-1] in aten_lib.ops()
        assert _POW_OPS[0] in aten_lib.ops()
        assert cso._installed is True

    def test_partial_registration_logs_the_count(self, cso, monkeypatch, caplog):
        aten_lib = _FakeAtenLib(fail_ops=("aten::lt.Tensor",))
        _install_flag_gems(monkeypatch, aten_lib)
        _install_fused_moe_utils(monkeypatch, lambda: None)
        caplog.set_level(logging.DEBUG)

        cso.install_capture_safe_ops()

        assert "(lt->gt, le->ge; 7 ops)" in caplog.text
        assert "aten::lt.Tensor" not in aten_lib.ops()


# =============================================================================
# lt / le / lt_out / le_out semantics
# =============================================================================


class TestLtLeRewrites:
    @pytest.mark.parametrize("aten_ref", [torch.lt, torch.le])
    def test_tensor_operand_matches_reference(self, installed, aten_ref):
        _cso, aten_lib = installed
        op = "aten::lt.Tensor" if aten_ref is torch.lt else "aten::le.Tensor"
        fn = aten_lib.fn_for(op)
        a = torch.tensor([1.0, 5.0, 3.0, 2.0])
        b = torch.tensor([2.0, 2.0, 2.0, 5.0])
        assert torch.equal(fn(a, b), aten_ref(a, b))

    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
    @pytest.mark.parametrize("aten_ref", [torch.lt, torch.le])
    def test_scalar_on_integer_tensor_matches_reference(
        self, installed, aten_ref, dtype
    ):
        _cso, aten_lib = installed
        op = "aten::lt.Scalar" if aten_ref is torch.lt else "aten::le.Scalar"
        fn = aten_lib.fn_for(op)
        a = torch.tensor([1, 5, 3, 2], dtype=dtype)
        assert torch.equal(fn(a, 2), aten_ref(a, 2))
        assert torch.equal(fn(a, 4), aten_ref(a, 4))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("aten_ref", [torch.lt, torch.le])
    def test_scalar_on_floating_tensor_matches_reference_including_nan(
        self, installed, aten_ref, dtype
    ):
        _cso, aten_lib = installed
        op = "aten::lt.Scalar" if aten_ref is torch.lt else "aten::le.Scalar"
        fn = aten_lib.fn_for(op)
        a = torch.tensor([1.5, float("nan"), 3.5, 2.0], dtype=dtype)
        expected = aten_ref(a, 2.0)
        assert torch.equal(fn(a, 2.0), expected)
        # A NaN operand must answer False, never True.
        assert not fn(a, 2.0)[1].item()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_nan_alone_answers_false_for_both(self, installed, dtype):
        _cso, aten_lib = installed
        a = torch.tensor([float("nan")], dtype=dtype)
        assert aten_lib.fn_for("aten::lt.Scalar")(a, 2.0).tolist() == [False]
        assert aten_lib.fn_for("aten::le.Scalar")(a, 2.0).tolist() == [False]
        assert aten_lib.fn_for("aten::lt.Tensor")(a, torch.tensor([2.0])).tolist() == [
            False
        ]

    @pytest.mark.parametrize(
        "op",
        [
            "aten::lt.Tensor_out",
            "aten::lt.Scalar_out",
            "aten::le.Tensor_out",
            "aten::le.Scalar_out",
        ],
    )
    def test_out_overload_writes_caller_buffer(self, installed, op):
        _cso, aten_lib = installed
        fn = aten_lib.fn_for(op)
        a = torch.tensor([1.0, 5.0, 3.0])
        out = torch.empty(3, dtype=torch.bool)
        if "Tensor_out" in op:
            result = fn(a, torch.tensor([2.0, 2.0, 2.0]), out=out)
        else:
            result = fn(a, 2.0, out=out)
        assert result is out
        if op.startswith("aten::lt"):
            assert torch.equal(out, torch.lt(a, torch.tensor(2.0)))
        else:
            assert torch.equal(out, torch.le(a, torch.tensor(2.0)))


# =============================================================================
# _masked_fill_impl / _masked_fill_inplace_impl
# =============================================================================


class TestMaskedFillImpl:
    @pytest.mark.parametrize(
        "dtype", [torch.int64, torch.int32, torch.float32, torch.bfloat16]
    )
    @pytest.mark.parametrize("value", [0, 1.5])
    def test_matches_aten_across_dtypes(self, cso, dtype, value):
        torch.manual_seed(0)
        inp = torch.randn(4, 8).to(dtype)
        mask = torch.zeros(4, 1, dtype=torch.bool)
        mask[2:] = True
        result = cso._masked_fill_impl(mask, inp, value)
        assert torch.equal(result, torch.masked_fill(inp, mask, value))

    @pytest.mark.parametrize("value", [0, 1])
    def test_matches_aten_for_bool(self, cso, value):
        inp = torch.tensor([[True, False], [False, True]])
        mask = torch.tensor([[True], [False]])
        assert torch.equal(
            cso._masked_fill_impl(mask, inp, value),
            torch.masked_fill(inp, mask, value),
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_minus_inf_fill_is_exact(self, cso, dtype):
        # The earlier ``inp*(1-m) + m*value`` form produced NaN for a -inf
        # fill; the where form must keep the exact fill value.
        inp = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
        mask = torch.tensor([[True], [False]])
        result = cso._masked_fill_impl(mask, inp, float("-inf"))
        assert result[0, 0].item() == float("-inf")
        assert torch.equal(result, torch.masked_fill(inp, mask, float("-inf")))

    def test_tensor_value_is_cast_and_broadcast(self, cso):
        inp = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        mask = torch.tensor([[True], [False]])
        for value in (
            torch.tensor(9.0),
            torch.tensor([[9.0, 9.0], [9.0, 9.0]]),
            torch.tensor(9.0, dtype=torch.float64),
        ):
            result = cso._masked_fill_impl(mask, inp, value)
            expected = torch.where(
                mask.expand(inp.shape), value.to(inp.dtype).expand(inp.shape), inp
            )
            assert torch.equal(result, expected)

    def test_mask_false_keeps_nan_values(self, cso):
        inp = torch.tensor([float("nan"), 1.0, float("nan"), 2.0])
        mask = torch.tensor([False, True, False, True])
        result = cso._masked_fill_impl(mask, inp, 0.0)
        assert torch.isnan(result[0]) and torch.isnan(result[2])
        assert result[1].item() == 0.0 and result[3].item() == 0.0

    def test_inplace_default_target_is_input(self, cso):
        inp = torch.tensor([1.0, 2.0, 3.0])
        mask = torch.tensor([True, False, True])
        ret = cso._masked_fill_inplace_impl(mask, inp, 0.0)
        assert ret is inp
        assert torch.equal(inp, torch.tensor([0.0, 2.0, 0.0]))

    def test_inplace_explicit_out_leaves_input_alone(self, cso):
        inp = torch.tensor([1.0, 2.0, 3.0])
        out = torch.empty(3)
        mask = torch.tensor([True, False, True])
        ret = cso._masked_fill_inplace_impl(mask, inp, 7.0, out=out)
        assert ret is out
        assert torch.equal(out, torch.tensor([7.0, 2.0, 7.0]))
        assert torch.equal(inp, torch.tensor([1.0, 2.0, 3.0]))


# =============================================================================
# _install_masked_fill
# =============================================================================


class TestInstallMaskedFill:
    def test_registers_six_overloads_and_logs(self, cso, caplog):
        aten_lib = _FakeAtenLib()
        caplog.set_level(logging.DEBUG)
        cso._install_masked_fill(aten_lib)
        assert aten_lib.ops() == list(_MASKED_FILL_OPS)
        assert "masked_fill (where form; 6 ops)" in caplog.text

    def test_partial_failure_still_logs_the_count(self, cso, caplog):
        aten_lib = _FakeAtenLib(fail_ops=("aten::masked_fill.Scalar",))
        caplog.set_level(logging.DEBUG)
        cso._install_masked_fill(aten_lib)
        assert "aten::masked_fill.Scalar" not in aten_lib.ops()
        assert len(aten_lib.calls) == 5
        assert "masked_fill (where form; 5 ops)" in caplog.text

    def test_total_failure_is_silent(self, cso, caplog):
        aten_lib = _FakeAtenLib(fail_ops=_MASKED_FILL_OPS)
        caplog.set_level(logging.DEBUG)
        cso._install_masked_fill(aten_lib)
        assert aten_lib.calls == []
        assert "masked_fill" not in caplog.text

    def test_registered_functions_behave(self, cso):
        aten_lib = _FakeAtenLib()
        cso._install_masked_fill(aten_lib)

        inp = torch.tensor([1.0, 2.0, 3.0])
        mask = torch.tensor([True, False, True])
        result = aten_lib.fn_for("aten::masked_fill.Scalar")(inp, mask, 0.0)
        assert torch.equal(result, torch.masked_fill(inp, mask, 0.0))

        target = torch.tensor([1.0, 2.0, 3.0])
        ret = aten_lib.fn_for("aten::masked_fill_.Scalar")(target, mask, 0.0)
        assert ret is target
        assert torch.equal(target, torch.tensor([0.0, 2.0, 0.0]))

        out = torch.empty(3)
        src = torch.tensor([1.0, 2.0, 3.0])
        ret = aten_lib.fn_for("aten::masked_fill.Scalar_out")(src, mask, 9.0, out=out)
        assert ret is out
        assert torch.equal(out, torch.tensor([9.0, 2.0, 9.0]))
        assert torch.equal(src, torch.tensor([1.0, 2.0, 3.0]))


# =============================================================================
# _install_pow_square
# =============================================================================


class TestInstallPowSquare:
    def test_registers_four_overloads_and_logs(self, cso, caplog):
        aten_lib = _FakeAtenLib()
        caplog.set_level(logging.DEBUG)
        cso._install_pow_square(aten_lib)
        assert aten_lib.ops() == list(_POW_OPS)
        assert "pow(2) -> square (4 ops)" in caplog.text

    def test_squared_exponent_routes_to_square(self, cso):
        aten_lib = _FakeAtenLib()
        cso._install_pow_square(aten_lib)
        fn = aten_lib.fn_for("aten::pow.Tensor_Scalar")
        t = torch.tensor([2.0, 3.0, -4.0])
        assert torch.equal(fn(t, 2), torch.tensor([4.0, 9.0, 16.0]))
        assert torch.equal(fn(t, 2.0), torch.tensor([4.0, 9.0, 16.0]))
        assert torch.equal(fn(t, 2), torch.square(t))

    def test_other_exponents_redispatch_below_registration(self, cso):
        aten_lib = _FakeAtenLib()
        cso._install_pow_square(aten_lib)
        fn = aten_lib.fn_for("aten::pow.Tensor_Scalar")
        t = torch.tensor([2.0, 9.0])
        assert torch.equal(fn(t, 3), torch.tensor([8.0, 729.0]))
        assert torch.equal(fn(t, 0.5), torch.pow(t, 0.5))

    def test_boolean_exponent_is_not_a_square(self, cso):
        aten_lib = _FakeAtenLib()
        cso._install_pow_square(aten_lib)
        fn = aten_lib.fn_for("aten::pow.Tensor_Scalar")
        t = torch.tensor([2.0, 3.0])
        # bool is an int subclass but float(True) == 1.0, so this redispatches.
        assert torch.equal(fn(t, True), t)

    def test_inplace_squared_and_redispatched(self, cso):
        aten_lib = _FakeAtenLib()
        cso._install_pow_square(aten_lib)
        fn = aten_lib.fn_for("aten::pow_.Scalar")
        t = torch.tensor([2.0, 3.0])
        ret = fn(t, 2)
        assert ret is t
        assert torch.equal(t, torch.tensor([4.0, 9.0]))

        t2 = torch.tensor([2.0, 3.0])
        ret = fn(t2, 3)
        assert ret is t2
        assert torch.equal(t2, torch.tensor([8.0, 27.0]))

    def test_tensor_exponent_redispatched(self, cso):
        aten_lib = _FakeAtenLib()
        cso._install_pow_square(aten_lib)
        t = torch.tensor([2.0, 3.0])
        exp = torch.tensor([3.0, 2.0])
        fn = aten_lib.fn_for("aten::pow.Tensor_Tensor")
        assert torch.equal(fn(t, exp), t**exp)

        t2 = torch.tensor([2.0, 3.0])
        fn_inplace = aten_lib.fn_for("aten::pow_.Tensor")
        ret = fn_inplace(t2, exp)
        assert ret is t2
        assert torch.equal(t2, torch.tensor([8.0, 9.0]))

    def test_partial_and_total_failure(self, cso, caplog):
        caplog.set_level(logging.DEBUG)
        partial = _FakeAtenLib(fail_ops=("aten::pow_.Tensor",))
        cso._install_pow_square(partial)
        assert len(partial.calls) == 3
        assert "pow(2) -> square (3 ops)" in caplog.text

        caplog.clear()
        total = _FakeAtenLib(fail_ops=_POW_OPS)
        cso._install_pow_square(total)
        assert total.calls == []
        assert "pow(2)" not in caplog.text


# =============================================================================
# _install_gdn_split_ba
# =============================================================================


def _gdn_module(monkeypatch, cls):
    module = ModuleType("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")
    module.QwenGatedDeltaNetAttention = cls
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn",
        module,
    )
    return module


class TestInstallGdnSplitBa:
    def test_skipped_when_model_module_unavailable(self, cso, caplog):
        caplog.set_level(logging.DEBUG)
        cso._install_gdn_split_ba()
        assert "GDN split_ba patch skipped" in caplog.text

    def test_patch_makes_split_ba_output_contiguous(self, cso, monkeypatch):
        _gdn_module(monkeypatch, _FakeGdnAttention)
        cso._install_gdn_split_ba()
        assert _FakeGdnAttention._fl_txda_contig_ba is True

        ba = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        self = SimpleNamespace()
        b, a = _FakeGdnAttention.split_ba(self, ba)
        assert b.is_contiguous() and a.is_contiguous()
        # Values are unchanged: only the materialisation differs.
        assert torch.equal(b, ba[:, :2])
        assert torch.equal(a, ba[:, 4:6])

    def test_contiguous_slices_pass_through_untouched(self, cso, monkeypatch):
        _gdn_module(monkeypatch, _FakeGdnAttention)
        cso._install_gdn_split_ba()

        contiguous_b = torch.zeros(2, 2)
        contiguous_a = torch.ones(2, 2)

        class _PassThrough:
            def split_ba(self, ba):
                return contiguous_b, contiguous_a

        monkeypatch.setattr(
            _FakeGdnAttention, "split_ba", _PassThrough.split_ba, raising=False
        )
        _FakeGdnAttention._fl_txda_contig_ba = False
        cso._install_gdn_split_ba()
        b, a = _FakeGdnAttention.split_ba(SimpleNamespace(), torch.zeros(2, 4))
        assert b is contiguous_b and a is contiguous_a

    def test_scalar_zero_is_cached_across_calls(self, cso, monkeypatch):
        _gdn_module(monkeypatch, _FakeGdnAttention)
        cso._install_gdn_split_ba()

        zeros_calls = []

        def counting_zeros(*args, **kwargs):
            zeros_calls.append((args, kwargs))
            return _real_torch_zeros(*args, **kwargs)

        _real_torch_zeros = torch.zeros
        monkeypatch.setattr(torch, "zeros", counting_zeros)
        ba = torch.arange(32, dtype=torch.float32).reshape(4, 8)
        _FakeGdnAttention.split_ba(SimpleNamespace(), ba)
        first_count = len(zeros_calls)
        assert first_count >= 1
        _FakeGdnAttention.split_ba(SimpleNamespace(), ba)
        assert len(zeros_calls) == first_count

    def test_idempotent_when_flag_present(self, cso, monkeypatch):
        class _Flagged:
            _fl_txda_contig_ba = True

            def split_ba(self, ba):
                return ba, ba

        original = _Flagged.split_ba
        _gdn_module(monkeypatch, _Flagged)
        cso._install_gdn_split_ba()
        assert _Flagged.split_ba is original


# =============================================================================
# _install_moe_meta_ondevice
# =============================================================================


class TestInstallMoeMetaOnDevice:
    def test_skipped_when_public_module_unavailable(self, cso, monkeypatch, caplog):
        _install_fused_moe_utils(monkeypatch, lambda: None)
        caplog.set_level(logging.DEBUG)
        cso._install_moe_meta_ondevice()
        assert "MoE meta patch skipped: public fused_experts_impl unavailable" in (
            caplog.text
        )

    def test_installs_build_on_the_public_module(self, cso, monkeypatch, caplog):
        fused_moe = ModuleType("flaggems_vllm.fused_experts")
        fused_moe.__file__ = "/fake/fused_experts_impl.py"
        _install_fused_moe_utils(monkeypatch, lambda: fused_moe)
        caplog.set_level(logging.DEBUG)

        cso._install_moe_meta_ondevice()

        assert fused_moe._fl_txda_ondevice_meta is True
        assert callable(fused_moe._build_moe_compact_meta_from_topk)
        assert callable(fused_moe._fl_txda_set_num_experts)
        assert "reached installer (file=/fake/fused_experts_impl.py)" in caplog.text
        assert "Installed capture-safe TXDA MoE meta (on-device counting sort)" in (
            caplog.text
        )

    def test_idempotent_when_already_installed(self, cso, monkeypatch, caplog):
        fused_moe = ModuleType("flaggems_vllm.fused_experts")
        fused_moe.__file__ = "/fake/fused_experts_impl.py"
        sentinel = object()
        fused_moe._build_moe_compact_meta_from_topk = sentinel
        fused_moe._fl_txda_ondevice_meta = True
        _install_fused_moe_utils(monkeypatch, lambda: fused_moe)
        caplog.set_level(logging.DEBUG)

        cso._install_moe_meta_ondevice()

        assert fused_moe._build_moe_compact_meta_from_topk is sentinel
        assert "MoE meta patch: already installed" in caplog.text

    def test_install_failure_warns_and_returns(self, cso, monkeypatch, caplog):
        class _ReadOnlyFusedMoe:
            def __init__(self):
                object.__setattr__(self, "__file__", "/fake/fused_experts_impl.py")

            def __setattr__(self, name, value):
                raise AttributeError("read-only module")

        fused_moe = _ReadOnlyFusedMoe()
        _install_fused_moe_utils(monkeypatch, lambda: fused_moe)
        caplog.set_level(logging.DEBUG)

        cso._install_moe_meta_ondevice()

        assert "MoE meta patch install failed" in caplog.text


class TestMoeMetaBuild:
    """The on-device counting-sort meta builder itself."""

    @pytest.fixture
    def build(self, cso, monkeypatch):
        fused_moe = ModuleType("flaggems_vllm.fused_experts")
        fused_moe.__file__ = "/fake/fused_experts_impl.py"
        _install_fused_moe_utils(monkeypatch, lambda: fused_moe)
        cso._install_moe_meta_ondevice()
        return fused_moe._build_moe_compact_meta_from_topk, fused_moe

    def test_empty_topk_returns_none(self, build):
        _build, _fused_moe = build
        topk_ids = torch.zeros((0, 2), dtype=torch.int64)
        assert _build(topk_ids, torch.device("cpu")) is None

    def test_without_expert_count_uses_max_id(self, build):
        _build, _fused_moe = build
        meta = _build(torch.tensor([[0], [3]], dtype=torch.int64), torch.device("cpu"))
        assert meta is not None
        assert meta["n_mm"] == 4  # max expert id 3 + 1
        assert meta["n_post"] == 2
        assert meta["n_valid"] == 2
        assert torch.equal(
            meta["seg_experts"], torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        )
        assert torch.equal(meta["valid_ids"], torch.tensor([0, 1], dtype=torch.int64))
        assert torch.equal(
            meta["seg_starts"], torch.tensor([0, 1, 1, 1], dtype=torch.int32)
        )
        assert torch.equal(
            meta["seg_ends"], torch.tensor([1, 1, 1, 2], dtype=torch.int32)
        )

    def test_published_expert_count_drives_segments(self, build):
        _build, fused_moe = build
        fused_moe._fl_txda_set_num_experts(3)
        meta = _build(
            torch.tensor([[0, 2], [1, 0]], dtype=torch.int64), torch.device("cpu")
        )
        assert meta["n_mm"] == 3
        assert meta["n_post"] == 4
        assert meta["n_valid"] == 4
        assert meta["avg_rows_per_seg"] == pytest.approx(4 / 3)
        assert meta["meta_source"] == "txda_ondevice"
        # Rows grouped per expert: e0 -> rows 0,3; e1 -> row 2; e2 -> row 1.
        assert torch.equal(
            meta["valid_ids"], torch.tensor([0, 3, 2, 1], dtype=torch.int64)
        )
        assert torch.equal(
            meta["a_rows_flat"], torch.tensor([0, 3, 2, 1], dtype=torch.int64)
        )
        # top_k == 2: hidden row index is row / top_k via float divide + truncate.
        assert torch.equal(
            meta["a_rows_hidden"], torch.tensor([0, 1, 1, 0], dtype=torch.int64)
        )
        assert torch.equal(
            meta["seg_starts"], torch.tensor([0, 2, 3], dtype=torch.int32)
        )
        assert torch.equal(meta["seg_ends"], torch.tensor([2, 3, 4], dtype=torch.int32))
        assert torch.equal(
            meta["seg_experts"], torch.tensor([0, 1, 2], dtype=torch.int32)
        )

    def test_rows_are_sorted_by_expert_segment(self, build):
        _build, fused_moe = build
        fused_moe._fl_txda_set_num_experts(2)
        topk_ids = torch.tensor([[1, 0], [0, 1], [0, 0]], dtype=torch.int64)
        meta = _build(topk_ids, torch.device("cpu"))
        # expert 0 owns rows 1,2,4,5 (flat ids 1,2,4,5); expert 1 owns 0,3.
        assert torch.equal(meta["valid_ids"], torch.tensor([1, 2, 4, 5, 0, 3]))
        assert torch.equal(meta["seg_starts"], torch.tensor([0, 4], dtype=torch.int32))
        assert torch.equal(meta["seg_ends"], torch.tensor([4, 6], dtype=torch.int32))
        assert meta["a_rows_hidden"].tolist() == [0, 1, 2, 2, 0, 1]


# =============================================================================
# _install_gdn_qkv_gate
# =============================================================================


def _qwen3_next_module(monkeypatch, cls):
    sub = ModuleType("vllm.model_executor.models.qwen3_next")
    sub.Qwen3NextAttention = cls
    parent = ModuleType("vllm.model_executor.models")
    parent.qwen3_next = sub
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models", parent)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.qwen3_next", sub)
    return sub


class TestInstallGdnQkvGate:
    def test_skipped_when_model_module_unavailable(self, cso, caplog):
        caplog.set_level(logging.DEBUG)
        cso._install_gdn_qkv_gate()
        assert "GDN qkv gate patch skipped: qwen3_next unavailable" in caplog.text

    def test_skipped_when_attention_class_missing(self, cso, monkeypatch):
        sub = ModuleType("vllm.model_executor.models.qwen3_next")
        parent = ModuleType("vllm.model_executor.models")
        monkeypatch.setitem(sys.modules, "vllm.model_executor.models", parent)
        monkeypatch.setitem(sys.modules, "vllm.model_executor.models.qwen3_next", sub)
        cso._install_gdn_qkv_gate()  # no Qwen3NextAttention attribute: no-op

    def test_idempotent_when_flag_present(self, cso, monkeypatch):
        class _Flagged:
            _fl_txda_qkv_gate = True

        _qwen3_next_module(monkeypatch, _Flagged)
        cso._install_gdn_qkv_gate()
        assert "_project_qkv_gate" not in _Flagged.__dict__

    def test_passthrough_when_fused_qk_norm_rope(self, cso, monkeypatch):
        _qwen3_next_module(monkeypatch, _FakeQwen3NextAttention)
        cso._install_gdn_qkv_gate()
        attn = _FakeQwen3NextAttention()
        attn.use_fused_qk_norm_rope_gate = True
        assert attn._project_qkv_gate(torch.zeros(3, 24), torch.zeros(3)) == "original"

    def test_passthrough_when_not_gated(self, cso, monkeypatch):
        _qwen3_next_module(monkeypatch, _FakeQwen3NextAttention)
        cso._install_gdn_qkv_gate()
        attn = _FakeQwen3NextAttention()
        attn.attn_output_gate = False
        assert attn._project_qkv_gate(torch.zeros(3, 24), torch.zeros(3)) == "original"

    def test_gated_path_recombines_q_gate_kv(self, cso, monkeypatch):
        _qwen3_next_module(monkeypatch, _FakeQwen3NextAttention)
        cso._install_gdn_qkv_gate()
        attn = _FakeQwen3NextAttention()
        qkv = torch.arange(3 * 24, dtype=torch.float32).reshape(3, 24)
        positions = torch.arange(3)

        q, k, v, gate = attn._project_qkv_gate(qkv, positions)

        # Layout: [q_size | q_size | kv_size | kv_size] = [8 | 8 | 4 | 4]
        expected_q = torch.cat([qkv[:, 0:4], qkv[:, 8:12]], dim=1)
        expected_gate = torch.cat([qkv[:, 4:8], qkv[:, 12:16]], dim=1)
        assert torch.equal(q, expected_q)
        assert torch.equal(gate, expected_gate)
        assert torch.equal(k, qkv[:, 16:20])
        assert torch.equal(v, qkv[:, 20:24])
        # The whole point: the outputs are contiguous for capture.
        assert q.is_contiguous() and gate.is_contiguous()

    def test_gated_path_single_token_keeps_view(self, cso, monkeypatch):
        # With one token the narrowed q_gate is already contiguous (size-1
        # leading dim), so no materialisation is needed on that slice.
        _qwen3_next_module(monkeypatch, _FakeQwen3NextAttention)
        cso._install_gdn_qkv_gate()
        attn = _FakeQwen3NextAttention()
        qkv = torch.arange(24, dtype=torch.float32).reshape(1, 24)

        q, k, v, gate = attn._project_qkv_gate(qkv, torch.zeros(1))

        expected_q = torch.cat([qkv[:, 0:4], qkv[:, 8:12]], dim=1)
        expected_gate = torch.cat([qkv[:, 4:8], qkv[:, 12:16]], dim=1)
        assert torch.equal(q, expected_q)
        assert torch.equal(gate, expected_gate)
        assert torch.equal(k, qkv[:, 16:20])
        assert torch.equal(v, qkv[:, 20:24])


# =============================================================================
# _install_capture_safe_where
# =============================================================================


def _mrope_module(monkeypatch, cls=None):
    sub = ModuleType("vllm.model_executor.layers.rotary_embedding.mrope")
    if cls is not None:
        sub.MRotaryEmbedding = cls
    parent = ModuleType("vllm.model_executor.layers.rotary_embedding")
    parent.mrope = sub
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.rotary_embedding", parent
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.rotary_embedding.mrope", sub
    )
    return sub


class TestInstallCaptureSafeWhere:
    def test_skipped_when_mrope_module_unavailable(self, cso, caplog):
        caplog.set_level(logging.DEBUG)
        cso._install_capture_safe_where()
        assert "M-RoPE where patch skipped: mrope unavailable" in caplog.text

    def test_idempotent_when_flag_present(self, cso, monkeypatch):
        sub = _mrope_module(monkeypatch)
        sentinel = object()
        sub.apply_interleaved_rope = sentinel
        sub._fl_txda_interleave = True
        cso._install_capture_safe_where()
        assert sub.apply_interleaved_rope is sentinel

    @pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
    def test_interleave_matches_where_reference(self, cso, monkeypatch, dtype):
        sub = _mrope_module(monkeypatch)  # no MRotaryEmbedding class
        cso._install_capture_safe_where()
        assert not hasattr(sub, "MRotaryEmbedding")

        torch.manual_seed(1)
        x = torch.randn(3, 2, 12).to(dtype)
        section = (2, 1, 1)
        result = sub.apply_interleaved_rope(x, section)

        channels = torch.arange(12)
        is_height = (channels % 3 == 1) & (channels < section[1] * 3)
        is_width = (channels % 3 == 2) & (channels < section[2] * 3)
        expected = torch.where(is_height, x[1], x[0])
        expected = torch.where(is_width, x[2], expected)
        assert torch.equal(result, expected)

    def test_forward_native_materializes_strided_positions(self, cso, monkeypatch):
        _mrope_module(monkeypatch, _FakeMRotaryEmbedding)
        cso._install_capture_safe_where()

        inst = _FakeMRotaryEmbedding()
        positions = torch.arange(12).reshape(4, 3)[:, ::2]  # strided view
        assert not positions.is_contiguous()

        result = inst.forward_native(positions, torch.zeros(4, 2))

        assert result == "native"
        seen = inst.seen_positions
        assert seen is not positions
        assert seen.is_contiguous()
        assert torch.equal(seen, positions)

    def test_forward_native_1d_positions_pass_through(self, cso, monkeypatch):
        _mrope_module(monkeypatch, _FakeMRotaryEmbedding)
        cso._install_capture_safe_where()

        inst = _FakeMRotaryEmbedding()
        positions = torch.tensor([0, 3, 7])
        assert inst.forward_native(positions, torch.zeros(3, 2)) == "native"
        assert inst.seen_positions is positions

    def test_forward_native_contiguous_2d_positions_pass_through(
        self, cso, monkeypatch
    ):
        _mrope_module(monkeypatch, _FakeMRotaryEmbedding)
        cso._install_capture_safe_where()

        inst = _FakeMRotaryEmbedding()
        positions = torch.arange(8).reshape(4, 2)
        assert inst.forward_native(positions, torch.zeros(4, 2)) == "native"
        assert inst.seen_positions is positions

    def test_forward_native_not_rewrapped_when_flag_present(self, cso, monkeypatch):
        class _FlaggedRotary:
            _fl_txda_idx = True

            def forward_native(self, positions, query, key=None, offsets=None):
                return "flagged"

        sub = _mrope_module(monkeypatch, _FlaggedRotary)
        sentinel = _FlaggedRotary.forward_native
        cso._install_capture_safe_where()
        assert _FlaggedRotary.forward_native is sentinel
        # The interleave rewrite is still installed.
        assert callable(sub.apply_interleaved_rope)


# =============================================================================
# _install_new_zeros_device
# =============================================================================


def _new_zeros_module(monkeypatch):
    nz = ModuleType("flag_gems.ops.new_zeros")
    calls = []

    def _fill_device(t):
        calls.append(("device", t))

    def _original(t):
        calls.append(("original", t))

    nz._fill_device = _fill_device
    nz._fill_any = _original
    monkeypatch.setitem(sys.modules, "flag_gems.ops.new_zeros", nz)
    return nz, calls


class TestInstallNewZerosDevice:
    def test_skipped_when_module_unavailable(self, cso, caplog):
        caplog.set_level(logging.DEBUG)
        cso._install_new_zeros_device()
        assert "new_zeros device patch skipped: module unavailable" in caplog.text

    def test_idempotent_when_flag_present(self, cso, monkeypatch):
        nz, _calls = _new_zeros_module(monkeypatch)
        sentinel = nz._fill_any
        nz._fl_txda_device_fill = True
        cso._install_new_zeros_device()
        assert nz._fill_any is sentinel

    def test_cpu_pageable_zeroes_in_place(self, cso, monkeypatch):
        nz, calls = _new_zeros_module(monkeypatch)
        cso._install_new_zeros_device()
        t = torch.tensor([5.0, 6.0, 7.0])
        nz._fill_any(t)
        assert torch.equal(t, torch.zeros(3))
        assert calls == []

    def test_empty_and_meta_tensors_are_untouched(self, cso, monkeypatch):
        nz, calls = _new_zeros_module(monkeypatch)
        cso._install_new_zeros_device()
        nz._fill_any(torch.empty(0))
        nz._fill_any(torch.ones(3, device="meta"))
        assert calls == []

    @pytest.mark.parametrize(
        "device_type,pinned,expected",
        [
            ("cuda", False, "device"),
            ("txda", False, "device"),
            ("cpu", True, "device"),
            ("xpu", False, "original"),
        ],
    )
    def test_unavailable_devices_route_through_the_module(
        self, cso, monkeypatch, device_type, pinned, expected
    ):
        # Real cuda/txda/pinned tensors cannot exist on this host, so the
        # routing is exercised with duck-typed stand-ins.
        nz, calls = _new_zeros_module(monkeypatch)
        cso._install_new_zeros_device()
        fake = SimpleNamespace(
            device=SimpleNamespace(type=device_type),
            is_pinned=lambda: pinned,
            numel=lambda: 4,
        )
        nz._fill_any(fake)
        assert calls == [(expected, fake)]
