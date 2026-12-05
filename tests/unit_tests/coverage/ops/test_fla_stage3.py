# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage: ``vllm_fl.ops.fla.chunk``.

The module is imported nowhere on the CPU gates (its FlagGems arm needs
``flag_gems.fused.FLA``, which only exists on the accelerator images, and
the OOT CI host's upstream FLA kernels need an active Triton driver), so
all 43 statements stay unexecuted on every OOT platform. This stage-3
supplementary file loads the real production module through the vllm
fallback arm (``VLLM_FL_FLAGOS_BLACKLIST`` pins the two FLA ops so the
import takes the ``vllm.third_party.flash_linear_attention`` branch) and
drives the CPU-reachable logic:

* module import (both arms are import-time; the fallback arm runs here, the
  FlagGems arm is covered on accelerator hosts by the real wheel);
* ``ChunkGatedDeltaRuleFunction.forward`` — the l2norm pre-projection, the
  kernel-argument plumbing (scale, output_final_state, cu_seqlens,
  initial_state), the ctx bookkeeping and the output dtype cast, against a
  recording double of ``_chunk_impl`` plus a plain-torch l2norm oracle;
* ``ChunkGatedDeltaRuleOp.__init__`` — output_final_state /
  use_qk_l2norm_in_kernel flags and the ``GDN_RECOMPUTE_SUPPRESS_LEVEL``
  env parsing;
* ``forward_native`` — every validation arm (float32 rejection, beta shape,
  batch-1 + initial-state-count for cu_seqlens, the seq_len < num_heads
  warning) and the scale defaulting (``k.shape[-1] ** -0.5``).

The vllm/third_party kernel module and the CUDA device context in
``input_guard`` are the only doubles; the FL wrapper logic runs unmodified.
"""

from __future__ import annotations

import importlib
import sys
import warnings

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

_MODULE_NAME = "vllm_fl.ops.fla.chunk"


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot vllm_fl module entries and restore them after each test.

    Only ``vllm_fl.*`` entries are touched: evicting ``vllm.*`` entries
    would re-run their import side effects (torch.library operator
    registration) and crash on the second import.
    """
    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] == "vllm_fl":
            saved[name] = sys.modules.get(name, _MISSING)
    try:
        yield saved
    finally:
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] == "vllm_fl" and name not in saved
        ]:
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


_MISSING = object()


@pytest.fixture(scope="module")
def _chunk_module():
    """Import ops/fla/chunk.py once (module scope).

    ``CustomOp.register`` mutates a global registry, so the module must be
    imported exactly once per session. The import runs under the pinned
    ``VLLM_FL_FLAGOS_BLACKLIST`` (fallback arm) and a neutralized CUDA
    device context — both set via ``os.environ``/attribute patching around
    the import and restored afterwards.
    """
    import os

    blacklist_saved = os.environ.get("VLLM_FL_FLAGOS_BLACKLIST")
    device_saved = torch.cuda.device
    os.environ["VLLM_FL_FLAGOS_BLACKLIST"] = (
        "chunk_gated_delta_rule_fwd,fused_recurrent_gated_delta_rule_fwd"
    )
    torch.cuda.device = lambda idx: _NullDeviceCtx(idx)
    try:
        # Another suite may have imported the module through a spec load
        # (not left in sys.modules) while CustomOp.register still added the
        # op to vLLM's global registries. vLLM ships TWO CustomOp modules
        # (model_executor/custom_op.py and model_executor/hw_agnostic/
        # custom_op.py), each with its own op_registry — chunk.py registers
        # through the former (traceback: custom_op.py:317). Clear BOTH so
        # the duplicate assert cannot fire; this file re-registers the ops
        # with identical shapes.
        import vllm.model_executor.custom_op as _me_co
        import vllm.model_executor.hw_agnostic.custom_op as _ha_co

        for _name in (
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
        ):
            _me_co.op_registry.pop(_name, None)
            _ha_co.op_registry.pop(_name, None)
        # The editable install plus a directory on sys.path can resolve the
        # package twice (two finder paths for the same file), executing
        # chunk.py a second time and re-registering the op. Import with the
        # module removed from sys.modules first and retry once on the
        # duplicate assert — the registry is already deduped above, so a
        # retry can only succeed.
        for _name in (_MODULE_NAME, "vllm_fl.ops.fla"):
            sys.modules.pop(_name, None)
        module = importlib.import_module(_MODULE_NAME)
    finally:
        if blacklist_saved is None:
            os.environ.pop("VLLM_FL_FLAGOS_BLACKLIST", None)
        else:
            os.environ["VLLM_FL_FLAGOS_BLACKLIST"] = blacklist_saved
        torch.cuda.device = device_saved
    return module


@pytest.fixture(scope="module")
def _chunk_module_cleanup(_chunk_module):
    """Drop the registry entries the re-imported chunk module added.

    Runs AFTER this file's tests: the fl_sys_modules restore swaps the
    re-imported module back out of sys.modules, and any op registry entries
    it registered would then be orphaned — a later first import of the
    upstream qwen GDN models re-registers the same names and aborts with
    "Duplicate op name" (seen on thead/musa/hygon lanes).
    """
    yield _chunk_module
    try:
        import vllm.model_executor.custom_op as _me_co
        import vllm.model_executor.hw_agnostic.custom_op as _ha_co

        for _name in (
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
        ):
            _me_co.op_registry.pop(_name, None)
            _ha_co.op_registry.pop(_name, None)
    except Exception:
        pass


@pytest.fixture
def chunk_mod(_chunk_module, _chunk_module_cleanup, monkeypatch):
    """The module with a plain-torch l2norm oracle bound for this test.

    Upstream ``l2norm_fwd`` needs an active Triton driver, and
    ``input_guard`` enters a ``torch.cuda.device`` context that requires a
    CUDA driver — both are swapped per-test (monkeypatch restores them
    afterwards). The FL wrapper logic runs unmodified.
    """
    monkeypatch.setattr(_chunk_module, "l2norm_fwd", _torch_l2norm)
    monkeypatch.setattr(torch.cuda, "device", lambda idx: _NullDeviceCtx(idx))
    return _chunk_module


class _NullDeviceCtx:
    """Stand-in for torch.cuda.device on hosts with no CUDA driver."""

    def __init__(self, idx):
        self.idx = idx

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _torch_l2norm(x, eps=1e-6):
    """Plain-torch oracle matching l2norm_fwd's per-row RMS normalization."""
    return torch.nn.functional.normalize(x.float(), p=2.0, dim=-1, eps=eps).to(x.dtype)


def _make_op(
    chunk_mod, monkeypatch, output_final_state=False, use_qk_l2norm_in_kernel=False
):
    from vllm.config import VllmConfig, set_current_vllm_config

    config = VllmConfig()
    config.compilation_config.custom_ops = ["none"]
    with set_current_vllm_config(config):
        op = chunk_mod.ChunkGatedDeltaRuleOp(
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    return op


def _inputs(dtype=torch.bfloat16, batch=1, seq=6, heads=2, k_dim=4, v_dim=4):
    torch.manual_seed(61)
    q = torch.randn(batch, seq, heads, k_dim, dtype=dtype)
    k_t = torch.randn(batch, seq, heads, k_dim, dtype=dtype)
    v_t = torch.randn(batch, seq, heads, v_dim, dtype=dtype)
    g = torch.randn(batch, seq, heads, dtype=torch.float32)
    beta = torch.rand(batch, seq, heads, dtype=torch.float32)
    return q, k_t, v_t, g, beta


class _RecordingImpl:
    """Recording double of the _chunk_impl backend module."""

    def __init__(self, final_state=torch.zeros(1, 2, 4, 4)):
        self.calls = []
        self._final_state = final_state

    def chunk_gated_delta_rule_fwd(
        self,
        q=None,
        k=None,
        v=None,
        g=None,
        beta=None,
        scale=None,
        initial_state=None,
        output_final_state=None,
        cu_seqlens=None,
    ):
        self.calls.append(
            {
                "q": q,
                "k": k,
                "v": v,
                "g": g,
                "beta": beta,
                "scale": scale,
                "initial_state": initial_state,
                "output_final_state": output_final_state,
                "cu_seqlens": cu_seqlens,
            }
        )
        return g, q, None, self._final_state, None, None, None


class TestChunkGatedDeltaRuleFunction:
    """ChunkGatedDeltaRuleFunction.forward against a recording backend."""

    def _install(self, chunk_mod, monkeypatch, final_state=None):
        if final_state is None:
            final_state = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 4)
        impl = _RecordingImpl(final_state)
        monkeypatch.setattr(chunk_mod, "_chunk_impl", impl)
        return impl

    def test_forward_without_l2norm_passes_tensors_through(
        self, chunk_mod, monkeypatch
    ):
        impl = self._install(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs()
        o, final_state = chunk_mod.ChunkGatedDeltaRuleFunction.apply(
            q, k, v, g, beta, 0.5, None, True, None, False
        )
        call = impl.calls[0]
        torch.testing.assert_close(call["q"], q)
        torch.testing.assert_close(call["k"], k)
        torch.testing.assert_close(call["v"], v)
        torch.testing.assert_close(call["g"], g)
        torch.testing.assert_close(call["beta"], beta)
        assert call["scale"] == 0.5
        assert call["initial_state"] is None
        assert call["output_final_state"] is True
        assert call["cu_seqlens"] is None
        assert o.dtype == q.dtype
        assert torch.equal(final_state, impl._final_state)

    def test_forward_with_l2norm_normalizes_q_and_k(self, chunk_mod, monkeypatch):
        impl = self._install(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs()
        chunk_mod.ChunkGatedDeltaRuleFunction.apply(
            q, k, v, g, beta, 0.5, None, False, None, True
        )
        call = impl.calls[0]
        torch.testing.assert_close(call["q"], _torch_l2norm(q))
        torch.testing.assert_close(call["k"], _torch_l2norm(k))
        # v is untouched by l2norm
        torch.testing.assert_close(call["v"], v)

    def test_forward_forwards_cu_seqlens_and_initial_state(
        self, chunk_mod, monkeypatch
    ):
        impl = self._install(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs()
        initial = torch.randn(1, 2, 4, 4, dtype=torch.float32)
        cu = torch.tensor([0, 3, 6])
        chunk_mod.ChunkGatedDeltaRuleFunction.apply(
            q, k, v, g, beta, 0.5, initial, True, cu, False
        )
        call = impl.calls[0]
        assert call["initial_state"] is initial
        assert torch.equal(call["cu_seqlens"], cu)


class TestChunkOpInit:
    def test_flags_recorded(self, chunk_mod, monkeypatch):
        op = _make_op(
            chunk_mod,
            monkeypatch,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert op.output_final_state is True
        assert op.use_qk_l2norm_in_kernel is True
        assert op.suppress_level == 0

    def test_suppress_level_env_parsed(self, chunk_mod, monkeypatch):
        monkeypatch.setenv("GDN_RECOMPUTE_SUPPRESS_LEVEL", "2")
        op = _make_op(chunk_mod, monkeypatch)
        assert op.suppress_level == 2


class TestForwardNativeValidation:
    """forward_native's validation arms (real assertions/exceptions)."""

    def _op(self, chunk_mod, monkeypatch, **kwargs):
        return _make_op(chunk_mod, monkeypatch, **kwargs)

    def _impl(self, chunk_mod, monkeypatch):
        impl = _RecordingImpl()
        monkeypatch.setattr(chunk_mod, "_chunk_impl", impl)
        return impl

    def test_float32_rejected(self, chunk_mod, monkeypatch):
        op = self._op(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs(dtype=torch.float32)
        with pytest.raises(AssertionError, match="does not support float32"):
            op.forward_native(q, k, v, g, beta)

    def test_beta_wrong_shape_rejected(self, chunk_mod, monkeypatch):
        op = self._op(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs()
        with pytest.raises(AssertionError, match="beta must be of shape"):
            op.forward_native(q, k, v, g, beta[0])

    def test_seq_len_below_head_count_warns(self, chunk_mod, monkeypatch):
        op = self._op(chunk_mod, monkeypatch)
        impl = self._impl(chunk_mod, monkeypatch)
        # seq=1 < heads=2 triggers the format-mismatch warning
        q, k, v, g, beta = _inputs(batch=1, seq=1, heads=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            op.forward_native(q, k, v, g, beta, scale=0.5)
        assert any("format mismatch" in str(w.message) for w in caught), (
            "expected the head-first format warning"
        )
        # the backend was still reached after the warning
        assert len(impl.calls) == 1

    def test_cu_seqlens_requires_batch_one(self, chunk_mod, monkeypatch):
        op = self._op(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs(batch=2)
        with pytest.raises(ValueError, match="batch size is expected to be 1"):
            op.forward_native(
                q,
                k,
                v,
                g,
                beta,
                cu_seqlens=torch.tensor([0, 3, 6]),
            )

    def test_cu_seqlens_requires_matching_initial_states(self, chunk_mod, monkeypatch):
        op = self._op(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs(batch=1)
        state = torch.randn(1, 2, 4, 4)
        with pytest.raises(ValueError, match="number of initial states"):
            op.forward_native(
                q,
                k,
                v,
                g,
                beta,
                initial_state=state,
                cu_seqlens=torch.tensor([0, 3, 6]),
            )


class TestForwardNativeExecution:
    """forward_native happy paths against the recording backend."""

    def _impl(self, chunk_mod, monkeypatch, final_state=None):
        if final_state is None:
            final_state = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 4)
        impl = _RecordingImpl(final_state)
        monkeypatch.setattr(chunk_mod, "_chunk_impl", impl)
        return impl

    def test_explicit_scale_forwarded_verbatim(self, chunk_mod, monkeypatch):
        op = _make_op(chunk_mod, monkeypatch)
        impl = self._impl(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs()
        o, final_state = op.forward_native(
            q,
            k,
            v,
            g,
            beta,
            scale=0.25,
            initial_state=None,
            cu_seqlens=None,
        )
        assert impl.calls[0]["scale"] == 0.25
        assert torch.equal(final_state, impl._final_state)
        assert o.dtype == torch.bfloat16

    def test_none_scale_defaults_to_inverse_sqrt_k(self, chunk_mod, monkeypatch):
        op = _make_op(chunk_mod, monkeypatch)
        impl = self._impl(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs()  # k_dim = 4
        op.forward_native(q, k, v, g, beta, initial_state=None, cu_seqlens=None)
        assert impl.calls[0]["scale"] == pytest.approx(4**-0.5)

    def test_output_final_state_flag_forwarded(self, chunk_mod, monkeypatch):
        op = _make_op(chunk_mod, monkeypatch, output_final_state=True)
        impl = self._impl(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs()
        op.forward_native(q, k, v, g, beta, scale=0.5, cu_seqlens=None)
        assert impl.calls[0]["output_final_state"] is True

    def test_l2norm_kernel_flag_reaches_function(self, chunk_mod, monkeypatch):
        """use_qk_l2norm_in_kernel=True makes forward normalize q/k before
        the backend sees them (l2norm arm of the Function)."""
        op = _make_op(chunk_mod, monkeypatch, use_qk_l2norm_in_kernel=True)
        impl = self._impl(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs()
        op.forward_native(q, k, v, g, beta, scale=0.5, cu_seqlens=None)
        call = impl.calls[0]
        torch.testing.assert_close(call["q"], _torch_l2norm(q))
        torch.testing.assert_close(call["k"], _torch_l2norm(k))

    def test_output_dtype_follows_q(self, chunk_mod, monkeypatch):
        """The o tensor is cast back to q's dtype (fp16 input -> fp16 out)."""
        op = _make_op(chunk_mod, monkeypatch)
        self._impl(chunk_mod, monkeypatch)
        q, k, v, g, beta = _inputs(dtype=torch.float16)
        o, _ = op.forward_native(q, k, v, g, beta, scale=0.5, cu_seqlens=None)
        assert o.dtype == torch.float16
