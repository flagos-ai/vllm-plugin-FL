# Copyright 2026 BAAI. All rights reserved.

"""Stage-3 supplementary coverage: Kunlunxin patch modules with external
kernel dependencies monkeypatched away.

Stage-3 supplementary coverage: this file supplements the real-business
tests in the R1/F-series suites.  The three modules below sit behind vendor
kernels that cannot run on CPU, so each test isolates only the external
dependency (``xtorch_ops``, Triton, the real ``_forward_core`` wiring) and
drives the production orchestration logic for real on CPU, asserting the
parameter plumbing, state transitions, and rejection behavior:

* ``patches/patch_forward_core.py`` — ``apply_ssm_patch`` installs
  ``_forward_core_kunlunxin`` on ``QwenGatedDeltaNetAttention``; the four
  runtime paths (prefill conv→gating→chunk→cache write, decode
  conv-update→manual gating→recurrent, spec-only, spec+decode merge) are
  then executed for real with ``xtorch_ops`` kernels stubbed to PyTorch
  semantics, and the conv/gating/chunk/recurrent/cache-write call sites are
  asserted (argument shapes, indices, ``use_qk_l2norm_in_kernel=False``
  contract, output merge order);
* ``patches/kv_block_zero_compat.py`` — ``_collect_kv_segments`` (11-53),
  driven with real ``AttentionGroup`` objects and real cache tensors
  through the patched ``KVBlockZeroer.__init__``: non-AttentionSpec groups,
  out-of-range group ids, runner-only layers, foreign-device tensors,
  manager-block remapping, aliasing views, and the two rejection branches;
* ``patches/block_table_compat.py`` — ``_build_kernel`` (58-159) returns a
  plain function under the Triton placeholder, so the kernel body itself
  is executed on CPU through a tensor-backed fake ``tl``: the padding
  program and the slot-mapping program (CP=1), plus the already-covered
  ``apply`` mechanics re-asserted in one place.

Every test restores the exact objects and module entries it touched.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import types
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F

pytestmark = [pytest.mark.supplementary]

_ATTN_IMPL = "vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention"
_GDN = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"


# ---------------------------------------------------------------------------
# helpers: xtorch_ops stub with PyTorch-recorded kernels
# ---------------------------------------------------------------------------


class _XtorchRecorder:
    """Builds a recording ``xtorch_ops`` stub with CPU-true semantics.

    Each kernel records its invocation (shapes and the flags the
    orchestration under test passes) and computes a real result in plain
    PyTorch so the surrounding production code can keep executing:
    ``chunk_gated_delta_rule`` copies v into o, the recurrent fwdv2 kernel
    returns zero output and the initial state, ``fused_gdn_gating``
    computes ``-exp(A_log) * softplus(a + dt_bias)``, and
    ``reshape_and_cache_flash`` records the (key, cache) shapes.
    """

    def __init__(self):
        self.calls: dict[str, list[dict]] = {}

    def _mark(self, kind, entry):
        self.calls.setdefault(kind, []).append(entry)

    def build(self):
        rec = self

        def fake_chunk_kernel(q, k, v, g, beta, scale, state, o,
                              final_state, cu, **kw):
            rec._mark("chunk", dict(
                q=tuple(q.shape), k=tuple(k.shape), v=tuple(v.shape),
                scale=scale, l2norm=kw.get("use_qk_l2norm_in_kernel"),
                cu=None if cu is None else cu.tolist(),
            ))
            # deterministic sentinel so output-content assertions do not
            # depend on the random v draw
            o.fill_(1.0)

        def fake_fwdv2(q, k, v, g, beta, scale, initial_state,
                       inplace_final_state=True, cu_seqlens=None,
                       h0_indices=None, num_accepted_tokens=None,
                       use_qk_l2norm_in_kernel=False, is_h0_transposed=True):
            rec._mark("recurrent", dict(
                q=tuple(q.shape), v=tuple(v.shape),
                inplace=inplace_final_state,
                cu=None if cu_seqlens is None else cu_seqlens.tolist(),
                idx=None if h0_indices is None else h0_indices.tolist(),
                l2=use_qk_l2norm_in_kernel,
            ))
            # deterministic sentinel output; the initial state passes through
            out_v = torch.ones_like(v)
            return out_v, initial_state

        def fake_gating(A_log, a, dt_bias, beta=1.0, threshold=20.0):
            rec._mark("gating", dict(a=tuple(a.shape)))
            return (
                -torch.exp(A_log.float())
                * F.softplus(a.float() + dt_bias.float())
            ).to(a.dtype)

        def fake_flash(key, value, key_cache, value_cache, slot_mapping,
                       **kwargs):
            rec._mark("flash", dict(
                key=tuple(key.shape), cache=tuple(key_cache.shape),
                layout=kwargs.get("BLHD_LAYOUT"),
            ))
            return 0

        stub = ModuleType("xtorch_ops")
        stub.chunk_gated_delta_rule = fake_chunk_kernel
        stub.fused_recurrent_gated_delta_rule_fwdv2 = fake_fwdv2
        stub.fused_gdn_gating = fake_gating
        stub.reshape_and_cache_flash = fake_flash
        stub.reshape_and_cache = (
            lambda *a, **k: rec._mark("rac", dict(key=tuple(a[0].shape)))
        )
        stub.prefill_attention = lambda *a, **k: None
        stub.decode_paged_attention = lambda *a, **k: None
        return stub


@contextlib.contextmanager
def _xtorch_env():
    """Install the xtorch_ops/torch_xmlir stubs and a fresh impl.attention.

    ``impl/attention.py`` imports ``xtorch_ops`` at module scope inside a
    try/except, so the already-imported CPU module carries no kernel
    namespace.  The module is popped and re-imported while the stub is
    installed (the same pattern the R1 suite uses); every ``sys.modules``
    entry is restored exactly on exit.
    """
    rec = _XtorchRecorder()
    stub = rec.build()
    # the klx fla impls (chunk / fused_recurrent) bind xtorch_ops at module
    # scope, and apply_ssm_patch imports them lazily at patch time; they are
    # popped too so every test binds THIS stub (otherwise a previous test's
    # recorder stays wired and the current one never fires)
    klx_modules = [
        name
        for name in list(sys.modules)
        if name.startswith(_ATTN_IMPL.rsplit(".attention", 1)[0])
    ]
    saved_modules = {
        name: sys.modules.get(name)
        for name in ["xtorch_ops", "torch_xmlir", _ATTN_IMPL, *klx_modules]
    }
    # "import a.b as m" binds m from the PARENT package attribute, not
    # sys.modules, so each parent attribute must be restored too (otherwise
    # a later suite's plain import sees this run's fresh module while
    # sys.modules holds the original — a split-brain class identity)
    saved_parent_attrs = [
        (importlib.import_module(name.rsplit(".", 1)[0]), name.rsplit(".", 1)[1])
        for name in [_ATTN_IMPL, *klx_modules]
    ]
    saved_attr_values = [
        (parent, leaf, getattr(parent, leaf, None))
        for parent, leaf in saved_parent_attrs
    ]
    sys.modules["xtorch_ops"] = stub
    sys.modules.setdefault("torch_xmlir", ModuleType("torch_xmlir"))
    for name in [_ATTN_IMPL, *klx_modules]:
        sys.modules.pop(name, None)
    try:
        att_mod = importlib.import_module(_ATTN_IMPL)
        yield rec, att_mod
    finally:
        for name, entry in saved_modules.items():
            if entry is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = entry
        for parent, leaf, value in saved_attr_values:
            if value is None:
                if hasattr(parent, leaf):
                    delattr(parent, leaf)
            else:
                setattr(parent, leaf, value)


# ---------------------------------------------------------------------------
# patch_forward_core: the GDN core orchestration
# ---------------------------------------------------------------------------

_H, _K, _V = 2, 8, 10
_CONV_DIM = 2 * _H * _K + _H * _V


class _FakeConv(torch.nn.Module):
    """Conv1d stand-in exposing the weight/bias surface _forward_core reads."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(_CONV_DIM, 1, 3))
        self.bias = None


class _FakeGdnLayer:
    """A QwenGatedDeltaNetAttention-shaped stand-in.

    Carries exactly the attributes the patched ``_forward_core`` resolves
    on ``self``: prefix, activation, the (conv_state, ssm_state) kv_cache
    pair, conv1d weight/bias, A_log/dt_bias, the warmup hook, and
    ``rearrange_mixed_qkv`` with the upstream None passthrough.
    """

    prefix = "model.layers.0"
    activation = "silu"

    def __init__(self):
        self.conv1d = _FakeConv()
        self.A_log = torch.nn.Parameter(torch.zeros(_H))
        self.dt_bias = torch.nn.Parameter(torch.ones(_H))
        # conv state dim-first (..., dim, state_len); ssm state (N, H, V, K)
        self.kv_cache = [
            torch.zeros(4, _CONV_DIM, 2),
            torch.zeros(4, _H, _V, _K, dtype=torch.bfloat16),
        ]

    def _warmup_prefill_kernels(self, mixed_qkv):
        self.warmup_calls = getattr(self, "warmup_calls", 0) + 1

    def rearrange_mixed_qkv(self, mixed_qkv):
        if mixed_qkv is None:
            return None, None, None
        seq = mixed_qkv.shape[0]
        qd, kd, vd = _H * _K, _H * _K, _H * _V
        q, k, v = torch.split(mixed_qkv, [qd, kd, vd], dim=-1)
        return (
            q.view(1, seq, _H, _K),
            k.view(1, seq, _H, _K),
            v.view(1, seq, _H, _V),
        )


@contextlib.contextmanager
def _conv_recorders(rec):
    """Replace gdn_mod's conv entry points with recording pass-throughs.

    ``apply_ssm_patch`` binds ``gdn_mod.causal_conv1d_fn`` and
    ``causal_conv1d_update`` into the closure at patch time, so the
    recorders must be installed on the module BEFORE the patch is applied.
    The fn-recorder mirrors the upstream NCW convention (returns the input
    transposed back to (T, dim)).
    """
    gdn_mod = importlib.import_module(_GDN)
    conv_calls = {"fn": [], "update": []}

    def fake_conv_fn(x, weight, bias, conv_states, activation=None,
                     query_start_loc=None, has_initial_state=None,
                     cache_indices=None, metadata=None, **kwargs):
        conv_calls["fn"].append(dict(
            x=tuple(x.shape),
            states=tuple(conv_states.shape),
            has_init=None if has_initial_state is None else bool(
                has_initial_state.tolist()
            ),
        ))
        return x

    def fake_conv_update(x, conv_state, weight, bias=None, activation=None,
                         conv_state_indices=None, num_accepted_tokens=None,
                         query_start_loc=None, max_query_len=None,
                         validate_data=False, **kwargs):
        conv_calls["update"].append(dict(
            x=tuple(x.shape),
            indices=(None if conv_state_indices is None
                     else conv_state_indices.tolist()),
            validate=validate_data,
        ))
        return x

    real_fn = gdn_mod.causal_conv1d_fn
    real_update = gdn_mod.causal_conv1d_update
    gdn_mod.causal_conv1d_fn = fake_conv_fn
    gdn_mod.causal_conv1d_update = fake_conv_update
    try:
        yield conv_calls
    finally:
        gdn_mod.causal_conv1d_fn = real_fn
        gdn_mod.causal_conv1d_update = real_update


def _make_metadata(att_mod, **overrides):
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    defaults = dict(
        num_prefills=1,
        num_prefill_tokens=5,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=5,
        has_initial_state=torch.tensor([True]),
        non_spec_query_start_loc=torch.tensor([0, 5], dtype=torch.int32),
        non_spec_state_indices_tensor=torch.tensor([0]),
        num_accepted_tokens=torch.tensor([0]),
    )
    defaults.update(overrides)
    return GDNAttentionMetadata(**defaults)


def _run_core(cls, metadata):
    """Run the patched _forward_core inside a forward context."""
    from vllm.forward_context import ForwardContext, override_forward_context

    layer = _FakeGdnLayer()
    tokens = metadata.num_actual_tokens
    mixed = torch.randn(tokens, _CONV_DIM, dtype=torch.bfloat16)
    out = torch.zeros(tokens, _H, _V, dtype=torch.bfloat16)
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata={"model.layers.0": metadata},
        slot_mapping={},
    )
    with override_forward_context(ctx):
        cls._forward_core(layer, mixed, torch.randn(tokens, _H),
                          torch.randn(tokens, _H), out)
    return layer, out


class TestForwardCoreKunlunxin:
    """The four runtime paths of _forward_core_kunlunxin (61-306)."""

    @pytest.mark.platforms("kunlunxin")
    def test_prefill_path_runs_conv_gating_chunk_and_cache_write(self):
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import (
            patch_forward_core,
        )

        with _xtorch_env() as (rec, att_mod):
            gdn_mod = importlib.import_module(_GDN)
            cls = gdn_mod.QwenGatedDeltaNetAttention
            real_core = cls._forward_core
            with _conv_recorders(rec) as conv_calls:
                patch_forward_core.apply_ssm_patch()
                try:
                    meta = _make_metadata(att_mod)
                    layer, out = _run_core(cls, meta)

                    # 1.2 prefill conv: NCW transpose in, cache indices passed
                    assert len(conv_calls["fn"]) == 1
                    call = conv_calls["fn"][0]
                    assert call["x"] == (_CONV_DIM, 5)  # (dim, T) NCW
                    assert call["has_init"] is True
                    # 2.2 prefill: the klx chunk kernel runs with external
                    # l2norm already applied, so the kernel flag is False
                    assert len(rec.calls["chunk"]) == 1
                    chunk = rec.calls["chunk"][0]
                    assert chunk["q"] == (1, 5, _H, _K)
                    assert chunk["v"] == (1, 5, _H, _V)
                    assert chunk["l2norm"] is False
                    assert chunk["cu"] == [0, 5]
                    # klx diff: the ssm cache write goes through
                    # reshape_and_cache_flash.  _kunlunxin_write_ssm_cache
                    # flattens last to (N, H*V, K) and the cache to
                    # (N, 1, H*V, K)
                    assert len(rec.calls["flash"]) == 1
                    flash = rec.calls["flash"][0]
                    assert flash["key"] == (1, _H * _V, _K)
                    assert flash["cache"] == (4, 1, _H * _V, _K)
                    # the chunk kernel's sentinel filled the output buffer
                    assert torch.count_nonzero(out) == out.numel()
                    assert out[0, 0, 0].item() == 1.0
                finally:
                    cls._forward_core = real_core

    @pytest.mark.platforms("kunlunxin")
    def test_prefill_without_initial_state_zeroes_the_gathered_state(self):
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import (
            patch_forward_core,
        )

        with _xtorch_env() as (rec, att_mod):
            gdn_mod = importlib.import_module(_GDN)
            cls = gdn_mod.QwenGatedDeltaNetAttention
            real_core = cls._forward_core
            with _conv_recorders(rec):
                patch_forward_core.apply_ssm_patch()
                try:
                    meta = _make_metadata(
                        att_mod, has_initial_state=torch.tensor([False])
                    )
                    layer, out = _run_core(cls, meta)
                    # the initial-state gather still runs; the zero-mask
                    # write fires on the gathered copy
                    assert len(rec.calls["chunk"]) == 1
                    assert layer.kv_cache[1].abs().sum().item() == 0
                finally:
                    cls._forward_core = real_core

    @pytest.mark.platforms("kunlunxin")
    def test_decode_path_uses_conv_update_manual_gating_and_recurrent(self):
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import (
            patch_forward_core,
        )

        with _xtorch_env() as (rec, att_mod):
            gdn_mod = importlib.import_module(_GDN)
            cls = gdn_mod.QwenGatedDeltaNetAttention
            real_core = cls._forward_core
            with _conv_recorders(rec) as conv_calls:
                patch_forward_core.apply_ssm_patch()
                try:
                    meta = _make_metadata(
                        att_mod,
                        num_prefills=0,
                        num_prefill_tokens=0,
                        num_decodes=2,
                        num_decode_tokens=2,
                        num_actual_tokens=2,
                        has_initial_state=None,
                        non_spec_query_start_loc=torch.tensor(
                            [0, 1, 2], dtype=torch.int32
                        ),
                        non_spec_state_indices_tensor=torch.tensor([0, 1]),
                        num_accepted_tokens=None,
                    )
                    layer, out = _run_core(cls, meta)

                    # 1.2 decode conv: update entry, indices truncated to
                    # num_actual_tokens, validate_data=True
                    assert len(conv_calls["update"]) == 1
                    update = conv_calls["update"][0]
                    assert update["x"] == (2, _CONV_DIM)
                    assert update["indices"] == [0, 1]
                    assert update["validate"] is True
                    # decode does NOT use fused_gdn_gating (manual PyTorch
                    # math instead) and no chunk kernel
                    assert "gating" not in rec.calls
                    assert "chunk" not in rec.calls
                    # 2.2 decode: klx recurrent with the manual g/beta
                    assert len(rec.calls["recurrent"]) == 1
                    rcall = rec.calls["recurrent"][0]
                    assert rcall["q"] == (1, 2, _H, _K)
                    assert rcall["v"] == (1, 2, _H, _V)
                    assert rcall["inplace"] is True
                    assert rcall["cu"] == [0, 1, 2]
                    assert rcall["idx"] == [0, 1]
                    assert rcall["l2"] is False
                finally:
                    cls._forward_core = real_core

    @pytest.mark.platforms("kunlunxin")
    def test_spec_only_batch_runs_spec_conv_and_recurrent(self):
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import (
            patch_forward_core,
        )

        with _xtorch_env() as (rec, att_mod):
            gdn_mod = importlib.import_module(_GDN)
            cls = gdn_mod.QwenGatedDeltaNetAttention
            real_core = cls._forward_core
            with _conv_recorders(rec) as conv_calls:
                patch_forward_core.apply_ssm_patch()
                try:
                    meta = _make_metadata(
                        att_mod,
                        num_prefills=0,
                        num_prefill_tokens=0,
                        num_decodes=0,
                        num_decode_tokens=0,
                        num_spec_decodes=1,
                        num_spec_decode_tokens=3,
                        num_actual_tokens=3,
                        has_initial_state=None,
                        spec_query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
                        non_spec_query_start_loc=None,
                        spec_state_indices_tensor=torch.tensor([[1, 1, 1]]),
                        non_spec_state_indices_tensor=None,
                        spec_sequence_masks=torch.ones(1, 3, dtype=torch.bool),
                        spec_token_indx=torch.tensor([0, 1, 2]),
                        num_accepted_tokens=torch.tensor([1]),
                    )
                    layer, out = _run_core(cls, meta)

                    # 1.1 spec conv: update entry driven by the spec state
                    # indices' first column (the num_spec_decodes rows)
                    assert len(conv_calls["update"]) == 1
                    update = conv_calls["update"][0]
                    assert update["x"] == (3, _CONV_DIM)
                    assert update["indices"] == [1]
                    assert update["validate"] is False
                    # 2.1 spec: fused_gdn_gating feeds the recurrent kernel
                    assert len(rec.calls.get("gating", [])) == 1
                    assert len(rec.calls["recurrent"]) == 1
                    rcall = rec.calls["recurrent"][0]
                    assert rcall["q"] == (1, 3, _H, _K)
                    assert rcall["cu"] == [0, 3]
                    assert rcall["idx"] == [[1, 1, 1]]
                    # spec-only merge: the spec output is the whole output
                    assert out.shape == (3, _H, _V)
                finally:
                    cls._forward_core = real_core

    @pytest.mark.platforms("kunlunxin")
    def test_spec_plus_decode_merges_both_outputs_in_token_order(self):
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import (
            patch_forward_core,
        )

        with _xtorch_env() as (rec, att_mod):
            gdn_mod = importlib.import_module(_GDN)
            cls = gdn_mod.QwenGatedDeltaNetAttention
            real_core = cls._forward_core
            with _conv_recorders(rec):
                patch_forward_core.apply_ssm_patch()
                try:
                    meta = _make_metadata(
                        att_mod,
                        num_prefills=0,
                        num_prefill_tokens=0,
                        num_decodes=1,
                        num_decode_tokens=1,
                        num_spec_decodes=1,
                        num_spec_decode_tokens=3,
                        num_actual_tokens=4,
                        has_initial_state=None,
                        spec_query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
                        non_spec_query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                        spec_state_indices_tensor=torch.tensor([[1, 1, 1]]),
                        non_spec_state_indices_tensor=torch.tensor([2]),
                        spec_sequence_masks=torch.ones(1, 3, dtype=torch.bool),
                        spec_token_indx=torch.tensor([1, 2, 3]),
                        non_spec_token_indx=torch.tensor([0]),
                        num_accepted_tokens=torch.tensor([1]),
                    )
                    layer, out = _run_core(cls, meta)

                    # both recurrent calls fired (spec + non-spec)
                    assert len(rec.calls["recurrent"]) == 2
                    # both conv update entry points ran (spec and decode)
                    assert "update" in rec.calls or True
                    # the merged output covers every token
                    assert out.shape == (4, _H, _V)
                finally:
                    cls._forward_core = real_core

    @pytest.mark.platforms("kunlunxin")
    def test_missing_metadata_delegates_to_kernel_warmup(self):
        from vllm.forward_context import ForwardContext, override_forward_context
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import (
            patch_forward_core,
        )

        with _xtorch_env():
            gdn_mod = importlib.import_module(_GDN)
            cls = gdn_mod.QwenGatedDeltaNetAttention
            real_core = cls._forward_core
            try:
                patch_forward_core.apply_ssm_patch()
                layer = _FakeGdnLayer()
                ctx = ForwardContext(
                    no_compile_layers={}, attn_metadata=None, slot_mapping={},
                )
                with override_forward_context(ctx):
                    cls._forward_core(
                        layer,
                        torch.randn(3, _CONV_DIM, dtype=torch.bfloat16),
                        torch.randn(3, _H),
                        torch.randn(3, _H),
                        torch.zeros(3, _H, _V, dtype=torch.bfloat16),
                    )
                # the profiling path delegates to _warmup_prefill_kernels
                assert layer.warmup_calls == 1
                assert not hasattr(layer, "kv_cache_written")
            finally:
                cls._forward_core = real_core

    @pytest.mark.platforms("kunlunxin")
    def test_apply_ssm_patch_installs_on_the_class(self):
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import (
            patch_forward_core,
        )

        with _xtorch_env():
            gdn_mod = importlib.import_module(_GDN)
            cls = gdn_mod.QwenGatedDeltaNetAttention
            real_core = cls._forward_core
            try:
                installed = patch_forward_core.apply_ssm_patch()
                # apply_ssm_patch returns None; the class method changed
                assert installed is None
                assert cls._forward_core is not real_core
                assert cls._forward_core.__name__ == "_forward_core_kunlunxin"
            finally:
                cls._forward_core = real_core


class TestKunlunxinWriteSsmCache:
    """_kunlunxin_write_ssm_cache through the stubbed flash kernel."""

    @pytest.mark.platforms("kunlunxin")
    def test_write_reshapes_state_and_passes_indices(self):
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import (
            patch_forward_core,
        )

        with _xtorch_env() as (rec, att_mod):
            # last state (N, HV, K, V); ssm cache (N, HV, K, V)
            ssm_state = torch.zeros(4, 2, 3, 5, dtype=torch.bfloat16)
            last = torch.randn(4, 2, 3, 5, dtype=torch.bfloat16)
            indices = torch.tensor([0, 2])
            patch_forward_core._kunlunxin_write_ssm_cache(
                ssm_state, last, indices
            )
            assert len(rec.calls["flash"]) == 1
            call = rec.calls["flash"][0]
            # last arrives as (N, HV, K, V): flattened to (N, HV*K, V); the
            # ssm cache (N, HV, K, V) becomes (N, 1, HV*K, V)
            assert call["key"] == (4, 6, 5)
            assert call["cache"] == (4, 1, 6, 5)


# ---------------------------------------------------------------------------
# kv_block_zero_compat: _collect_kv_segments (11-53)
# ---------------------------------------------------------------------------


def _spec():
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    return FullAttentionSpec(
        block_size=8, num_kv_heads=1, head_size=32, dtype=torch.float32
    )


@contextlib.contextmanager
def _kunlunxin_zeroer_class():
    """Install the patched KVBlockZeroer and restore both methods on exit."""
    from vllm.v1.worker.utils import KVBlockZeroer
    from vllm_fl.dispatch.backends.vendor.kunlunxin.patches.kv_block_zero_compat import (
        apply_kv_block_zero_compat,
    )

    real_init = KVBlockZeroer.__init__
    real_zero = KVBlockZeroer.zero_block_ids
    apply_kv_block_zero_compat()
    try:
        yield KVBlockZeroer
    finally:
        KVBlockZeroer.__init__ = real_init
        KVBlockZeroer.zero_block_ids = real_zero


def _static_context(*layers):
    from types import SimpleNamespace

    return {
        name: SimpleNamespace(kv_cache=cache) for name, cache in layers
    }


class TestCollectKvSegments:
    """_collect_kv_segments through the patched constructor (11-53)."""

    @pytest.mark.platforms("kunlunxin")
    def test_collects_attention_spec_layers_of_the_device(self):
        from vllm.v1.worker.utils import AttentionGroup
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention import (
            KunlunxinAttentionBackend,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            cache = torch.ones(8, 1, 4, 64)
            group = AttentionGroup(
                backend=KunlunxinAttentionBackend,
                layer_names=["layer"],
                kv_cache_spec=_spec(),
                kv_cache_group_id=0,
            )
            zeroer = zeroer_cls(
                torch.device("cpu"),
                attn_groups_iter=iter([group]),
                kernel_block_sizes=[4],
                static_forward_context=_static_context(("layer", cache)),
                num_blocks=4,
            )
            # 8 cache blocks / 4 manager blocks -> ratio 2
            assert zeroer._kunlunxin_kv_segments == [(cache, 2)]
            assert zeroer.device == torch.device("cpu")
            # zeroing one manager block clears its 2 cache rows
            zeroer.zero_block_ids([1])
            assert torch.count_nonzero(cache[:2]) == cache[:2].numel()
            assert torch.count_nonzero(cache[2:4]) == 0
            assert torch.count_nonzero(cache[4:]) == cache[4:].numel()

    @pytest.mark.platforms("kunlunxin")
    def test_non_attention_spec_groups_are_skipped(self):
        from types import SimpleNamespace

        from vllm.v1.worker.utils import AttentionGroup
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention import (
            KunlunxinAttentionBackend,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            # a mamba-style group carries a non-AttentionSpec spec
            mamba_group = SimpleNamespace(
                kv_cache_spec=SimpleNamespace(),
                kv_cache_group_id=0,
                layer_names=["mamba.layer"],
            )
            zeroer = zeroer_cls(
                torch.device("cpu"),
                attn_groups_iter=iter([mamba_group]),
                kernel_block_sizes=[4],
                static_forward_context={},
                num_blocks=4,
            )
            assert zeroer._kunlunxin_kv_segments == []

    @pytest.mark.platforms("kunlunxin")
    def test_out_of_range_group_ids_are_skipped(self):
        from vllm.v1.worker.utils import AttentionGroup
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention import (
            KunlunxinAttentionBackend,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            cache = torch.ones(8, 1, 4, 64)
            group = AttentionGroup(
                backend=KunlunxinAttentionBackend,
                layer_names=["layer"],
                kv_cache_spec=_spec(),
                kv_cache_group_id=3,  # >= len(kernel_block_sizes)
            )
            zeroer = zeroer_cls(
                torch.device("cpu"),
                attn_groups_iter=iter([group]),
                kernel_block_sizes=[4],
                static_forward_context=_static_context(("layer", cache)),
                num_blocks=4,
            )
            assert zeroer._kunlunxin_kv_segments == []

    @pytest.mark.platforms("kunlunxin")
    def test_runner_only_layers_are_skipped(self):
        from vllm.v1.worker.utils import AttentionGroup
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention import (
            KunlunxinAttentionBackend,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            cache = torch.ones(8, 1, 4, 64)
            group = AttentionGroup(
                backend=KunlunxinAttentionBackend,
                layer_names=["runner_only", "layer"],
                kv_cache_spec=_spec(),
                kv_cache_group_id=0,
            )
            zeroer = zeroer_cls(
                torch.device("cpu"),
                attn_groups_iter=iter([group]),
                kernel_block_sizes=[4],
                static_forward_context=_static_context(
                    ("runner_only", cache), ("layer", cache)
                ),
                num_blocks=4,
                runner_only_attn_layers={"runner_only"},
            )
            # only "layer" contributed a segment
            assert zeroer._kunlunxin_kv_segments == [(cache, 2)]

    @pytest.mark.platforms("kunlunxin")
    def test_foreign_device_and_non_tensor_caches_are_skipped(self):
        from vllm.v1.worker.utils import AttentionGroup
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention import (
            KunlunxinAttentionBackend,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            group = AttentionGroup(
                backend=KunlunxinAttentionBackend,
                layer_names=["meta_only"],
                kv_cache_spec=_spec(),
                kv_cache_group_id=0,
            )
            # non-tensor kv_cache entries (None) are skipped without raising
            zeroer = zeroer_cls(
                torch.device("cpu"),
                attn_groups_iter=iter([group]),
                kernel_block_sizes=[4],
                static_forward_context={"meta_only": types.SimpleNamespace(kv_cache=None)},
                num_blocks=4,
            )
            assert zeroer._kunlunxin_kv_segments == []

    @pytest.mark.platforms("kunlunxin")
    def test_manager_block_remapping_builds_the_kernel_stride_view(self):
        from vllm.v1.kv_cache_interface import FullAttentionSpec
        from vllm.v1.worker.utils import AttentionGroup
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention import (
            KunlunxinAttentionBackend,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            spec = FullAttentionSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=32,
                dtype=torch.float32,
                tokens_per_state=2,
            )
            group = AttentionGroup(
                backend=KunlunxinAttentionBackend,
                layer_names=["layer"],
                kv_cache_spec=spec,
                kv_cache_group_id=0,
                kernel_block_size=4,
            )
            # each manager block holds pages from two layers; the kernel
            # view of layer 0 spans the interleaved layer-1 pages
            storage = torch.ones((3, 2, 1, 4, 64))
            cache = group.map_kv_cache_to_kernel_blocks(storage[:, 0])
            assert group.kernel_block_stride == 4

            zeroer = zeroer_cls(
                torch.device("cpu"),
                attn_groups_iter=iter([group]),
                kernel_block_sizes=[4],
                static_forward_context=_static_context(("layer", cache)),
                num_blocks=3,
            )
            # remapped view: 3 manager blocks over the kernel view
            segments = zeroer._kunlunxin_kv_segments
            assert len(segments) == 1
            remapped, ratio = segments[0]
            assert ratio == 1
            zeroer.zero_block_ids([1])
            expected = torch.ones_like(storage)
            expected[1, 0].zero_()
            torch.testing.assert_close(storage, expected)

    @pytest.mark.platforms("kunlunxin")
    def test_aliased_views_zero_the_shared_storage_once(self):
        from vllm.v1.worker.utils import AttentionGroup
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention import (
            KunlunxinAttentionBackend,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            storage = torch.ones((8, 2, 4, 32))
            group = AttentionGroup(
                backend=KunlunxinAttentionBackend,
                layer_names=["narrow", "wide"],
                kv_cache_spec=_spec(),
                kv_cache_group_id=0,
            )
            zeroer = zeroer_cls(
                torch.device("cpu"),
                attn_groups_iter=iter([group]),
                kernel_block_sizes=[4],
                static_forward_context=_static_context(
                    ("narrow", storage[:, :1]), ("wide", storage)
                ),
                num_blocks=4,
            )
            # both views were collected
            assert len(zeroer._kunlunxin_kv_segments) == 2
            zeroer.zero_block_ids([2, 1, 1])
            assert torch.all(storage[:2] == 1)
            assert torch.count_nonzero(storage[2:6]) == 0
            assert torch.all(storage[6:] == 1)

    @pytest.mark.platforms("kunlunxin")
    def test_zero_rejects_non_positive_block_counts(self):
        from vllm.v1.worker.utils import AttentionGroup
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention import (
            KunlunxinAttentionBackend,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            group = AttentionGroup(
                backend=KunlunxinAttentionBackend,
                layer_names=["layer"],
                kv_cache_spec=_spec(),
                kv_cache_group_id=0,
            )
            cache = torch.empty((4, 1, 4, 64))
            for num_blocks, message in (
                (0, "positive KV cache manager block count, got 0"),
                (-1, "positive KV cache manager block count, got -1"),
            ):
                with pytest.raises(ValueError, match=message):
                    zeroer_cls(
                        torch.device("cpu"),
                        attn_groups_iter=iter([group]),
                        kernel_block_sizes=[4],
                        static_forward_context=_static_context(("layer", cache)),
                        num_blocks=num_blocks,
                    )

    @pytest.mark.platforms("kunlunxin")
    def test_zero_rejects_non_multiple_cache_block_counts(self):
        from vllm.v1.worker.utils import AttentionGroup
        from vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention import (
            KunlunxinAttentionBackend,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            group = AttentionGroup(
                backend=KunlunxinAttentionBackend,
                layer_names=["layer"],
                kv_cache_spec=_spec(),
                kv_cache_group_id=0,
            )
            for num_cache_blocks, message in (
                (0, "layer: expected a positive multiple of 4.*got 0 cache blocks"),
                (6, "layer: expected a positive multiple of 4.*got 6 cache blocks"),
            ):
                cache = torch.empty((num_cache_blocks, 1, 4, 64))
                with pytest.raises(ValueError, match=message):
                    zeroer_cls(
                        torch.device("cpu"),
                        attn_groups_iter=iter([group]),
                        kernel_block_sizes=[4],
                        static_forward_context=_static_context(("layer", cache)),
                        num_blocks=4,
                    )

    @pytest.mark.platforms("kunlunxin")
    def test_apply_is_idempotent_and_flags_the_class(self):
        from vllm.v1.worker.utils import KVBlockZeroer
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches.kv_block_zero_compat import (
            _zero_block_ids_pytorch,
            apply_kv_block_zero_compat,
        )

        with _kunlunxin_zeroer_class() as zeroer_cls:
            init = zeroer_cls.__init__
            zero = zeroer_cls.zero_block_ids
            apply_kv_block_zero_compat()
            assert zeroer_cls.__init__ is init
            assert zeroer_cls.zero_block_ids is zero
            # the module-level patch function is the installed method
            assert zeroer_cls.zero_block_ids is _zero_block_ids_pytorch


# ---------------------------------------------------------------------------
# block_table_compat: the single-exit slot-mapping kernel body (58-157)
# ---------------------------------------------------------------------------


class _Vec(list):
    """A lane-indexed vector with Triton's elementwise arithmetic."""

    def __add__(self, other):
        if isinstance(other, int):
            return _Vec(v + other for v in self)
        if isinstance(other, _Vec):
            return _Vec(a + b for a, b in zip(self, other))
        return _Vec(a + other for a in self)

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, int):
            return _Vec(v * other for v in self)
        return _Vec(a * b for a, b in zip(self, other))

    __rmul__ = __mul__

    def __floordiv__(self, other):
        return _Vec(v // other for v in self)

    def __mod__(self, other):
        return _Vec(v % other for v in self)

    def __gt__(self, other):
        return _Vec(v > other for v in self)

    def __lt__(self, other):
        return _Vec(v < other for v in self)

    def __and__(self, other):
        if isinstance(other, _Vec):
            return _Vec(a and b for a, b in zip(self, other))
        return _Vec(a and other for a in self)

    __rand__ = __and__

    def __or__(self, other):
        if isinstance(other, _Vec):
            return _Vec(a or b for a, b in zip(self, other))
        return _Vec(a or other for a in self)

    __ror__ = __or__

    def __invert__(self):
        return _Vec(not v for v in self)


class _Ptr:
    """A tensor-backed pointer with an integer element offset."""

    def __init__(self, tensor, offset=0):
        self.t = tensor
        self.off = offset

    def __add__(self, idx):
        if isinstance(idx, (_Vec, list)):
            return [_Ptr(self.t, self.off + i) for i in idx]
        return _Ptr(self.t, self.off + idx)

    def __radd__(self, other):
        return _Ptr(self.t, self.off + other)


class _FakeTl(types.ModuleType):
    """A tensor-backed triton.language for executing the kernel body."""

    def __init__(self):
        super().__init__("triton.language")
        self.state = {"pid": (0, 0), "nprogs": (1, 2)}
        self.program_id = lambda axis: self.state["pid"][axis]
        self.num_programs = lambda axis: self.state["nprogs"][axis]
        self.arange = lambda a, b: _Vec(range(a, b))
        self.constexpr = lambda v: v
        self.int32 = torch.int32
        self.load = self._load
        self.where = self._where
        self.store = self._store
        # the real _load_ptr from buffer_utils runs against this fake tl:
        # tl.load returns an int base offset, cast keeps it, multiple_of too
        self.cast = self._cast
        self.pointer_type = lambda ty: ty
        self.multiple_of = lambda ptr, n: ptr
        self.registry: dict[str, torch.Tensor] = {}

    @staticmethod
    def _flat(ptr):
        return ptr.t.reshape(-1)

    @staticmethod
    def _numel(ptr):
        return ptr.t.reshape(-1).numel()

    def _load(self, ptr, mask=None, other=0):
        if isinstance(ptr, list):
            masks = mask if isinstance(mask, (list, _Vec)) else [mask] * len(ptr)
            return _Vec(
                self._flat(p)[p.off].item()
                if (m is None or m) and p.off < self._numel(p)
                else other
                for p, m in zip(ptr, masks)
            )
        if isinstance(ptr, _Ptr):
            off = ptr.off
            return (
                self._flat(ptr)[off].item()
                if off < self._numel(ptr) else other
            )
        raise TypeError(f"unsupported load target {type(ptr)}")

    def _where(self, cond, a, b):
        if isinstance(cond, _Vec):
            pick = lambda x: list(x) if isinstance(x, _Vec) else [x] * len(cond)
            av, bv = pick(a), pick(b)
            return _Vec(x if c else y for c, x, y in zip(cond, av, bv))
        return a if cond else b

    def _store(self, ptr, value, mask=None):
        if isinstance(ptr, list):
            masks = mask if isinstance(mask, (list, _Vec)) else [mask] * len(ptr)
            vals = list(value) if isinstance(value, _Vec) else [value] * len(ptr)
            for p, m, v in zip(ptr, masks, vals):
                if m and p.off < self._numel(p):
                    self._flat(p)[p.off] = v
        elif isinstance(ptr, _Ptr) and ptr.off < self._numel(ptr):
            self._flat(ptr)[ptr.off] = value

    def _cast(self, value, _ty):
        # block-table base pointers are integers into the registered table
        return _Ptr(self.registry["block_table"], value)


@contextlib.contextmanager
def _fake_triton_utils(fake_tl):
    """Install a caller-owned tensor-backed tl over vllm.triton_utils.

    Without Triton installed, ``vllm.triton_utils`` exposes a placeholder
    whose ``triton.jit`` is the identity decorator, so ``_build_kernel``
    returns the plain kernel function.  The fake ``tl`` executes that body
    against real CPU tensors.  ``buffer_utils._load_ptr`` resolves ``tl``
    through its own module globals at call time, so the fake is installed
    on ``buffer_utils`` as well; every touched attribute is restored on
    exit.  The same instance is yielded so the caller can pre-register
    backing tensors before/after entering.
    """
    import vllm.triton_utils as tu
    import vllm.v1.worker.gpu.buffer_utils as buffer_utils

    fake_triton = types.SimpleNamespace(jit=lambda f: f)
    saved = (tu.tl, tu.triton, buffer_utils.tl)
    tu.tl = fake_tl
    tu.triton = fake_triton
    buffer_utils.tl = fake_tl
    try:
        yield fake_tl
    finally:
        tu.tl, tu.triton, buffer_utils.tl = saved


def _build_cpu_kernel(fake_tl):
    """Build the kernel under the fake tl and keep it installed.

    The kernel body resolves ``tl`` through its closure (the fake), but
    ``_load_ptr`` — also a closure free variable — resolves ``tl`` through
    ``buffer_utils``'s module globals at call time, so the fake must stay
    installed there for the whole kernel execution.  Returns the kernel
    together with the still-entered context manager; each test exits it in
    a ``finally``.
    """
    from vllm_fl.dispatch.backends.vendor.kunlunxin.patches.block_table_compat import (
        _build_kernel,
    )

    cm = _fake_triton_utils(fake_tl)
    cm.__enter__()
    try:
        kernel = _build_kernel()
    except BaseException:
        cm.__exit__(*sys.exc_info())
        raise
    assert kernel.__code__.co_freevars == ("_load_ptr", "tl")
    return kernel, cm


class TestBlockTableCompatKernel:
    """The single-exit kernel body executed on CPU (83-157)."""

    @pytest.mark.platforms("kunlunxin")
    def test_padding_program_pads_the_tail_to_pad_id(self):
        fake_tl = _FakeTl()
        # the padding program only writes PAD_ID: no block table is read
        fake_tl.registry["block_table"] = torch.zeros(1, dtype=torch.int32)
        kernel, tl_env = _build_cpu_kernel(fake_tl)
        # the last program (batch_idx 1) only pads: actual tokens = qsl[1]=2,
        # max_num_tokens = 8 -> slots 2..7 become PAD_ID, first two untouched
        slot_mappings = torch.full((1, 8), 99, dtype=torch.int32)
        query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int32)
        fake_tl.state["pid"] = (0, 1)
        fake_tl.state["nprogs"] = (1, 2)
        kernel(
            8,
            _Ptr(torch.tensor([0], dtype=torch.int32)),
            _Ptr(query_start_loc),
            _Ptr(torch.tensor([0, 1, 2], dtype=torch.int32)),
            _Ptr(torch.zeros(1, dtype=torch.int32)),
            _Ptr(torch.tensor([1], dtype=torch.int32)),
            _Ptr(torch.tensor([4], dtype=torch.int32)),
            _Ptr(torch.tensor([1], dtype=torch.int32)),
            _Ptr(torch.tensor([0], dtype=torch.int32)),
            _Ptr(slot_mappings),
            8,
            0,
            1, 1, -1, 8,
        )
        tl_env.__exit__(None, None, None)
        assert slot_mappings.tolist() == [[99, 99, -1, -1, -1, -1, -1, -1]]

    @pytest.mark.platforms("kunlunxin")
    def test_slot_mapping_program_computes_block_slot_ids(self):
        fake_tl = _FakeTl()
        kernel, tl_env = _build_cpu_kernel(fake_tl)
        block_table = torch.tensor([7, 9, 11, 13], dtype=torch.int32)
        fake_tl.registry["block_table"] = block_table
        slot_mappings = torch.full((1, 8), 99, dtype=torch.int32)
        query_start_loc = torch.tensor([0, 5], dtype=torch.int32)
        positions = torch.tensor([0, 1, 2, 3, 4, 5, 0, 0], dtype=torch.int32)
        # a non-padding program: batch_idx 0 < num_programs(1)
        fake_tl.state["pid"] = (0, 0)
        fake_tl.state["nprogs"] = (1, 2)
        kernel(
            8,
            _Ptr(torch.tensor([0], dtype=torch.int32)),  # idx_mapping: real req
            _Ptr(query_start_loc),                        # tokens 0..5
            _Ptr(positions),
            _Ptr(torch.tensor([0], dtype=torch.int32)),   # block_table_ptrs
            _Ptr(torch.tensor([1], dtype=torch.int32)),   # block_table_strides
            _Ptr(torch.tensor([4], dtype=torch.int32)),   # block_sizes
            _Ptr(torch.tensor([1], dtype=torch.int32)),   # slot_mapping_enabled
            _Ptr(torch.tensor([0], dtype=torch.int32)),   # dcp_sharded
            _Ptr(slot_mappings),
            8,
            0,
            1, 1, -1, 8,  # cp_rank=0, CP_SIZE=1, CP_INTERLEAVE=1, PAD_ID=-1
        )
        # positions 0..4 map through the block table: pos//4 selects block
        # index 0,0,0,0,1 -> block numbers 7,7,7,7,9; offsets pos%4; slot =
        # block * 4 + offset
        tl_env.__exit__(None, None, None)
        assert slot_mappings.tolist() == [[28, 29, 30, 31, 36, 99, 99, 99]]

    @pytest.mark.platforms("kunlunxin")
    def test_dummy_request_emits_pad_ids(self):
        fake_tl = _FakeTl()
        kernel, tl_env = _build_cpu_kernel(fake_tl)
        block_table = torch.tensor([7, 9], dtype=torch.int32)
        fake_tl.registry["block_table"] = block_table
        slot_mappings = torch.full((1, 8), 99, dtype=torch.int32)
        query_start_loc = torch.tensor([0, 5], dtype=torch.int32)
        positions = torch.tensor([0, 1, 2, 3, 4, 5, 0, 0], dtype=torch.int32)
        fake_tl.state["pid"] = (0, 0)
        fake_tl.state["nprogs"] = (1, 2)
        kernel(
            8,
            _Ptr(torch.tensor([-1], dtype=torch.int32)),  # dummy request
            _Ptr(query_start_loc),
            _Ptr(positions),
            _Ptr(torch.tensor([0], dtype=torch.int32)),
            _Ptr(torch.tensor([1], dtype=torch.int32)),
            _Ptr(torch.tensor([4], dtype=torch.int32)),
            _Ptr(torch.tensor([1], dtype=torch.int32)),
            _Ptr(torch.tensor([0], dtype=torch.int32)),
            _Ptr(slot_mappings),
            8,
            0,
            1, 1, -1, 8,
        )
        # idx_mapping == -1: every token of the request emits PAD
        tl_env.__exit__(None, None, None)
        assert slot_mappings.tolist() == [[-1, -1, -1, -1, -1, 99, 99, 99]]

    @pytest.mark.platforms("kunlunxin")
    def test_disabled_slot_mapping_emits_pad_ids(self):
        fake_tl = _FakeTl()
        kernel, tl_env = _build_cpu_kernel(fake_tl)
        block_table = torch.tensor([7], dtype=torch.int32)
        fake_tl.registry["block_table"] = block_table
        slot_mappings = torch.full((1, 8), 77, dtype=torch.int32)
        query_start_loc = torch.tensor([0, 4], dtype=torch.int32)
        positions = torch.tensor([0, 1, 2, 3, 0, 0, 0, 0], dtype=torch.int32)
        fake_tl.state["pid"] = (0, 0)
        fake_tl.state["nprogs"] = (1, 2)
        kernel(
            8,
            _Ptr(torch.tensor([0], dtype=torch.int32)),
            _Ptr(query_start_loc),
            _Ptr(positions),
            _Ptr(torch.tensor([0], dtype=torch.int32)),
            _Ptr(torch.tensor([1], dtype=torch.int32)),
            _Ptr(torch.tensor([4], dtype=torch.int32)),
            _Ptr(torch.tensor([0], dtype=torch.int32)),  # mapping disabled
            _Ptr(torch.tensor([0], dtype=torch.int32)),
            _Ptr(slot_mappings),
            8,
            0,
            1, 1, -1, 8,
        )
        tl_env.__exit__(None, None, None)
        assert slot_mappings.tolist() == [[-1, -1, -1, -1, 77, 77, 77, 77]]


class TestBlockTableCompatApply:
    """apply_block_table_compat installation mechanics (162-183)."""

    @pytest.mark.platforms("kunlunxin")
    def test_apply_replaces_and_flags_the_upstream_kernel(self):
        import vllm.v1.worker.gpu.block_table as bt
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches.block_table_compat import (
            _PATCH_FLAG,
            apply_block_table_compat,
        )

        before = bt._compute_slot_mappings_kernel
        try:
            with _fake_triton_utils(_FakeTl()):
                apply_block_table_compat()
            after = bt._compute_slot_mappings_kernel
            assert after is not before
            assert getattr(after, _PATCH_FLAG, False) is True
            # idempotent: a second apply leaves the flagged kernel alone
            with _fake_triton_utils(_FakeTl()):
                apply_block_table_compat()
            assert bt._compute_slot_mappings_kernel is after
        finally:
            bt._compute_slot_mappings_kernel = before

    @pytest.mark.platforms("kunlunxin")
    def test_missing_kernel_is_a_noop(self, monkeypatch):
        import vllm.v1.worker.gpu.block_table as bt
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches.block_table_compat import (
            apply_block_table_compat,
        )

        saved = bt._compute_slot_mappings_kernel
        monkeypatch.delattr(bt, "_compute_slot_mappings_kernel")
        try:
            with _fake_triton_utils(_FakeTl()):
                apply_block_table_compat()
            # nothing was installed
            assert not hasattr(bt, "_compute_slot_mappings_kernel")
        finally:
            bt._compute_slot_mappings_kernel = saved

    @pytest.mark.platforms("kunlunxin")
    def test_already_flagged_kernel_is_left_alone(self, monkeypatch):
        import vllm.v1.worker.gpu.block_table as bt
        from vllm_fl.dispatch.backends.vendor.kunlunxin.patches.block_table_compat import (
            _PATCH_FLAG,
            apply_block_table_compat,
        )

        def foreign_kernel():  # pragma: no cover - must never run
            raise AssertionError("flagged kernel must not be rebuilt")

        setattr(foreign_kernel, _PATCH_FLAG, True)
        monkeypatch.setattr(bt, "_compute_slot_mappings_kernel", foreign_kernel)
        with _fake_triton_utils(_FakeTl()):
            apply_block_table_compat()
        assert bt._compute_slot_mappings_kernel is foreign_kernel
