# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU-only coverage tests for the Kunlunxin ``_forward_core`` override.

``vllm_fl/dispatch/backends/vendor/kunlunxin/patches/patch_forward_core.py``
replaces ``QwenGatedDeltaNetAttention._forward_core`` so XPU hosts never touch
the Triton kernels that misbehave there. The tests below drive the installer
and the wrapper with fake ``vllm`` / ``vllm_fl`` modules installed per test via
``monkeypatch.setitem``; no chip SDK, GPU or real vLLM install is required.

Covered here:

* ``_kunlunxin_write_ssm_cache`` — dtype cast, 3-D flattening, cache view
  aliasing, pass-through None slots and error propagation;
* ``apply_ssm_patch`` — class rebinding, logging, re-application;
* the wrapper itself — warmup short-circuit, decode/prefill/spec convolution
  and gating branches, SSM cache write, merge layouts and the assertion rails.

Every stub is installed inside a test body; the module-level ``sys.modules``
state is never mutated at collection time.
"""

import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.kunlunxin.patches import patch_forward_core

_GDN_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_FORWARD_CONTEXT = "vllm.forward_context"
_GDN_ATTN = "vllm.v1.attention.backends.gdn_attn"
_FUSED_SIGMOID = "vllm.model_executor.layers.fla.ops.fused_sigmoid_gating"
_IMPL_PREFIX = "vllm_fl.dispatch.backends.vendor.kunlunxin.impl"
_IMPL_FUSED_RECURRENT = f"{_IMPL_PREFIX}.fla.fused_recurrent"
_IMPL_CHUNK = f"{_IMPL_PREFIX}.fla.chunk"
_IMPL_GATING = f"{_IMPL_PREFIX}.fused_gdn_gating"
_IMPL_ATTENTION = f"{_IMPL_PREFIX}.attention"

HEADS = 2
HEAD_DIM = 4
QKV_CHANNELS = 3 * HEADS * HEAD_DIM
KERNEL = 3
BLOCKS = 8
TOKENS = 4
PADDED = 6


class _FakeGDNAttentionMetadata(SimpleNamespace):
    """Stand-in for ``vllm...gdn_attn.GDNAttentionMetadata``."""


def _original_forward_core(*args, **kwargs):
    raise AssertionError("the original _forward_core must not run")


def _qkv(rows=PADDED):
    return torch.arange(rows * QKV_CHANNELS, dtype=torch.float32).reshape(
        rows, QKV_CHANNELS
    )


def _split_qkv(x):
    """Mirror of the fake ``rearrange_mixed_qkv`` split."""
    if x is None:
        return None, None, None
    tokens = x.shape[0]
    parts = x.view(tokens, 3, HEADS, HEAD_DIM).permute(1, 0, 2, 3)
    return parts[0].unsqueeze(0), parts[1].unsqueeze(0), parts[2].unsqueeze(0)


def _meta(**overrides):
    fields = dict(
        has_initial_state=None,
        spec_query_start_loc=None,
        non_spec_query_start_loc=None,
        spec_sequence_masks=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=None,
        num_actual_tokens=TOKENS,
        num_accepted_tokens=None,
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=0,
    )
    fields.update(overrides)
    return _FakeGDNAttentionMetadata(**fields)


class _Harness:
    """Fake vLLM/vllm_fl collaborator tree for ``apply_ssm_patch``."""

    def __init__(self, monkeypatch):
        self.monkeypatch = monkeypatch
        self.conv_dim_first = True
        self.forward_metadata = None
        self.cls = None
        self.calls = SimpleNamespace(
            conv_fn=[],
            conv_update=[],
            gating=[],
            recurrent=[],
            chunk=[],
            rearrange=[],
            warmup=[],
            write_ssm=[],
        )

    def module(self, name, **attrs):
        module = types.ModuleType(name)
        module.__path__ = []
        for key, value in attrs.items():
            setattr(module, key, value)
        self.monkeypatch.setitem(sys.modules, name, module)
        parent_name, _, leaf = name.rpartition(".")
        if parent_name:
            parent = sys.modules.get(parent_name)
            if isinstance(parent, types.ModuleType):
                self.monkeypatch.setattr(parent, leaf, module, raising=False)
        return module

    def _record_write(self, ssm_state, last_recurrent_state, indices):
        self.calls.write_ssm.append((ssm_state, last_recurrent_state, indices))

    def install(self):
        calls = self.calls

        def causal_conv1d_fn(
            x,
            weight,
            bias,
            activation=None,
            conv_states=None,
            has_initial_state=None,
            cache_indices=None,
            query_start_loc=None,
            metadata=None,
        ):
            calls.conv_fn.append(
                SimpleNamespace(
                    x=x,
                    weight=weight,
                    bias=bias,
                    activation=activation,
                    conv_states=conv_states,
                    has_initial_state=has_initial_state,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    metadata=metadata,
                )
            )
            return x.clone()

        def causal_conv1d_update(
            x,
            conv_state,
            weight,
            bias,
            activation,
            conv_state_indices=None,
            num_accepted_tokens=None,
            query_start_loc=None,
            max_query_len=None,
            validate_data=None,
        ):
            calls.conv_update.append(
                SimpleNamespace(
                    x=x,
                    conv_state=conv_state,
                    weight=weight,
                    bias=bias,
                    activation=activation,
                    conv_state_indices=conv_state_indices,
                    num_accepted_tokens=num_accepted_tokens,
                    query_start_loc=query_start_loc,
                    max_query_len=max_query_len,
                    validate_data=validate_data,
                )
            )
            return x.clone()

        def fused_gdn_gating(A_log, a, b, dt_bias, beta=1.0, threshold=20.0):
            g = -torch.exp(A_log.float()).reshape(
                1, 1, -1
            ) * torch.nn.functional.softplus(a.float() + dt_bias.float()).unsqueeze(0)
            beta_out = torch.sigmoid(b.float()).unsqueeze(0)
            calls.gating.append(
                SimpleNamespace(
                    A_log=A_log, a=a, b=b, dt_bias=dt_bias, g=g, beta=beta_out
                )
            )
            return g, beta_out

        def fused_recurrent(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            inplace_final_state,
            cu_seqlens,
            ssm_state_indices=None,
            num_accepted_tokens=None,
            use_qk_l2norm_in_kernel=False,
        ):
            calls.recurrent.append(
                SimpleNamespace(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    initial_state=initial_state,
                    inplace_final_state=inplace_final_state,
                    cu_seqlens=cu_seqlens,
                    ssm_state_indices=ssm_state_indices,
                    num_accepted_tokens=num_accepted_tokens,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
            )
            level = float(len(calls.recurrent))
            return torch.full_like(q, level), torch.full_like(initial_state, level)

        def chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            output_final_state,
            cu_seqlens,
            use_qk_l2norm_in_kernel=False,
        ):
            calls.chunk.append(
                SimpleNamespace(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    cu_seqlens=cu_seqlens,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
            )
            final_state = torch.full((initial_state.shape[0], HEADS, HEAD_DIM), 3.0)
            return torch.full_like(q, 3.0), final_state

        def fused_sigmoid_gating_delta_rule_update(*args, **kwargs):
            raise AssertionError("the Triton packed-decode fast path must stay off")

        def is_conv_state_dim_first():
            return self.conv_dim_first

        class QwenGatedDeltaNetAttention:
            _forward_core = _original_forward_core

        self.cls = QwenGatedDeltaNetAttention

        for name in (
            "vllm",
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.layers.mamba",
            "vllm.model_executor.layers.mamba.gdn",
        ):
            self.module(name)
        self.module(
            _GDN_MODULE,
            QwenGatedDeltaNetAttention=QwenGatedDeltaNetAttention,
            is_conv_state_dim_first=is_conv_state_dim_first,
            causal_conv1d_fn=causal_conv1d_fn,
            causal_conv1d_update=causal_conv1d_update,
            fused_post_conv_prep=lambda *a, **k: None,
        )
        for name in (
            "vllm.model_executor.layers.fla",
            "vllm.model_executor.layers.fla.ops",
        ):
            self.module(name)
        self.module(
            _FUSED_SIGMOID,
            fused_sigmoid_gating_delta_rule_update=(
                fused_sigmoid_gating_delta_rule_update
            ),
        )
        self.module(
            _FORWARD_CONTEXT,
            get_forward_context=lambda: SimpleNamespace(
                attn_metadata=self.forward_metadata
            ),
        )
        for name in (
            "vllm.v1",
            "vllm.v1.attention",
            "vllm.v1.attention.backends",
        ):
            self.module(name)
        self.module(_GDN_ATTN, GDNAttentionMetadata=_FakeGDNAttentionMetadata)

        self.module(
            _IMPL_FUSED_RECURRENT, fused_recurrent_gated_delta_rule=fused_recurrent
        )
        self.module(_IMPL_CHUNK, chunk_gated_delta_rule=chunk_gated_delta_rule)
        self.module(_IMPL_GATING, fused_gdn_gating_kunlunxin=fused_gdn_gating)
        self.monkeypatch.setattr(
            patch_forward_core, "_kunlunxin_write_ssm_cache", self._record_write
        )

        patch_forward_core.apply_ssm_patch()
        return self.cls._forward_core

    def build_self(self):
        def rearrange_mixed_qkv(x):
            self.calls.rearrange.append(x)
            return _split_qkv(x)

        conv_state = (
            torch.zeros(BLOCKS, QKV_CHANNELS, KERNEL)
            if self.conv_dim_first
            else torch.zeros(BLOCKS, KERNEL, QKV_CHANNELS)
        )
        ssm_state = torch.full((BLOCKS, HEADS, HEAD_DIM), 5.0)
        return SimpleNamespace(
            prefix="gdn",
            activation="silu",
            conv1d=SimpleNamespace(
                weight=torch.arange(QKV_CHANNELS * KERNEL, dtype=torch.float32).reshape(
                    QKV_CHANNELS, 1, KERNEL
                ),
                bias=torch.arange(QKV_CHANNELS, dtype=torch.float32),
            ),
            kv_cache=[conv_state, ssm_state],
            A_log=torch.tensor([0.1, -0.2], dtype=torch.float32),
            dt_bias=torch.tensor([0.5, -0.5], dtype=torch.float32),
            rearrange_mixed_qkv=rearrange_mixed_qkv,
            _warmup_prefill_kernels=lambda qkv: self.calls.warmup.append(qkv),
        )


def _install_paged_attention(monkeypatch, error=None):
    calls = []

    class KunlunxinPagedAttention:
        @staticmethod
        def reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping):
            calls.append((key, value, key_cache, value_cache, slot_mapping))
            if error is not None:
                raise error
            return None

    module = types.ModuleType(_IMPL_ATTENTION)
    module.KunlunxinPagedAttention = KunlunxinPagedAttention
    monkeypatch.setitem(sys.modules, _IMPL_ATTENTION, module)
    return calls


class TestWriteSsmCache:
    """``_kunlunxin_write_ssm_cache`` value layout and error handling."""

    def test_casts_flattens_and_aliases_cache(self, monkeypatch):
        calls = _install_paged_attention(monkeypatch)
        ssm_state = torch.zeros(BLOCKS, HEADS, HEAD_DIM, dtype=torch.float32)
        last_recurrent_state = torch.arange(
            4 * 2 * 2 * HEAD_DIM, dtype=torch.float64
        ).reshape(4, 2, 2, HEAD_DIM)
        indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)

        patch_forward_core._kunlunxin_write_ssm_cache(
            ssm_state, last_recurrent_state, indices
        )

        ((key, value, key_cache, value_cache, slot_mapping),) = calls
        assert key.dtype == torch.float32
        assert key.shape == (4, 4, HEAD_DIM)
        assert torch.equal(
            key, last_recurrent_state.to(torch.float32).reshape(4, 4, HEAD_DIM)
        )
        assert key_cache.shape == (BLOCKS, 1, HEADS, HEAD_DIM)
        assert (
            key_cache.untyped_storage().data_ptr()
            == ssm_state.untyped_storage().data_ptr()
        )
        assert value is None
        assert value_cache is None
        assert slot_mapping is indices

    def test_kernel_failures_propagate(self, monkeypatch):
        _install_paged_attention(monkeypatch, error=RuntimeError("cache boom"))
        ssm_state = torch.zeros(BLOCKS, HEADS, HEAD_DIM)
        last_recurrent_state = torch.zeros(2, HEADS, HEAD_DIM)
        indices = torch.tensor([0, 1], dtype=torch.int64)

        with pytest.raises(RuntimeError, match="cache boom"):
            patch_forward_core._kunlunxin_write_ssm_cache(
                ssm_state, last_recurrent_state, indices
            )


class TestApplySsmPatch:
    """Installer rebinding, logging and re-application."""

    def test_installs_forward_core_and_logs(self, monkeypatch, caplog):
        harness = _Harness(monkeypatch)

        with caplog.at_level(logging.INFO, logger=patch_forward_core.__name__):
            installed = harness.install()

        assert harness.cls._forward_core is installed
        assert installed is not _original_forward_core
        assert installed.__name__ == "_forward_core_kunlunxin"
        assert "Patched GatedDeltaNetAttention._forward_core" in caplog.text
        assert "Kunlunxin" in caplog.text

    def test_reapplying_keeps_class_patched_and_functional(self, monkeypatch):
        harness = _Harness(monkeypatch)
        first = harness.install()

        second = patch_forward_core.apply_ssm_patch()
        assert second is None
        reapplied = harness.cls._forward_core
        assert reapplied is not first
        assert reapplied.__name__ == "_forward_core_kunlunxin"

        harness.forward_metadata = None
        model = harness.build_self()
        qkv = _qkv()
        assert (
            reapplied(model, qkv, None, None, torch.zeros(PADDED, HEADS, HEAD_DIM))
            is None
        )
        assert len(harness.calls.warmup) == 1


class TestForwardCoreWarmup:
    """The ``attn_metadata is None`` short circuit."""

    def test_warmup_when_metadata_absent(self, monkeypatch):
        harness = _Harness(monkeypatch)
        harness.forward_metadata = None
        forward_core = harness.install()
        model = harness.build_self()
        qkv = _qkv()
        b = torch.zeros(PADDED, HEADS)
        a = torch.zeros(PADDED, HEADS)
        out = torch.zeros(PADDED, HEADS, HEAD_DIM)

        assert forward_core(model, qkv, b, a, out) is None

        assert len(harness.calls.warmup) == 1
        assert harness.calls.warmup[0] is qkv
        assert harness.calls.conv_fn == []
        assert harness.calls.conv_update == []
        assert torch.equal(out, torch.zeros(PADDED, HEADS, HEAD_DIM))


class TestForwardCoreDecode:
    """Decode-only paths (no spec tokens)."""

    def _run(self, monkeypatch, *, conv_dim_first):
        harness = _Harness(monkeypatch)
        harness.conv_dim_first = conv_dim_first
        start = torch.tensor([0, 2, 4], dtype=torch.int32)
        slots = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
        harness.forward_metadata = {
            "gdn": _meta(
                num_decodes=2,
                non_spec_query_start_loc=start,
                non_spec_state_indices_tensor=slots,
            )
        }
        forward_core = harness.install()
        model = harness.build_self()
        qkv = _qkv()
        b = torch.arange(PADDED * HEADS, dtype=torch.float32).reshape(PADDED, HEADS) / 7
        a = (
            torch.arange(PADDED * HEADS, dtype=torch.float32).reshape(PADDED, HEADS)
            / 11
        )
        out = torch.zeros(PADDED, HEADS, HEAD_DIM)

        forward_core(model, qkv, b, a, out)

        expected = torch.zeros(PADDED, HEADS, HEAD_DIM)
        expected[:TOKENS] = 1.0
        assert torch.equal(out, expected)
        return harness, model, qkv, a, b, out

    def test_decode_torchises_gating_and_normalizes(self, monkeypatch):
        harness, model, qkv, a, b, _out = self._run(monkeypatch, conv_dim_first=True)
        calls = harness.calls

        assert len(calls.conv_update) == 1
        update = calls.conv_update[0]
        assert update.validate_data is True
        assert update.max_query_len is None
        assert update.num_accepted_tokens is None
        assert update.query_start_loc is None
        assert torch.equal(update.x, qkv[:TOKENS])
        assert update.conv_state is model.kv_cache[0]
        assert torch.equal(
            update.conv_state_indices,
            harness.forward_metadata["gdn"].non_spec_state_indices_tensor[:TOKENS],
        )
        assert torch.equal(
            update.weight, model.conv1d.weight.view(QKV_CHANNELS, KERNEL)
        )
        assert update.bias is model.conv1d.bias
        assert update.activation == "silu"

        assert calls.gating == []
        recurrent = calls.recurrent[0]
        a_dec = a[:TOKENS]
        b_dec = b[:TOKENS]
        expected_g = (
            -torch.exp(model.A_log.float())
            * torch.nn.functional.softplus((a_dec + model.dt_bias).float())
        ).unsqueeze(0)
        expected_beta = torch.sigmoid(b_dec.float()).to(torch.bfloat16).unsqueeze(0)
        assert torch.equal(recurrent.g, expected_g)
        assert recurrent.beta.dtype == torch.bfloat16
        assert torch.equal(recurrent.beta, expected_beta)
        query, key, _value = _split_qkv(qkv[:TOKENS])
        assert torch.equal(
            recurrent.q, torch.nn.functional.normalize(query, p=2, dim=-1)
        )
        assert torch.equal(recurrent.k, torch.nn.functional.normalize(key, p=2, dim=-1))
        assert recurrent.initial_state is model.kv_cache[1]
        assert recurrent.inplace_final_state is True
        assert torch.equal(
            recurrent.cu_seqlens,
            harness.forward_metadata["gdn"].non_spec_query_start_loc[:3],
        )
        assert recurrent.ssm_state_indices is (
            harness.forward_metadata["gdn"].non_spec_state_indices_tensor
        )
        assert recurrent.num_accepted_tokens is None
        assert recurrent.use_qk_l2norm_in_kernel is False
        assert calls.chunk == []
        assert calls.write_ssm == []

    def test_decode_transposes_dim_last_conv_state(self, monkeypatch):
        harness, model, *_rest = self._run(monkeypatch, conv_dim_first=False)

        update = harness.calls.conv_update[0]
        assert model.kv_cache[0].shape == (BLOCKS, KERNEL, QKV_CHANNELS)
        assert update.conv_state.shape == (BLOCKS, QKV_CHANNELS, KERNEL)
        assert torch.equal(update.conv_state, model.kv_cache[0].transpose(-1, -2))


class TestForwardCorePrefill:
    """Prefill-only paths (chunk kernel plus SSM cache write)."""

    def test_prefill_uses_conv_fn_gating_and_chunk(self, monkeypatch):
        harness = _Harness(monkeypatch)
        start = torch.tensor([0, 2, 4], dtype=torch.int32)
        slots = torch.tensor([3, 1, 6], dtype=torch.int64)
        has_initial_state = torch.tensor([True, False, True])
        metadata = _meta(
            num_prefills=2,
            has_initial_state=has_initial_state,
            non_spec_query_start_loc=start,
            non_spec_state_indices_tensor=slots,
        )
        harness.forward_metadata = {"gdn": metadata}
        forward_core = harness.install()
        model = harness.build_self()
        qkv = _qkv()
        b = torch.arange(PADDED * HEADS, dtype=torch.float32).reshape(PADDED, HEADS) / 5
        a = (
            torch.arange(PADDED * HEADS, dtype=torch.float32).reshape(PADDED, HEADS)
            / 13
        )
        out = torch.zeros(PADDED, HEADS, HEAD_DIM)

        forward_core(model, qkv, b, a, out)

        calls = harness.calls
        assert len(calls.conv_fn) == 1
        conv = calls.conv_fn[0]
        assert torch.equal(conv.x, qkv[:TOKENS].transpose(0, 1))
        assert torch.equal(conv.weight, model.conv1d.weight.view(QKV_CHANNELS, KERNEL))
        assert conv.bias is model.conv1d.bias
        assert conv.activation == "silu"
        assert conv.conv_states is model.kv_cache[0]
        assert conv.has_initial_state is has_initial_state
        assert conv.cache_indices is slots
        assert conv.query_start_loc is start
        assert conv.metadata is metadata
        assert calls.conv_update == []

        assert len(calls.gating) == 1
        gating = calls.gating[0]
        assert torch.equal(gating.a, a[:TOKENS])
        assert torch.equal(gating.b, b[:TOKENS])
        assert gating.A_log is model.A_log
        assert gating.dt_bias is model.dt_bias

        chunk = calls.chunk[0]
        assert torch.equal(chunk.g, gating.g)
        assert torch.equal(chunk.beta, gating.beta)
        query, key, _value = _split_qkv(qkv[:TOKENS])
        assert torch.equal(chunk.q, torch.nn.functional.normalize(query, p=2, dim=-1))
        assert torch.equal(chunk.k, torch.nn.functional.normalize(key, p=2, dim=-1))
        assert chunk.output_final_state is True
        assert torch.equal(chunk.cu_seqlens, start)
        assert chunk.use_qk_l2norm_in_kernel is False
        assert chunk.initial_state.shape == (3, HEADS, HEAD_DIM)
        assert torch.equal(chunk.initial_state[0], torch.full((HEADS, HEAD_DIM), 5.0))
        assert torch.equal(chunk.initial_state[1], torch.zeros(HEADS, HEAD_DIM))
        assert torch.equal(chunk.initial_state[2], torch.full((HEADS, HEAD_DIM), 5.0))

        assert len(calls.write_ssm) == 1
        write_state, written, write_indices = calls.write_ssm[0]
        assert write_state is model.kv_cache[1]
        assert torch.equal(written, torch.full((3, HEADS, HEAD_DIM), 3.0))
        assert write_indices is slots

        expected = torch.zeros(PADDED, HEADS, HEAD_DIM)
        expected[:TOKENS] = 3.0
        assert torch.equal(out, expected)

    def test_prefill_without_initial_state_asserts(self, monkeypatch):
        harness = _Harness(monkeypatch)
        harness.forward_metadata = {
            "gdn": _meta(
                num_prefills=1,
                has_initial_state=None,
                non_spec_query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
                non_spec_state_indices_tensor=torch.tensor([0, 1]),
            )
        }
        forward_core = harness.install()
        model = harness.build_self()

        with pytest.raises(AssertionError):
            forward_core(
                model,
                _qkv(),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS, HEAD_DIM),
            )

    def test_prefill_without_state_indices_asserts(self, monkeypatch):
        harness = _Harness(monkeypatch)
        harness.forward_metadata = {
            "gdn": _meta(
                num_prefills=1,
                has_initial_state=torch.tensor([True]),
                non_spec_query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
                non_spec_state_indices_tensor=None,
            )
        }
        forward_core = harness.install()
        model = harness.build_self()

        with pytest.raises(AssertionError):
            forward_core(
                model,
                _qkv(),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS, HEAD_DIM),
            )


class TestForwardCoreSpec:
    """Speculative-decode branches and their merge layouts."""

    def test_spec_plus_prefill_merges_both_halves(self, monkeypatch):
        harness = _Harness(monkeypatch)
        spec_idx = torch.tensor([0, 2, 5], dtype=torch.int64)
        non_spec_idx = torch.tensor([1, 3, 4], dtype=torch.int64)
        spec_start = torch.tensor([0, 1, 3], dtype=torch.int32)
        non_spec_start = torch.tensor([0, 2, 3], dtype=torch.int32)
        spec_slots = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
        non_spec_slots = torch.tensor([4, 5, 6], dtype=torch.int64)
        accepted = torch.tensor([1, 2], dtype=torch.int32)
        metadata = _meta(
            num_prefills=1,
            num_decodes=1,
            num_spec_decodes=2,
            num_actual_tokens=PADDED,
            spec_sequence_masks=torch.tensor([True, False, True]),
            spec_token_indx=spec_idx,
            non_spec_token_indx=non_spec_idx,
            spec_query_start_loc=spec_start,
            non_spec_query_start_loc=non_spec_start,
            spec_state_indices_tensor=spec_slots,
            non_spec_state_indices_tensor=non_spec_slots,
            num_accepted_tokens=accepted,
            has_initial_state=torch.tensor([True, False, True]),
        )
        harness.forward_metadata = {"gdn": metadata}
        forward_core = harness.install()
        model = harness.build_self()
        qkv = _qkv()
        b = torch.arange(PADDED * HEADS, dtype=torch.float32).reshape(PADDED, HEADS) / 3
        a = (
            torch.arange(PADDED * HEADS, dtype=torch.float32).reshape(PADDED, HEADS)
            / 17
        )
        out = torch.zeros(PADDED, HEADS, HEAD_DIM)

        forward_core(model, qkv, b, a, out)

        calls = harness.calls
        spec_qkv = qkv.index_select(0, spec_idx)
        non_spec_qkv = qkv.index_select(0, non_spec_idx)
        assert len(calls.conv_update) == 1
        spec_conv = calls.conv_update[0]
        assert torch.equal(spec_conv.x, spec_qkv)
        assert spec_conv.validate_data is False
        assert spec_conv.max_query_len == 2
        assert torch.equal(spec_conv.conv_state_indices, torch.tensor([0, 2]))
        assert spec_conv.num_accepted_tokens is accepted
        assert spec_conv.query_start_loc is spec_start
        assert len(calls.conv_fn) == 1
        assert torch.equal(calls.conv_fn[0].x, non_spec_qkv.transpose(0, 1))
        assert calls.conv_fn[0].cache_indices is non_spec_slots
        assert calls.conv_fn[0].has_initial_state is metadata.has_initial_state

        assert len(calls.gating) == 2
        non_spec_gating, spec_gating = calls.gating
        assert torch.equal(non_spec_gating.a, a.index_select(0, non_spec_idx))
        assert torch.equal(non_spec_gating.b, b.index_select(0, non_spec_idx))
        assert torch.equal(spec_gating.a, a)
        assert torch.equal(spec_gating.b, b)

        assert len(calls.recurrent) == 1
        recurrent = calls.recurrent[0]
        assert torch.equal(recurrent.g, spec_gating.g.index_select(1, spec_idx))
        assert torch.equal(recurrent.beta, spec_gating.beta.index_select(1, spec_idx))
        # The spec half is passed through un-normalized (kernel-side flag off).
        query, _key, _value = _split_qkv(spec_qkv)
        assert torch.equal(recurrent.q, query)
        assert torch.equal(recurrent.cu_seqlens, spec_start[:3])
        assert recurrent.ssm_state_indices is spec_slots
        assert recurrent.num_accepted_tokens is accepted

        assert len(calls.chunk) == 1
        chunk = calls.chunk[0]
        assert torch.equal(chunk.g, non_spec_gating.g)
        assert torch.equal(chunk.cu_seqlens, non_spec_start)
        assert chunk.initial_state.shape == (3, HEADS, HEAD_DIM)
        assert torch.equal(chunk.initial_state[1], torch.zeros(HEADS, HEAD_DIM))

        assert len(calls.write_ssm) == 1
        assert calls.write_ssm[0][2] is non_spec_slots

        expected = torch.zeros(PADDED, HEADS, HEAD_DIM)
        expected[spec_idx] = 1.0
        expected[non_spec_idx] = 3.0
        assert torch.equal(out, expected)

    def test_spec_without_any_decode_writes_output_directly(self, monkeypatch):
        harness = _Harness(monkeypatch)
        spec_idx = torch.tensor([0, 2, 5], dtype=torch.int64)
        spec_start = torch.tensor([0, 1, 3], dtype=torch.int32)
        spec_slots = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
        accepted = torch.tensor([1, 2], dtype=torch.int32)
        harness.forward_metadata = {
            "gdn": _meta(
                num_actual_tokens=PADDED,
                spec_sequence_masks=torch.tensor([True, False, True]),
                spec_token_indx=spec_idx,
                non_spec_token_indx=torch.tensor([1, 3, 4], dtype=torch.int64),
                spec_query_start_loc=spec_start,
                spec_state_indices_tensor=spec_slots,
                num_accepted_tokens=accepted,
                num_spec_decodes=2,
            )
        }
        forward_core = harness.install()
        model = harness.build_self()
        qkv = _qkv()
        b = torch.zeros(PADDED, HEADS)
        a = torch.zeros(PADDED, HEADS)
        out = torch.zeros(PADDED, HEADS, HEAD_DIM)

        forward_core(model, qkv, b, a, out)

        calls = harness.calls
        assert len(calls.conv_update) == 1
        assert torch.equal(calls.conv_update[0].x, qkv)
        assert calls.conv_fn == []
        assert len(calls.gating) == 1
        assert len(calls.recurrent) == 1
        recurrent = calls.recurrent[0]
        assert torch.equal(recurrent.g, calls.gating[0].g)
        assert calls.chunk == []
        assert calls.write_ssm == []

        expected = torch.full((PADDED, HEADS, HEAD_DIM), 1.0)
        assert torch.equal(out, expected)

    def test_spec_plus_decode_runs_both_recurrent_calls(self, monkeypatch):
        harness = _Harness(monkeypatch)
        spec_idx = torch.tensor([0, 2, 5], dtype=torch.int64)
        non_spec_idx = torch.tensor([1, 3, 4], dtype=torch.int64)
        spec_start = torch.tensor([0, 1, 3], dtype=torch.int32)
        non_spec_start = torch.tensor([0, 2, 3], dtype=torch.int32)
        spec_slots = torch.tensor([[0, 1], [2, 3]], dtype=torch.int64)
        non_spec_slots = torch.tensor([4, 5, 6], dtype=torch.int64)
        accepted = torch.tensor([1, 2], dtype=torch.int32)
        harness.forward_metadata = {
            "gdn": _meta(
                num_decodes=1,
                num_spec_decodes=2,
                num_actual_tokens=PADDED,
                spec_sequence_masks=torch.tensor([True, False, True]),
                spec_token_indx=spec_idx,
                non_spec_token_indx=non_spec_idx,
                spec_query_start_loc=spec_start,
                non_spec_query_start_loc=non_spec_start,
                spec_state_indices_tensor=spec_slots,
                non_spec_state_indices_tensor=non_spec_slots,
                num_accepted_tokens=accepted,
            )
        }
        forward_core = harness.install()
        model = harness.build_self()
        qkv = _qkv()
        b = torch.arange(PADDED * HEADS, dtype=torch.float32).reshape(PADDED, HEADS) / 9
        a = (
            torch.arange(PADDED * HEADS, dtype=torch.float32).reshape(PADDED, HEADS)
            / 19
        )
        out = torch.zeros(PADDED, HEADS, HEAD_DIM)

        forward_core(model, qkv, b, a, out)

        calls = harness.calls
        assert len(calls.conv_update) == 2
        spec_conv, decode_conv = calls.conv_update
        assert spec_conv.validate_data is False
        assert decode_conv.validate_data is True
        assert torch.equal(decode_conv.conv_state_indices, non_spec_slots)
        assert calls.conv_fn == []
        assert len(calls.gating) == 1
        assert torch.equal(calls.gating[0].a, a)
        assert torch.equal(calls.gating[0].b, b)

        assert len(calls.recurrent) == 2
        spec_recurrent, decode_recurrent = calls.recurrent
        assert torch.equal(spec_recurrent.g, calls.gating[0].g)
        assert torch.equal(spec_recurrent.beta, calls.gating[0].beta)
        assert spec_recurrent.num_accepted_tokens is accepted
        assert decode_recurrent.num_accepted_tokens is None
        assert decode_recurrent.ssm_state_indices is non_spec_slots
        assert torch.equal(decode_recurrent.cu_seqlens, non_spec_start[:2])
        a_dec = a.index_select(0, non_spec_idx)
        b_dec = b.index_select(0, non_spec_idx)
        expected_g = (
            -torch.exp(model.A_log.float())
            * torch.nn.functional.softplus((a_dec + model.dt_bias).float())
        ).unsqueeze(0)
        expected_beta = torch.sigmoid(b_dec.float()).to(torch.bfloat16).unsqueeze(0)
        assert torch.equal(decode_recurrent.g, expected_g)
        assert decode_recurrent.beta.dtype == torch.bfloat16
        assert torch.equal(decode_recurrent.beta, expected_beta)

        assert calls.chunk == []
        assert calls.write_ssm == []
        expected = torch.zeros(PADDED, HEADS, HEAD_DIM)
        expected[spec_idx] = 1.0
        expected[non_spec_idx] = 2.0
        assert torch.equal(out, expected)


class TestForwardCoreGuards:
    """The assertion rails around metadata lookup."""

    def _model_and_core(self, monkeypatch, metadata):
        harness = _Harness(monkeypatch)
        harness.forward_metadata = metadata
        forward_core = harness.install()
        model = harness.build_self()
        return forward_core, model

    def test_metadata_must_be_a_dict(self, monkeypatch):
        forward_core, model = self._model_and_core(monkeypatch, "not-a-dict")

        with pytest.raises(AssertionError):
            forward_core(
                model,
                _qkv(),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS, HEAD_DIM),
            )

    def test_metadata_must_be_gdn_metadata(self, monkeypatch):
        forward_core, model = self._model_and_core(monkeypatch, {"gdn": object()})

        with pytest.raises(AssertionError):
            forward_core(
                model,
                _qkv(),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS, HEAD_DIM),
            )

    def test_spec_path_requires_state_indices(self, monkeypatch):
        metadata = {
            "gdn": _meta(
                num_prefills=1,
                spec_sequence_masks=torch.tensor([True]),
                spec_token_indx=torch.tensor([0]),
                non_spec_token_indx=torch.tensor([1]),
                spec_query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                spec_state_indices_tensor=None,
            )
        }
        forward_core, model = self._model_and_core(monkeypatch, metadata)

        with pytest.raises(AssertionError):
            forward_core(
                model,
                _qkv(),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS),
                torch.zeros(PADDED, HEADS, HEAD_DIM),
            )
