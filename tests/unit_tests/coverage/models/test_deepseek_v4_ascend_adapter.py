# Copyright 2026 BAAI. All rights reserved.
"""CPU tests for ``vllm_fl/models/deepseek_v4.py`` (Ascend 910C adapter).

The module imports a wide vLLM surface at import time (the upstream V4
attention classes, sparse-MLA and sparse-SWA backends, the XPU model base);
none of that is installed on the CPU host. The production source is loaded
under a fabricated ``vllm`` graph (the loader-restore idiom of the models
suite) so the real adapter logic executes:

* ``_validate_short_context_attention`` — the compress-ratio allowlist, the
  max_model_len bound (min(sliding_window, 128)) and the C4A index_topk
  fit requirement;
* ``_cache_rows`` / ``_store_cache_rows`` — logical row <-> slot mapping
  over non-contiguous pages, and their shape guards;
* ``DeepseekV4FLAttention`` numeric paths with independent oracles:
  the RMS-normalised input projections in ``forward``, the qnorm + cache
  insert, ``forward_mqa``'s full softmax-over-history attention with an
  attention sink, and ``_o_proj``'s inverse-rope + two-stage projection;
* the backend class surface (names, builder classes, capability gates);
* ``_install_hc_head_fallback`` — the HCHeadOp forward_native replacement
  and its idempotence marker;
* ``DeepseekV4ForCausalLM.__init__`` — validation runs before the base.

Every numeric assertion is checked against a plain-PyTorch oracle written
independently of the production code path.
"""

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _ROOT / "vllm_fl" / "models" / "deepseek_v4.py"
_MODULE_NAME = "fl_cov_deepseek_v4_under_test"


def _leaf(name, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _pkg(name, **attrs):
    module = _leaf(name, **attrs)
    module.__path__ = []
    return module


class _UpstreamAttention:
    """Stub of vllm.models.deepseek_v4.attention.DeepseekV4Attention."""

    def __init__(self, *args, **kwargs):
        self.init_args = (args, kwargs)


class _XpuForCausalLM:
    """Stub of the XPU model base the FL class extends."""

    def __init__(self, *, vllm_config, prefix=""):
        self.vllm_config = vllm_config
        self.prefix = prefix
        self.base_constructed = True


def _install_graph(monkeypatch):
    """Fabricate the vllm graph deepseek_v4.py reads at import time."""
    platform_state = SimpleNamespace(device_type="cpu", vendor_name=None)
    modules = {
        "vllm": _pkg("vllm"),
        "vllm.forward_context": _leaf(
            "vllm.forward_context",
            get_forward_context=lambda: _forward_context_state,
        ),
        "vllm.models": _pkg("vllm.models"),
        "vllm.models.deepseek_v4": _pkg("vllm.models.deepseek_v4"),
        "vllm.models.deepseek_v4.attention": _leaf(
            "vllm.models.deepseek_v4.attention",
            DeepseekV4Attention=_UpstreamAttention,
        ),
        "vllm.models.deepseek_v4.sparse_mla": _leaf(
            "vllm.models.deepseek_v4.sparse_mla",
            DeepseekV4FlashMLAMetadata=type("FlashMLAMetadata", (), {}),
            DeepseekV4SparseMLABackend=type("SparseMLABackend", (), {}),
            DeepseekV4SparseMLAMetadataBuilder=type("SparseMLABuilder", (), {}),
        ),
        "vllm.platforms": _leaf("vllm.platforms", current_platform=platform_state),
        # The npu branch of the module installs the HC head fallback, which
        # imports vllm.model_executor.layers.mhc (itself a no-op there: no
        # HCHeadOp attribute is set on the leaf, the ImportError branch of
        # _install_hc_head_fallback is never taken because the module
        # succeeds with an attribute error caught by the try/except).
        "vllm.model_executor": _pkg("vllm.model_executor"),
        "vllm.model_executor.layers": _pkg("vllm.model_executor.layers"),
        "vllm.model_executor.layers.mhc": _leaf(
            "vllm.model_executor.layers.mhc", HCHeadOp=type("HCHeadOp", (), {})
        ),
        "vllm.v1": _pkg("vllm.v1"),
        "vllm.v1.attention": _pkg("vllm.v1.attention"),
        "vllm.v1.attention.backends": _pkg("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.mla": _pkg("vllm.v1.attention.backends.mla"),
        "vllm.v1.attention.backends.mla.sparse_swa": _leaf(
            "vllm.v1.attention.backends.mla.sparse_swa",
            DeepseekSparseSWABackend=type("SWABackend", (), {}),
            DeepseekSparseSWAMetadata=type("SWAMetadata", (), {}),
            DeepseekSparseSWAMetadataBuilder=type("SWABuilder", (), {}),
        ),
        "vllm.models.deepseek_v4.xpu": _pkg("vllm.models.deepseek_v4.xpu"),
        "vllm.models.deepseek_v4.xpu.model": _leaf(
            "vllm.models.deepseek_v4.xpu.model",
            DeepseekV4ForCausalLM=_XpuForCausalLM,
            DeepseekV4XPUAttention=_UpstreamAttention,
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return modules, platform_state


class _ForwardContextState:
    """Mutable forward-context double the stub get_forward_context reads."""

    def __init__(self):
        self.attn_metadata = {}


_forward_context_state = _ForwardContextState()


@pytest.fixture
def dsv4(monkeypatch):
    """Load the real deepseek_v4.py source under the fabricated vllm graph."""
    modules, platform_state = _install_graph(monkeypatch)
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _MODULE_NAME, module)
    spec.loader.exec_module(module)
    _forward_context_state.attn_metadata = {}
    module._forward_context_state = _forward_context_state
    return SimpleNamespace(module=module, platform=platform_state)


# ---------------------------------------------------------------------------
# _validate_short_context_attention
# ---------------------------------------------------------------------------


def _config(
    compress_ratios=(0,),
    num_hidden_layers=1,
    sliding_window=256,
    max_model_len=128,
    index_topk=64,
):
    hf_config = SimpleNamespace(
        compress_ratios=list(compress_ratios),
        num_hidden_layers=num_hidden_layers,
        sliding_window=sliding_window,
        index_topk=index_topk,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, max_model_len=max_model_len),
    )


class TestValidateShortContext:
    def test_supported_ratios_pass(self, dsv4):
        """Ratios 0/1/4/128 within bounds are admitted."""
        config = _config(compress_ratios=(0, 1, 4, 128), num_hidden_layers=4)
        dsv4.module._validate_short_context_attention(config)  # no raise

    def test_unsupported_ratio_rejected(self, dsv4):
        """A ratio outside {0,1,4,128} names the offending layer."""
        config = _config(compress_ratios=(0, 8), num_hidden_layers=2)
        with pytest.raises(NotImplementedError, match="layer 1 compress_ratio=8"):
            dsv4.module._validate_short_context_attention(config)

    def test_layer_count_limits_ratio_scan(self, dsv4):
        """Only the first num_hidden_layers ratios are validated."""
        config = _config(compress_ratios=(0, 8, 8), num_hidden_layers=1)
        dsv4.module._validate_short_context_attention(config)  # no raise

    @pytest.mark.parametrize(
        ("max_len", "window", "ok"),
        [(128, 256, True), (64, 64, True), (129, 256, False), (128, 64, False)],
    )
    def test_max_model_len_bound(self, dsv4, max_len, window, ok):
        """max_model_len must be <= min(sliding_window, 128)."""
        config = _config(max_model_len=max_len, sliding_window=window)
        if ok:
            dsv4.module._validate_short_context_attention(config)
        else:
            with pytest.raises(ValueError, match="supports max_model_len"):
                dsv4.module._validate_short_context_attention(config)

    def test_c4a_index_topk_fit(self, dsv4):
        """Ratio-4 layers require (max_len+3)//4 <= index_topk."""
        config = _config(compress_ratios=(4,), max_model_len=128, index_topk=31)
        with pytest.raises(NotImplementedError, match="index_topk"):
            dsv4.module._validate_short_context_attention(config)

    def test_c4a_index_topk_exact_boundary(self, dsv4):
        """(max_len+3)//4 == index_topk exactly is admitted."""
        config = _config(compress_ratios=(4,), max_model_len=128, index_topk=32)
        dsv4.module._validate_short_context_attention(config)  # no raise


# ---------------------------------------------------------------------------
# _cache_rows / _store_cache_rows
# ---------------------------------------------------------------------------


class TestCacheRows:
    def test_read_scatters_slots_across_pages(self, dsv4):
        """Slot (page, row) decomposition reads rows from their own pages."""
        cache = torch.arange(24).float().reshape(2, 4, 3)  # 2 pages, 4 rows
        slots = torch.tensor([0, 5, 7])
        rows = dsv4.module._cache_rows(cache, slots, 4)
        # Independent oracle: page = slot // 4, row = slot % 4.
        expected = torch.stack([cache[0, 0], cache[1, 1], cache[1, 3]])
        assert slots.tolist() == [0, 5, 7]  # within the 2-page cache
        torch.testing.assert_close(rows, expected)

    def test_write_scatters_rows_across_pages(self, dsv4):
        """Writes land in each slot's own page/row, cast to the cache dtype."""
        cache = torch.zeros(2, 4, 3, dtype=torch.float16)
        slots = torch.tensor([1, 6])
        rows = torch.ones(2, 3, dtype=torch.float32) * 3.0
        dsv4.module._store_cache_rows(cache, slots, rows, 4)
        torch.testing.assert_close(
            cache[0, 1], torch.full((3,), 3.0, dtype=torch.float16)
        )
        torch.testing.assert_close(
            cache[1, 2], torch.full((3,), 3.0, dtype=torch.float16)
        )
        assert cache.sum() == 18.0  # exactly the two written rows

    @pytest.mark.parametrize(
        ("shape", "block_size"),
        [((2, 3, 4), 4), ((4, 3), 4)],
    )
    def test_shape_guards(self, dsv4, shape, block_size):
        """The cache must be 3-D with dim 1 equal to the block size."""
        cache = torch.zeros(*shape)
        with pytest.raises(ValueError, match="Unexpected DeepSeek-V4 KV cache shape"):
            dsv4.module._cache_rows(cache, torch.tensor([0]), block_size)
        with pytest.raises(ValueError, match="Unexpected DeepSeek-V4 KV cache shape"):
            dsv4.module._store_cache_rows(cache, torch.tensor([0]), cache, block_size)

    def test_matching_shape_is_accepted(self, dsv4):
        """A conforming cache reads without error."""
        cache = torch.zeros(2, 4, 3)
        rows = dsv4.module._cache_rows(cache, torch.tensor([0]), 4)
        assert rows.shape == (1, 3)


# ---------------------------------------------------------------------------
# Backend class surface
# ---------------------------------------------------------------------------


class TestBackendSurface:
    def test_swa_backend_names(self, dsv4):
        assert dsv4.module.DeepseekV4FLSWABackend.get_name() == (
            "FL_ASCEND_V4_BF16_SWA_CACHE"
        )
        assert dsv4.module.DeepseekV4FLSWABackend.get_builder_cls() is (
            dsv4.module.DeepseekV4FLMetadataBuilder
        )

    def test_mla_backend_names(self, dsv4):
        assert dsv4.module.DeepseekV4FLBackend.get_name() == "FL_ASCEND_V4_BF16_SWA"
        assert dsv4.module.DeepseekV4FLBackend.get_builder_cls() is (
            dsv4.module.DeepseekV4SparseMLAMetadataBuilder
        )

    def test_capability_and_dtype_gates(self, dsv4):
        assert dsv4.module.DeepseekV4FLBackend.supports_compute_capability(0) is True
        assert (
            dsv4.module.DeepseekV4FLBackend.supports_compute_capability((10, 0)) is True
        )
        assert dsv4.module.DeepseekV4FLBackend.supported_kv_cache_dtypes == ["auto"]

    def test_metadata_builder_tile_scheduler(self, dsv4):
        """The SWA metadata builder returns the triple-None scheduler."""
        builder = dsv4.module.DeepseekV4FLMetadataBuilder.__new__(
            dsv4.module.DeepseekV4FLMetadataBuilder
        )
        assert builder.build_tile_scheduler(7) == {
            "swaonly": None,
            "c4a": None,
            "c128a": None,
        }

    def test_get_padded_num_q_heads_is_identity(self, dsv4):
        assert dsv4.module.DeepseekV4FLAttention.get_padded_num_q_heads(37) == 37


# ---------------------------------------------------------------------------
# DeepseekV4FLAttention numeric paths
# ---------------------------------------------------------------------------


class _RotaryEmb:
    """Identity-free rotary double: rotates nothing, records calls.

    The production code applies rope through ``forward_native``; a pass-
    through double keeps the numeric oracles to RMS norm + attention while
    still exercising the real call sites and the cache write paths.
    """

    def __init__(self):
        self.calls = []

    def forward_native(self, positions, q, kv=None, inverse=False):
        self.calls.append(("inverse" if inverse else "forward", positions))
        if inverse:
            return q, None
        if kv is None:
            return q, None
        return q, kv


class _Norm:
    def __init__(self, weight):
        self.weight = weight


def _attention_self(
    module,
    head_dim=4,
    q_lora_rank=6,
    n_local_heads=2,
    padded_heads=2,
    window_size=4,
    compress_ratio=1,
    eps=1e-6,
    scale=0.25,
    max_model_len=16,
    num_kv_heads=2,
):
    """Build a DeepseekV4FLAttention double with CPU-friendly fields."""
    self = object.__new__(module.DeepseekV4FLAttention)
    self.head_dim = head_dim
    self.q_lora_rank = q_lora_rank
    self.n_local_heads = n_local_heads
    self.padded_heads = padded_heads
    self.window_size = window_size
    self.compress_ratio = compress_ratio
    self.eps = eps
    self.scale = scale
    self.max_model_len = max_model_len
    self.n_local_groups = 1
    self.rotary_emb = _RotaryEmb()
    self.q_norm = _Norm(torch.ones(q_lora_rank))
    self.kv_norm = _Norm(torch.ones(head_dim))
    self.compressor = None
    self.indexer = None
    self.topk_indices_buffer = None
    self.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=None)
    self.kv_cache = None
    self.prefix = "c4a"
    self.attn_sink = torch.zeros(n_local_heads)
    return self


class TestFusedQnormRopeKvInsert:
    def test_non_dict_metadata_returns_q(self, dsv4):
        """Without a metadata dict (profiling) q is returned unchanged."""
        module = dsv4.module
        attn = _attention_self(module)
        q = torch.ones(3, 2, 4)
        result = attn._fused_qnorm_rope_kv_insert(q, torch.zeros(3, 4), None, None)
        torch.testing.assert_close(result, q)

    def test_qnorm_and_cache_insert(self, dsv4):
        """q is RMS-normalised; rotated kv rows land at their slots."""
        module = dsv4.module
        attn = _attention_self(module, eps=0.0)
        cache = torch.zeros(4, 2, 4)  # block_size=2, head_dim=4
        attn.swa_cache_layer.kv_cache = cache
        metadata = SimpleNamespace(slot_mapping=torch.tensor([0, 3, -1]), block_size=2)
        q = torch.full((3, 2, 4), 2.0)
        kv = torch.arange(12.0).reshape(3, 4)
        result = attn._fused_qnorm_rope_kv_insert(
            q, kv, torch.tensor([0, 1, 2]), {"swa": metadata}
        )
        # RMS norm with eps=0: q / rms(q) per row of the last dim.
        rms = torch.rsqrt(q.float().pow(2).mean(-1, keepdim=True))
        torch.testing.assert_close(result, q * rms.to(q.dtype))
        # slots 0 and 3 are valid; slot -1 is skipped.
        torch.testing.assert_close(cache[0, 0], kv[0])
        torch.testing.assert_close(cache[1, 1], kv[1])
        assert cache[2].sum() == 0
        assert cache[3].sum() == 0
        assert cache[0, 1].sum() == 0


class TestForwardMqa:
    def _run(self, dsv4, positions, history_rows, window_size, sink=None):
        """Drive forward_mqa with a one-request SWA history and an oracle."""
        module = dsv4.module
        num_tokens = positions.shape[0]
        head_dim, heads = 4, 2
        block_size = 2
        attn = _attention_self(
            module,
            window_size=window_size,
            scale=0.25,
            head_dim=head_dim,
            n_local_heads=heads,
        )
        cache = history_rows.reshape(-1, block_size, head_dim).contiguous()
        attn.swa_cache_layer.kv_cache = cache
        if sink is not None:
            attn.attn_sink = sink

        num_pages = cache.shape[0]
        block_table = torch.arange(num_pages, dtype=torch.long).reshape(1, -1)
        token_to_req = torch.zeros(num_tokens, dtype=torch.long)
        metadata = SimpleNamespace(
            slot_mapping=torch.zeros(num_tokens, dtype=torch.long),
            block_size=block_size,
            block_table=block_table,
            token_to_req_indices=token_to_req,
        )
        _forward_context_state.attn_metadata = {"swa": metadata}

        q = torch.randn(num_tokens, heads, head_dim)
        output = torch.zeros(num_tokens, heads, head_dim)
        attn.forward_mqa(q, torch.zeros(1), positions, output)
        return attn, q, output, metadata

    def _oracle(self, q_head, rows, scale, sink=0.0):
        """Explicit softmax(-with-sink) oracle for one query head."""
        scores = (q_head @ rows.T) * scale
        joint_max = max(scores.max().item(), sink)
        weights = torch.exp(scores - joint_max)
        denom = weights.sum() + math.exp(sink - joint_max)
        return (weights @ rows) / denom

    def test_softmax_attention_with_independent_oracle(self, dsv4):
        """Scores over the full window match an explicit softmax oracle."""
        positions = torch.tensor([3])
        history = torch.randn(4, 4)  # 2 pages of 2 rows x head_dim
        attn, q, output, _ = self._run(dsv4, positions, history, window_size=4)
        # Oracle: window covers positions 0..3; all four rows valid; one
        # independent softmax per query head.
        expected = torch.stack(
            [
                self._oracle(q[0, h].float(), history.float(), 0.25)
                for h in range(q.shape[1])
            ]
        )
        torch.testing.assert_close(output[0], expected, rtol=1e-5, atol=1e-6)

    def test_window_masks_early_positions(self, dsv4):
        """Position 1 with window 4 sees only positions 0 and 1."""
        positions = torch.tensor([1])
        history = torch.randn(4, 4)
        attn, q, output, _ = self._run(dsv4, positions, history, window_size=4)
        rows = history[:2]
        expected = torch.stack(
            [
                self._oracle(q[0, h].float(), rows.float(), 0.25)
                for h in range(q.shape[1])
            ]
        )
        torch.testing.assert_close(output[0], expected, rtol=1e-5, atol=1e-6)

    def test_non_dict_metadata_zeroes_output(self, dsv4):
        """Profiling runs (no metadata dict) zero the output buffer."""
        module = dsv4.module
        attn = _attention_self(module)
        output = torch.full((1, 2, 4), 7.0)
        _forward_context_state.attn_metadata = None
        attn.forward_mqa(torch.ones(1, 2, 4), torch.zeros(1), torch.tensor([0]), output)
        torch.testing.assert_close(output, torch.zeros_like(output))

    def test_sink_adds_uniform_prior(self, dsv4):
        """A nonzero attention sink blends the softmax with the sink prior.

        The sink participates in the joint max, so the blend is
        exp(score - joint_max) / (sum exp(score - joint_max) +
        exp(sink - joint_max)) — not a plain post-hoc mixture.
        """
        positions = torch.tensor([3])
        history = torch.randn(4, 4)
        attn, q, output, _ = self._run(
            dsv4, positions, history, window_size=4, sink=torch.tensor([2.0])
        )
        expected = torch.stack(
            [
                self._oracle(q[0, h].float(), history.float(), 0.25, sink=2.0)
                for h in range(q.shape[1])
            ]
        )
        torch.testing.assert_close(output[0], expected, rtol=1e-5, atol=1e-6)


class TestOProj:
    def test_inverse_rope_and_projection(self, dsv4):
        """_o_proj applies the inverse rope then the two projections."""
        module = dsv4.module
        attn = _attention_self(module)
        calls = []
        attn.wo_a = lambda z: (calls.append(("wo_a", z.shape)), z * 2.0)[1]
        attn.wo_b = lambda z: (calls.append(("wo_b", z.shape)), z + 1.0)[1]
        o = torch.ones(2, 3, 4)
        result = attn._o_proj(o, torch.tensor([0, 1]))
        assert calls == [("wo_a", (2, 12)), ("wo_b", (2, 12))]
        torch.testing.assert_close(result, torch.full((2, 12), 3.0))

    def test_multiple_groups_rejected(self, dsv4):
        module = dsv4.module
        attn = _attention_self(module)
        attn.n_local_groups = 2
        with pytest.raises(ValueError, match="one group per TP rank"):
            attn._o_proj(torch.ones(1, 4), torch.tensor([0]))


class TestForward:
    def _self_with_gemm(self, dsv4, compressor=None):
        module = dsv4.module
        attn = _attention_self(module, q_lora_rank=6, head_dim=4, eps=0.0)
        attn.n_local_heads = 2
        attn.padded_heads = 2

        # A deterministic GEMM: identity-scale matrices so the oracle is
        # exactly computable.
        attn._fused_wqa_wkv_gemm = lambda h: h @ torch.eye(10)
        attn.wq_b = lambda qr: qr @ torch.eye(6)
        if compressor is not None:
            attn.compressor = compressor
        return attn

    def test_forward_rms_normalizes_projections(self, dsv4):
        """qr/kv are RMS-normalised before the attention dispatch."""
        attn = self._self_with_gemm(dsv4)
        hidden = torch.randn(2, 10)
        seen = {}

        def fake_prepare(hidden_states, qr, kv, kv_score, ikv, iw, positions, out):
            seen["qr"], seen["kv"] = qr.clone(), kv.clone()

        attn._prepare_and_attn_fn = fake_prepare
        attn._o_proj = lambda o, positions: o.sum(dim=(1, 2))
        result = attn.forward(torch.tensor([0, 1]), hidden)
        # Identity GEMM: qr_kv == hidden; split at 6.
        qr_expected = hidden[:, :6].float()
        kv_expected = hidden[:, 6:].float()
        qr_rms = torch.rsqrt(qr_expected.pow(2).mean(-1, keepdim=True))
        kv_rms = torch.rsqrt(kv_expected.pow(2).mean(-1, keepdim=True))
        torch.testing.assert_close(
            seen["qr"], qr_expected * qr_rms, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            seen["kv"], kv_expected * kv_rms, rtol=1e-5, atol=1e-6
        )
        assert result.shape == (2,)

    def test_forward_compressor_projected_in_fp32(self, dsv4):
        """With a compressor the score projection runs in float32."""
        weight = torch.randn(8, 10, dtype=torch.float16)
        compressor = SimpleNamespace(
            fused_wkv_wgate=SimpleNamespace(weight=weight),
            state_cache=SimpleNamespace(prefix="state", kv_cache=None),
            norm=_Norm(torch.ones(4)),
            ape=torch.zeros(4),
        )
        attn = self._self_with_gemm(dsv4, compressor=compressor)
        hidden = torch.randn(2, 10)
        seen = {}
        attn._prepare_and_attn_fn = lambda *args: seen.update(kv_score=args[3].clone())
        attn._compress_kv_bf16 = lambda score, positions: None
        attn._o_proj = lambda o, positions: o.sum(dim=(1, 2))
        attn.forward(torch.tensor([0, 1]), hidden)
        # Oracle: float32 mm of hidden with the fp16 weight.
        expected = hidden.float() @ weight.float().T
        torch.testing.assert_close(seen["kv_score"], expected, rtol=1e-4, atol=1e-5)


class TestPrepareAndAttn:
    def test_c4a_fills_topk_buffer(self, dsv4):
        """compress_ratio=4 fills the candidate buffer with a valid prefix."""
        module = dsv4.module
        attn = _attention_self(module, compress_ratio=4)
        buffer = torch.zeros(2, 8, dtype=torch.int32)
        attn.topk_indices_buffer = buffer
        attn.indexer = SimpleNamespace(topk_tokens=8)
        attn.wq_b = lambda qr: qr.repeat(1, 8)  # 6 -> 48 = 12 heads x 4 dim
        attn._fused_qnorm_rope_kv_insert = lambda q, kv, pos, meta: q
        attn.forward_mqa = lambda q, kv, pos, out: None

        qr = torch.randn(2, 6)
        attn._prepare_and_attn(
            None,
            qr,
            torch.zeros(2, 4),
            None,
            None,
            None,
            torch.tensor([0, 3]),
            torch.zeros(2, 2, 4),
        )
        # positions (0,3): candidates < (pos+1)//4 → 0 and 1 valid entries
        # (position 0 has not yet completed its first compressed group).
        assert buffer[0].tolist() == [-1, -1, -1, -1, -1, -1, -1, -1]
        assert buffer[1].tolist() == [0, -1, -1, -1, -1, -1, -1, -1]


# ---------------------------------------------------------------------------
# Constructor validation and the HC head fallback
# ---------------------------------------------------------------------------


class TestConstructor:
    def test_attention_init_validates_context(self, dsv4, monkeypatch):
        """The FL attention constructor runs the context validation and the
        cuda.Event swap restores the original symbol."""
        module = dsv4.module
        validated = []
        monkeypatch.setattr(
            module,
            "_validate_short_context_attention",
            lambda cfg: validated.append(cfg),
        )
        # torch.cuda.Event is swapped for torch.npu.Event around the base
        # construction. There is no torch.npu on CPU builds; a stand-in keeps
        # the swap itself from failing, and the finally must restore it.
        sentinel = object()
        monkeypatch.setattr(
            torch, "npu", SimpleNamespace(Event=sentinel), raising=False
        )
        original_event = torch.cuda.Event
        config = _config()
        module.DeepseekV4FLAttention(vllm_config=config, hidden_size=8)
        assert validated == [config]
        # The finally block restored the real cuda.Event.
        assert torch.cuda.Event is original_event

    def test_causal_lm_init_validates_context(self, dsv4, monkeypatch):
        """DeepseekV4ForCausalLM validates before the base constructor."""
        module = dsv4.module
        validated = []
        monkeypatch.setattr(
            module,
            "_validate_short_context_attention",
            lambda cfg: validated.append(cfg),
        )
        config = _config()
        model = module.DeepseekV4ForCausalLM(vllm_config=config, prefix="m")
        assert validated == [config]
        assert model.base_constructed is True
        assert model.prefix == "m"


class TestHcHeadFallback:
    def _hc_head_op(self):
        """A fresh HCHeadOp-like namespace with a recording forward_native."""

        class HCHeadOp:
            def forward_native(self, *args, **kwargs):
                return ("original", args)

        return HCHeadOp

    def test_installs_forward_native(self, dsv4, monkeypatch):
        """The fallback replaces forward_native on the HCHeadOp class."""
        module = dsv4.module
        HCHeadOp = self._hc_head_op()
        mhc = ModuleType("vllm.model_executor.layers.mhc")
        mhc.HCHeadOp = HCHeadOp
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.mhc", mhc)
        calls = []

        def fake_kernel(*args, **kwargs):
            calls.append((args, kwargs))

        flaggems = ModuleType("flaggems_vllm")
        flaggems.hc_head_fused_kernel = fake_kernel
        monkeypatch.setitem(sys.modules, "flaggems_vllm", flaggems)

        module._install_hc_head_fallback()
        assert HCHeadOp.forward_native is not None
        assert getattr(HCHeadOp, "_vllm_fl_ascend", False) is True

        # Drive the installed body: shape [B, mult, hidden] flattens.
        hc = HCHeadOp()
        hc.forward_native(
            torch.zeros(2, 3, 4),  # hidden_states
            object(),  # hc_fn
            1.0,  # hc_scale
            0.0,  # hc_base
            1e-6,  # rms_norm_eps
            1e-6,  # hc_eps
        )
        (args, _) = calls[-1]
        flat = args[0]
        assert flat.shape == (2, 3, 4)  # reshape(-1, mult=3, hidden=4)
        # Positional contract: (flat, hc_fn, hc_scale, hc_base, out,
        # hidden_size, rms_norm_eps, hc_eps, hc_mult).
        assert args[5] == 4  # hidden_size
        assert args[8] == 3  # hc_mult

    def test_idempotent_marker(self, dsv4, monkeypatch):
        """A second install is a no-op (the marker short-circuits)."""
        module = dsv4.module
        HCHeadOp = self._hc_head_op()
        mhc = ModuleType("vllm.model_executor.layers.mhc")
        mhc.HCHeadOp = HCHeadOp
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.mhc", mhc)
        module._install_hc_head_fallback()
        first = HCHeadOp.forward_native
        module._install_hc_head_fallback()
        assert HCHeadOp.forward_native is first

    def test_npu_platform_swaps_xpu_attention(self, dsv4, monkeypatch):
        """On npu platforms the XPU model's attention is swapped in."""
        modules, platform_state = _install_graph(monkeypatch)
        platform_state.device_type = "npu"
        spec = importlib.util.spec_from_file_location(_MODULE_NAME + "_npu", _SOURCE)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, _MODULE_NAME + "_npu", module)
        monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=object), raising=False)
        try:
            spec.loader.exec_module(module)
            xpu_model = sys.modules["vllm.models.deepseek_v4.xpu.model"]
            assert xpu_model.DeepseekV4XPUAttention is module.DeepseekV4FLAttention
        finally:
            platform_state.device_type = "cpu"
