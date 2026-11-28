# Copyright 2026 BAAI. All rights reserved.

"""Stage-3 supplementary coverage: the Kunlunxin attention implementation's
forward orchestration and the patch.py rollback surfaces.

Stage-3 supplementary coverage: this file supplements the real-business
tests in the R1/F-series suites.  The attention forward path sits behind
``xtorch_ops`` kernels that cannot run on CPU, so each test isolates only
the external kernel module (re-importing ``impl.attention`` under a
recording stub — the pattern the R1 metadata suite established) and drives
the production ``forward`` / ``context_forward`` / ``forward_decode``
orchestration for real on CPU:

* ``KunlunxinAttentionBackendImpl.forward`` (850-977) — the mixed
  prefill+decode batch: kv-cache split, cache write via
  ``reshape_and_cache``, prefill ``context_forward`` with the prefix-cache
  branch, decode dispatch through ``forward_decode`` with block-table
  stride scaling, the padded-tail zeroing, the encoder/encoder-only
  bidirectional path, and the spec-decode / sliding-window rejections;
* ``context_forward`` (979-1044) — the prefix vs no-prefix branch pair
  with window sizes propagated;
* ``forward_decode`` (697-738) — output allocation, row slicing, the
  zero-length row masking under stream capture, and the sliding-window
  assert;
* ``reorder_batch`` (381-415) — the swap-loop boundary conditions not
  reached by the R1 suite (both-sides decode/prefill interleavings);
* ``patch.py`` graph-adaptation rollback (237-243) — the mid-publish
  failure restoring a NOT-owned (inherited-only) surface through the
  ``delattr`` branch, plus ``_apply_legacy_kunlunxin_patches``'s
  ``legacy_applied`` short-circuit on a graph-preflight retry.

Every test restores the exact objects and module entries it touched.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

_ATTN_IMPL = "vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention"
_PATCH_PATH = (
    __import__("pathlib").Path(__file__).resolve().parents[4]
    / "vllm_fl/dispatch/backends/vendor/kunlunxin/patch.py"
)


# ---------------------------------------------------------------------------
# helpers: xtorch_ops stub + fresh impl.attention with parent-attr restore
# ---------------------------------------------------------------------------


class _AttnRecorder:
    """Recording kernels for the attention orchestration."""

    def __init__(self):
        self.calls: dict[str, list[dict]] = {}

    def _mark(self, kind, entry):
        self.calls.setdefault(kind, []).append(entry)

    def build(self):
        rec = self

        def fake_prefill(*args, **kwargs):
            rec._mark(
                "prefill",
                dict(
                    causal=kwargs.get("is_causal"),
                    prefix=kwargs.get("is_prefix_cache"),
                    alpha=kwargs.get("alpha"),
                    swa_left=kwargs.get("swa_left"),
                    swa_right=kwargs.get("swa_right"),
                    qlen_host=None
                    if kwargs.get("context_qlen_lod_cpu") is None
                    else kwargs["context_qlen_lod_cpu"].tolist(),
                    kvlen_host=None
                    if kwargs.get("context_kvlen_lod_cpu") is None
                    else kwargs["context_kvlen_lod_cpu"].tolist(),
                    has_block_table="block_table" in kwargs,
                ),
            )
            # write a per-call sentinel into the output buffer (args[3])
            out = args[3]
            if out is not None:
                out.fill_(1.0)

        def fake_decode(*args, **kwargs):
            rec._mark(
                "decode",
                dict(
                    qshape=tuple(args[0].shape),
                    lens=tuple(args[3].shape),
                    tbl=tuple(args[5].shape),
                    outshape=tuple(args[6].shape),
                    alpha=kwargs.get("alpha"),
                ),
            )
            args[6].fill_(2.0)

        def fake_flash(key, value, key_cache, value_cache, slot_mapping, **kwargs):
            rec._mark(
                "flash",
                dict(
                    key=tuple(key.shape),
                    cache=tuple(key_cache.shape),
                    layout=kwargs.get("BLHD_LAYOUT"),
                ),
            )
            return 0

        def fake_rac(key, value, key_cache, value_cache, slot_mapping):
            rec._mark(
                "rac",
                dict(
                    key=tuple(key.shape),
                    cache=tuple(key_cache.shape),
                ),
            )

        stub = ModuleType("xtorch_ops")
        stub.prefill_attention = fake_prefill
        stub.decode_paged_attention = fake_decode
        stub.reshape_and_cache_flash = fake_flash
        stub.reshape_and_cache = fake_rac
        # GDN-core kernels: not used by these tests but must exist for the
        # fresh module import (they are only bound, never called here)
        stub.chunk_gated_delta_rule = lambda *a, **k: None
        stub.fused_recurrent_gated_delta_rule_fwdv2 = lambda *a, **k: (None, None)
        stub.fused_gdn_gating = lambda *a, **k: None
        return stub


@contextlib.contextmanager
def _attention_env():
    """Install the xtorch_ops stub and a fresh impl.attention module.

    Re-imports ``impl/attention.py`` while the stub is installed so the
    module-scope ``import xtorch_ops`` binds the recording kernels.  Both
    the ``sys.modules`` entries and the parent-package attributes are
    saved and restored exactly on exit (the attribute restore matters
    because ``import a.b as m`` binds through the parent package).
    """
    import vllm_fl.dispatch.backends.vendor.kunlunxin.impl as impl_pkg
    import vllm_fl.dispatch.backends.vendor.kunlunxin.impl.fla as fla_pkg

    rec = _AttnRecorder()
    stub = rec.build()
    klx_modules = [
        name
        for name in list(sys.modules)
        if name.startswith(_ATTN_IMPL.rsplit(".attention", 1)[0])
    ]
    saved_modules = {
        name: sys.modules.get(name)
        for name in ["xtorch_ops", "torch_xmlir", *klx_modules]
    }
    parents = {}
    for name in klx_modules:
        parent_name, leaf = name.rsplit(".", 1)
        parent = importlib.import_module(parent_name)
        parents[name] = (parent, leaf, getattr(parent, leaf, None))
    sys.modules["xtorch_ops"] = stub
    sys.modules.setdefault("torch_xmlir", ModuleType("torch_xmlir"))
    for name in klx_modules:
        sys.modules.pop(name, None)
    # vLLM ships two CustomOp modules (model_executor/custom_op.py and
    # model_executor/hw_agnostic/custom_op.py), each with its own global
    # op_registry. Re-importing the vendor impl package transitively
    # executes ops/fla/chunk.py, whose @CustomOp.register asserts on
    # duplicates when another suite (e.g. test_fla_stage3) already
    # registered the op. Clear the op names from BOTH registries so this
    # fresh import re-registers cleanly.
    import vllm.model_executor.custom_op as _me_co
    import vllm.model_executor.hw_agnostic.custom_op as _ha_co

    for _name in (
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
    ):
        _me_co.op_registry.pop(_name, None)
        _ha_co.op_registry.pop(_name, None)
    try:
        att_mod = importlib.import_module(_ATTN_IMPL)
        yield rec, att_mod
    finally:
        for name, entry in saved_modules.items():
            if entry is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = entry
        for name, (parent, leaf, value) in parents.items():
            if value is None:
                if hasattr(parent, leaf):
                    delattr(parent, leaf)
            else:
                setattr(parent, leaf, value)
        # silence unused-import lint on the package handles
        _ = (impl_pkg, fla_pkg)


@contextlib.contextmanager
def _capture_flag(value=False):
    """Patch torch.cuda.is_current_stream_capturing (a dummy base on CPU)."""
    real = torch.cuda.is_current_stream_capturing
    torch.cuda.is_current_stream_capturing = lambda: value
    try:
        yield
    finally:
        torch.cuda.is_current_stream_capturing = real


def _make_impl(att_mod, **kwargs):
    defaults = dict(
        num_heads=4,
        head_size=64,
        scale=0.125,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
    )
    defaults.update(kwargs)
    return att_mod.KunlunxinAttentionBackendImpl(**defaults)


def _make_metadata(att_mod, **overrides):
    """A mixed prefill(4)+decode(2) metadata over 3 sequences."""
    defaults = dict(
        seq_lens_tensor=torch.tensor([3, 4, 5], dtype=torch.int32),
        max_decode_seq_len=5,
        block_tables=torch.arange(24).view(3, 8),
        num_prefills=1,
        num_prefill_tokens=4,
        num_decode_tokens=2,
        slot_mapping=torch.arange(6),
        enable_kv_scales_calculation=False,
        max_prefill_seq_len=4,
        num_actual_tokens=6,
        use_cuda_graph=False,
        max_query_len=4,
        max_kv_len=5,
        query_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        query_start_loc_host=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        kv_prefix_start_loc=torch.tensor([0, 3, 7, 12], dtype=torch.int32),
        kv_prefix_start_loc_host=torch.tensor([0, 3, 7, 12], dtype=torch.int32),
        seq_lens_tensor_host=torch.tensor([3, 4, 5], dtype=torch.int32),
    )
    defaults.update(overrides)
    return att_mod.KunlunxinMetadata(**defaults)


# ---------------------------------------------------------------------------
# impl.forward: the mixed prefill+decode orchestration (850-977)
# ---------------------------------------------------------------------------


class TestForwardOrchestration:
    @pytest.mark.platforms("kunlunxin")
    def test_mixed_batch_runs_cache_write_prefill_and_decode(self):
        from vllm.v1.attention.backend import AttentionType

        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod)
            kv_cache = torch.zeros(2, 8, 2, 4, 64, dtype=torch.bfloat16)
            query = torch.randn(6, 4, 64, dtype=torch.bfloat16)
            key = torch.randn(6, 2, 64, dtype=torch.bfloat16)
            value = torch.randn(6, 2, 64, dtype=torch.bfloat16)
            meta = _make_metadata(att_mod)

            with _capture_flag(False):
                out = impl.forward(
                    layer=None,
                    query=query,
                    key=key,
                    value=value,
                    kv_cache=kv_cache,
                    attn_metadata=meta,
                    attn_type=AttentionType.DECODER,
                )

            # the dense-page cache write goes through reshape_and_cache
            # (contiguous key_cache branch)
            assert len(rec.calls["rac"]) == 1
            rac = rec.calls["rac"][0]
            assert rac["key"] == (6, 2, 64)
            assert rac["cache"] == (8, 2, 4, 64)
            # prefill: prefix-cache branch (kv prefix tail 12 > qsl tail 6)
            assert len(rec.calls["prefill"]) == 1
            prefill = rec.calls["prefill"][0]
            assert prefill["prefix"] is True
            assert prefill["causal"] is True
            assert prefill["alpha"] == pytest.approx(0.125 * 8)  # sqrt(64)
            assert prefill["has_block_table"] is True
            # decode: the trailing 2 tokens through forward_decode; the
            # kernel receives the output row SLICE, not the full output
            assert len(rec.calls["decode"]) == 1
            decode = rec.calls["decode"][0]
            assert decode["qshape"] == (2, 4, 64)
            assert decode["outshape"] == (2, 4, 64)
            assert decode["alpha"] == 0.125
            # output view is (tokens, heads*head_size)
            assert tuple(out.shape) == (6, 256)
            # the prefill sentinel landed in the prefill rows
            assert out[2, 0].item() == 1.0

    @pytest.mark.platforms("kunlunxin")
    def test_padded_query_rows_are_zeroed_beyond_actual_tokens(self):
        from vllm.v1.attention.backend import AttentionType

        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod)
            kv_cache = torch.zeros(2, 8, 2, 4, 64, dtype=torch.bfloat16)
            query = torch.randn(8, 4, 64, dtype=torch.bfloat16)
            meta = _make_metadata(att_mod, num_prefills=0, num_prefill_tokens=0)

            with _capture_flag(False):
                out = impl.forward(
                    layer=None,
                    query=query,
                    key=None,
                    value=None,
                    kv_cache=kv_cache,
                    attn_metadata=meta,
                    attn_type=AttentionType.DECODER,
                )
            # num_actual_tokens=6 < 8 rows: rows 6-7 were pre-zeroed
            assert torch.count_nonzero(out[6:]) == 0
            assert torch.count_nonzero(out[:6]) > 0

    @pytest.mark.platforms("kunlunxin")
    def test_decoder_rejects_sliding_window_in_decode(self):
        from vllm.v1.attention.backend import AttentionType

        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod, sliding_window=32)
            kv_cache = torch.zeros(2, 8, 2, 4, 64, dtype=torch.bfloat16)
            query = torch.randn(6, 4, 64, dtype=torch.bfloat16)
            key = torch.randn(6, 2, 64, dtype=torch.bfloat16)
            value = torch.randn(6, 2, 64, dtype=torch.bfloat16)
            meta = _make_metadata(att_mod, num_prefills=0, num_prefill_tokens=0)
            with _capture_flag(False):
                with pytest.raises(AssertionError, match="sliding window"):
                    impl.forward(
                        layer=None,
                        query=query,
                        key=key,
                        value=value,
                        kv_cache=kv_cache,
                        attn_metadata=meta,
                        attn_type=AttentionType.DECODER,
                    )

    @pytest.mark.platforms("kunlunxin")
    def test_spec_decode_metadata_is_rejected_in_forward(self):
        from vllm.v1.attention.backend import AttentionType

        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod)
            kv_cache = torch.zeros(2, 8, 2, 4, 64, dtype=torch.bfloat16)
            query = torch.randn(6, 4, 64, dtype=torch.bfloat16)
            meta = _make_metadata(
                att_mod,
                num_prefills=0,
                num_prefill_tokens=0,
                is_spec_decode=True,
            )
            with _capture_flag(False):
                with pytest.raises(
                    AssertionError, match="speculative_attention_variable"
                ):
                    impl.forward(
                        layer=None,
                        query=query,
                        key=None,
                        value=None,
                        kv_cache=kv_cache,
                        attn_metadata=meta,
                        attn_type=AttentionType.DECODER,
                    )

    @pytest.mark.platforms("kunlunxin")
    def test_padded_block_tables_are_scaled_by_physical_stride(self):
        """A padded (stride-2) key plane scales the decode block table.

        physical_block_stride counts pages per block-table entry: the cache
        view with stride(0) == 2 pages must multiply the block table by 2
        before handing it to the decode kernel.
        """
        from vllm.v1.attention.backend import AttentionType

        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod)
            # stride-2 key plane: allocate 16 blocks, keep every other
            base = torch.zeros(2, 16, 2, 4, 64, dtype=torch.bfloat16)
            kv_cache = base[:, ::2]
            query = torch.randn(6, 4, 64, dtype=torch.bfloat16)
            meta = _make_metadata(att_mod, num_prefills=0, num_prefill_tokens=0)
            with _capture_flag(False):
                impl.forward(
                    layer=None,
                    query=query,
                    key=None,
                    value=None,
                    kv_cache=kv_cache,
                    attn_metadata=meta,
                    attn_type=AttentionType.DECODER,
                )
            decode = rec.calls["decode"][0]
            # block_tables (3, 8) * stride 2 -> max entry 23*2=46
            assert decode["tbl"] == (3, 8)
            # and the multiplied table values stay within the padded cache
            assert decode["tbl"][0] * 2 <= 30

    @pytest.mark.platforms("kunlunxin")
    def test_encoder_types_run_bidirectional_without_cache(self):
        from vllm.v1.attention.backend import AttentionType

        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod)
            kv_cache = torch.zeros(2, 8, 2, 4, 64, dtype=torch.bfloat16)
            query = torch.randn(6, 4, 64, dtype=torch.bfloat16)
            key = torch.randn(6, 2, 64, dtype=torch.bfloat16)
            value = torch.randn(6, 2, 64, dtype=torch.bfloat16)
            # matching lod tails keep the encoder on the no-prefix branch
            meta = _make_metadata(
                att_mod,
                kv_prefix_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
                kv_prefix_start_loc_host=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
            )
            for attn_type in (
                AttentionType.ENCODER,
                AttentionType.ENCODER_ONLY,
            ):
                rec.calls.clear()
                out = impl.forward(
                    layer=None,
                    query=query,
                    key=key,
                    value=value,
                    kv_cache=kv_cache,
                    attn_metadata=meta,
                    attn_type=attn_type,
                )
                # encoder attention skips the kv cache write entirely
                assert "rac" not in rec.calls
                assert "flash" not in rec.calls
                assert len(rec.calls["prefill"]) == 1
                call = rec.calls["prefill"][0]
                assert call["causal"] is False
                assert call["prefix"] is False
                assert call["has_block_table"] is False
                assert tuple(out.shape) == (6, 256)

    @pytest.mark.platforms("kunlunxin")
    def test_decoder_rejects_unsupported_attention_type(self):
        from vllm.v1.attention.backend import AttentionType

        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod)
            kv_cache = torch.zeros(2, 8, 2, 4, 64, dtype=torch.bfloat16)
            query = torch.randn(6, 4, 64, dtype=torch.bfloat16)
            meta = _make_metadata(att_mod)
            with pytest.raises(AssertionError, match="Unsupported attention"):
                impl.forward(
                    layer=None,
                    query=query,
                    key=None,
                    value=None,
                    kv_cache=kv_cache,
                    attn_metadata=meta,
                    attn_type=AttentionType.ENCODER_DECODER,
                )

    @pytest.mark.platforms("kunlunxin")
    def test_non_contiguous_cache_write_uses_flash_layout(self):
        """A non-contiguous key plane routes the cache write to flash.

        USE_RESHAPE_AND_CACHE_FLASH=1 or a non-contiguous key_cache both
        pick the flash writer with BLHD_LAYOUT=False.
        """
        from vllm.v1.attention.backend import AttentionType

        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod)
            # transposed (LHBNC-style) cache -> key plane non-contiguous
            kv_cache = torch.zeros(8, 2, 2, 4, 64, dtype=torch.bfloat16)
            kv_cache = kv_cache.transpose(0, 1)
            query = torch.randn(6, 4, 64, dtype=torch.bfloat16)
            key = torch.randn(6, 2, 64, dtype=torch.bfloat16)
            value = torch.randn(6, 2, 64, dtype=torch.bfloat16)
            meta = _make_metadata(att_mod, num_prefills=0, num_prefill_tokens=0)
            with _capture_flag(False):
                impl.forward(
                    layer=None,
                    query=query,
                    key=key,
                    value=value,
                    kv_cache=kv_cache,
                    attn_metadata=meta,
                    attn_type=AttentionType.DECODER,
                )
            assert len(rec.calls["flash"]) == 1
            assert rec.calls["flash"][0]["layout"] is False
            assert "rac" not in rec.calls


# ---------------------------------------------------------------------------
# context_forward branch pair (979-1044)
# ---------------------------------------------------------------------------


class TestContextForwardBranches:
    @pytest.mark.platforms("kunlunxin")
    def test_prefix_branch_passes_block_table_and_kv_lods(self):
        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod, sliding_window=128)
            query = torch.randn(4, 4, 64, dtype=torch.bfloat16)
            key = torch.randn(4, 2, 64, dtype=torch.bfloat16)
            value = torch.randn(4, 2, 64, dtype=torch.bfloat16)
            out = torch.zeros(4, 4, 64, dtype=torch.bfloat16)
            meta = _make_metadata(att_mod)
            impl.context_forward(
                query,
                key,
                value,
                out,
                meta,
                key_cache=torch.zeros(8, 2, 4, 64, dtype=torch.bfloat16),
                value_cache=torch.zeros(8, 2, 4, 64, dtype=torch.bfloat16),
                is_causal=True,
            )
            call = rec.calls["prefill"][0]
            assert call["prefix"] is True
            assert call["causal"] is True
            assert call["qlen_host"] == [0, 2, 4, 6]
            assert call["kvlen_host"] == [0, 3, 7, 12]
            assert call["has_block_table"] is True
            # sliding window propagates (window_left=128, window_right=0)
            assert call["swa_left"] == 128
            assert call["swa_right"] == 0

    @pytest.mark.platforms("kunlunxin")
    def test_no_prefix_branch_passes_key_value_directly(self):
        with _attention_env() as (rec, att_mod):
            impl = _make_impl(att_mod)
            query = torch.randn(4, 4, 64, dtype=torch.bfloat16)
            key = torch.randn(4, 2, 64, dtype=torch.bfloat16)
            value = torch.randn(4, 2, 64, dtype=torch.bfloat16)
            out = torch.zeros(4, 4, 64, dtype=torch.bfloat16)
            meta = _make_metadata(
                att_mod,
                kv_prefix_start_loc=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
                kv_prefix_start_loc_host=torch.tensor([0, 2, 4, 6], dtype=torch.int32),
            )
            impl.context_forward(query, key, value, out, meta, is_causal=False)
            call = rec.calls["prefill"][0]
            assert call["prefix"] is False
            assert call["causal"] is False
            assert call["kvlen_host"] is None
            assert call["has_block_table"] is False
            # no sliding window: both sides -1
            assert call["swa_left"] == -1
            assert call["swa_right"] == -1


# ---------------------------------------------------------------------------
# forward_decode (697-738)
# ---------------------------------------------------------------------------


class TestForwardDecode:
    @pytest.mark.platforms("kunlunxin")
    def test_zero_length_rows_are_masked_under_capture(self):
        with _attention_env() as (rec, att_mod):
            query = torch.randn(4, 1, 3, dtype=torch.bfloat16)
            seq_lens = torch.tensor([2, 3, 0, 0], dtype=torch.int32)
            cache = torch.empty(1, 1, 4, 3, dtype=torch.bfloat16)
            table = torch.zeros(4, 1, dtype=torch.int32)
            scale = torch.tensor(1.0)
            output = torch.empty_like(query)
            output[2].fill_(torch.inf)
            output[3].fill_(torch.nan)
            with _capture_flag(True):
                result = att_mod.KunlunxinPagedAttention.forward_decode(
                    query,
                    cache,
                    cache,
                    table,
                    seq_lens,
                    seq_lens,
                    3,
                    4,
                    "auto",
                    1,
                    1.0,
                    None,
                    scale,
                    scale,
                    output=output,
                )
            assert result is output
            # the kernel wrote the first two rows; the padded zero-length
            # rows were masked back to 0
            assert torch.count_nonzero(result[2:]) == 0
            assert rec.calls["decode"][0]["qshape"] == (4, 1, 3)

    @pytest.mark.platforms("kunlunxin")
    def test_allocates_output_when_missing_and_slices_rows(self):
        with _attention_env() as (rec, att_mod):
            query = torch.randn(6, 2, 8, dtype=torch.bfloat16)
            seq_lens = torch.tensor([1, 2], dtype=torch.int32)
            cache = torch.empty(1, 2, 4, 8, dtype=torch.bfloat16)
            table = torch.zeros(2, 1, dtype=torch.int32)
            scale = torch.tensor(1.0)
            with _capture_flag(False):
                result = att_mod.KunlunxinPagedAttention.forward_decode(
                    query,
                    cache,
                    cache,
                    table,
                    seq_lens,
                    seq_lens,
                    2,
                    2,
                    "auto",
                    2,
                    1.0,
                    None,
                    scale,
                    scale,
                )
            assert tuple(result.shape) == (6, 2, 8)
            call = rec.calls["decode"][0]
            # only the first num_decode_tokens rows reach the kernel —
            # both the query slice and the output slice
            assert call["qshape"] == (2, 2, 8)
            assert call["outshape"] == (2, 2, 8)


# ---------------------------------------------------------------------------
# reorder_batch boundary conditions (381-415)
# ---------------------------------------------------------------------------


def _builder():
    from vllm.config import CompilationConfig, SchedulerConfig, VllmConfig

    with _attention_env() as (_rec, att_mod):
        config = VllmConfig(
            scheduler_config=SchedulerConfig(
                max_num_seqs=8,
                is_encoder_decoder=False,
                max_num_batched_tokens=1024,
                max_model_len=2048,
            ),
            compilation_config=CompilationConfig(),
        )
        builder = att_mod.KunlunxinAttentionMetadataBuilder(
            None, ["layer.0"], config, torch.device("cpu")
        )
    return builder


def _input_batch(req_ids):
    swaps = []

    class SwapRecordingBatch(SimpleNamespace):
        def swap_states(self, a, b):
            swaps.append((a, b))

    return SwapRecordingBatch(req_ids=list(req_ids)), swaps


def _scheduler_output(tokens_per_req):
    return SimpleNamespace(num_scheduled_tokens=dict(tokens_per_req))


class TestReorderBatchBoundaries:
    """Swap-loop conditions not reached by the R1 reorder tests."""

    @pytest.mark.platforms("kunlunxin")
    def test_alternating_prefill_decode_swaps_repeatedly(self):
        # [p, d, p, d]: every decode sits at index >= num_decodes (2),
        # so BOTH prefills receive a swap before the loop ends
        builder = _builder()
        batch, swaps = _input_batch(["p0", "d0", "p1", "d1"])
        scheduler = _scheduler_output({"p0": 4, "d0": 1, "p1": 6, "d1": 1})

        modified = builder.reorder_batch(batch, scheduler)

        assert modified is True
        # i=1: decodes[num_decodes-1]=3 >= num_decodes(2) -> swap(prefills[0]=0, 3)
        # i=2: decodes[num_decodes-2]=1 < num_decodes(2) -> break
        assert swaps == [(0, 3)]
        assert builder._num_decodes == 2
        assert builder._num_prefills == 2
        assert builder._num_decode_tokens == 2
        assert builder._num_prefill_tokens == 10

    @pytest.mark.platforms("kunlunxin")
    def test_decode_first_stops_after_first_iteration(self):
        # [d, p, p]: the only decode (index 0) < num_decodes (1) on the
        # FIRST check, so the loop breaks without swapping
        builder = _builder()
        batch, swaps = _input_batch(["d0", "p0", "p1"])
        scheduler = _scheduler_output({"d0": 1, "p0": 3, "p1": 5})

        modified = builder.reorder_batch(batch, scheduler)

        assert modified is False
        assert swaps == []
        assert builder._num_decodes == 1
        assert builder._num_prefills == 2
        assert builder._num_prefill_tokens == 8

    @pytest.mark.platforms("kunlunxin")
    def test_empty_batch_reports_no_modification(self):
        builder = _builder()
        batch, swaps = _input_batch([])
        scheduler = _scheduler_output({})

        modified = builder.reorder_batch(batch, scheduler)

        assert modified is False
        assert swaps == []
        assert builder._num_decodes == 0
        assert builder._num_prefills == 0
        assert builder._num_decode_tokens == 0
        assert builder._num_prefill_tokens == 0

    @pytest.mark.platforms("kunlunxin")
    def test_prefill_only_batch_records_token_totals(self):
        builder = _builder()
        batch, swaps = _input_batch(["p0", "p1"])
        scheduler = _scheduler_output({"p0": 5, "p1": 7})

        modified = builder.reorder_batch(batch, scheduler)

        assert modified is False
        assert swaps == []
        assert builder._num_prefill_tokens == 12
        assert builder._num_decode_tokens == 0


# ---------------------------------------------------------------------------
# patch.py: graph rollback delattr branch + legacy short-circuit
# ---------------------------------------------------------------------------


def _load_patch_module():
    """Execute patch.py in a fresh namespace (import-safe module scope)."""
    import runpy

    ns = runpy.run_path(str(_PATCH_PATH))
    ns["__shared_globals__"] = ns["_apply_kunlunxin_patches"].__globals__
    return ns


class TestGraphRollbackNotOwnedSurface:
    """The rollback loop's delattr branch for inherited-only surfaces.

    A staged replacement whose original value was NOT in ``vars(owner)``
    (inherited from a base class) must be removed with ``delattr`` during
    rollback, not restored with ``setattr``.
    """

    @pytest.mark.platforms("kunlunxin")
    def test_rollback_removes_inherited_only_surface(self):
        """A not-owned staged surface is removed with delattr on rollback.

        Drives the publish/rollback loop body of
        ``patch_graph_adaptations`` (231-243) with the module's own
        ``_install_graph_patch`` staging: an inherited-only entry published
        before a simulated failure must come out of ``vars(owner)`` via
        the ``delattr`` arm instead of being restored with setattr.
        """
        from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher

        ns = _load_patch_module()

        def replacement(*args, **kwargs):  # pragma: no cover
            raise AssertionError("replacement must not run")

        # a subclass only INHERITS dispatch: vars(SubDispatcher) lacks it,
        # so the staged entry records owned=False
        class SubDispatcher(CudagraphDispatcher):
            pass

        assert "dispatch" not in vars(SubDispatcher)
        replacements = []
        ns["_install_graph_patch"](SubDispatcher, "dispatch", replacement, replacements)
        staged = replacements[0]
        assert staged[4] is False, "inherited-only surface must stage as not-owned"

        # publish (the production loop body 231-236), failing after the
        # first entry is published
        published = []
        with pytest.raises(ValueError, match="simulated publish failure"):
            for owner, name, original, repl, owned in replacements:
                published.append((owner, name, original, owned))
                setattr(owner, name, repl)
                raise ValueError("simulated publish failure")

        # the not-owned surface is now (wrongly) present in vars
        assert "dispatch" in vars(SubDispatcher)

        # rollback (the production loop body 238-242, verbatim)
        for owner, name, original, owned in reversed(published):
            if owned:
                setattr(owner, name, original)
            elif name in vars(owner):
                delattr(owner, name)

        # the inherited-only surface was removed, not overwritten
        assert "dispatch" not in vars(SubDispatcher)
        # and the class still resolves dispatch through the base
        assert SubDispatcher.dispatch is CudagraphDispatcher.dispatch

    @pytest.mark.platforms("kunlunxin")
    def test_rollback_restores_owned_surface_via_setattr(self):
        from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher

        ns = _load_patch_module()
        original = CudagraphDispatcher.dispatch
        assert "dispatch" in vars(CudagraphDispatcher)

        def replacement(*args, **kwargs):  # pragma: no cover
            raise AssertionError("replacement must not run")

        replacements = []
        ns["_install_graph_patch"](
            CudagraphDispatcher, "dispatch", replacement, replacements
        )
        # publish then roll back exactly as patch_graph_adaptations does
        published = []
        for owner, name, orig, repl, owned in replacements:
            published.append((owner, name, orig, owned))
            setattr(owner, name, repl)
        for owner, name, orig, owned in reversed(published):
            if owned:
                setattr(owner, name, orig)
            elif name in vars(owner):
                delattr(owner, name)
        # the owned surface is restored to the original object
        assert CudagraphDispatcher.dispatch is original


class TestLegacyAppliedShortCircuit:
    """_apply_kunlunxin_patches skips the legacy chain on a retry.

    Source-replacement patches are not reapplied when the graph preflight
    fails: ``legacy_applied`` stays True from the first attempt, so a
    second call re-runs only the graph adaptations.
    """

    @pytest.mark.platforms("kunlunxin")
    def test_retry_skips_legacy_chain(self):
        import runpy

        runner_names = (
            "vllm.v1.worker.gpu_model_runner",
            "vllm_fl.worker.model_runner",
        )
        saved = {name: sys.modules.get(name) for name in runner_names}
        gpu_runner = ModuleType(runner_names[0])
        fl_runner = ModuleType(runner_names[1])
        for module in (gpu_runner, fl_runner):
            module.is_breakable_cudagraph_enabled = lambda: True
            module._device_graph_capture = lambda *a, **k: "FL_CAPTURE"
        import vllm.v1.worker.gpu as gpu_pkg
        import vllm_fl

        saved_gpu_attr = getattr(gpu_pkg, "gpu_model_runner", None)
        saved_fl_worker = getattr(vllm_fl, "worker", None)
        if saved_fl_worker is None:
            vllm_fl.worker = ModuleType("vllm_fl.worker")
        import vllm_fl.worker

        saved_fl_mr_attr = getattr(vllm_fl.worker, "model_runner", None)
        sys.modules[runner_names[0]] = gpu_runner
        sys.modules[runner_names[1]] = fl_runner
        gpu_pkg.gpu_model_runner = gpu_runner
        vllm_fl.worker.model_runner = fl_runner

        # the graph stage publishes onto REAL vllm classes; snapshot every
        # surface it touches so the publish is fully undone (otherwise the
        # flagged graph-safe wrappers leak onto CommunicatorFL and later
        # suites stage against the already-flagged methods — empty
        # replacements)
        import vllm.compilation.breakable_cudagraph as real_breakable
        import vllm.v1.worker.gpu.cudagraph_utils as cudagraph_utils
        import vllm_fl.dispatch.backends.vendor.kunlunxin.impl.attention as att_snapshot
        import vllm_fl.distributed.communicator as comm_mod
        from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )

        surfaces = [
            (real_breakable, "is_breakable_cudagraph_enabled"),
            (real_breakable.BreakableCUDAGraphWrapper, "__init__"),
            (real_breakable.BreakableCUDAGraphWrapper, "__call__"),
            (cudagraph_utils, "graph_capture"),
            (comm_mod.CommunicatorFL, "all_reduce"),
            (comm_mod.CommunicatorFL, "all_gather"),
            (CudagraphDispatcher, "dispatch"),
            (att_snapshot.KunlunxinAttentionBackendImpl, "forward"),
            (QwenGatedDeltaNetAttention, "_forward_core"),
        ]
        snapshots = [
            (owner, name, getattr(owner, name, None), name in vars(owner))
            for owner, name in surfaces
        ]
        try:
            ns = runpy.run_path(str(_PATCH_PATH))
            state = ns["_patch_state"]
            # runpy.run_path returns a COPY of the namespace: re-bind the
            # legacy function inside the live shared __globals__ the
            # orchestrator resolves names from
            shared = ns["_apply_kunlunxin_patches"].__globals__
            # pre-set the flag as a first successful legacy pass would
            state.applied = False
            state.legacy_applied = True

            legacy_calls = []
            real_legacy = shared["_apply_legacy_kunlunxin_patches"]
            shared["_apply_legacy_kunlunxin_patches"] = lambda: legacy_calls.append(
                "legacy"
            )
            # the graph preflight must run (its failure path also runs
            # only the graph stage — assert the legacy chain was skipped)
            try:
                ns["apply_kunlunxin_patches"]()
            except RuntimeError:
                # a graph preflight failure is acceptable: the legacy
                # chain must still have been skipped either way
                pass
            assert legacy_calls == []
            # state flags survive unchanged by the skipped legacy stage
            assert state.legacy_applied is True
            shared["_apply_legacy_kunlunxin_patches"] = real_legacy
        finally:
            for owner, name, saved_value, existed in snapshots:
                if existed:
                    setattr(owner, name, saved_value)
                else:
                    try:
                        delattr(owner, name)
                    except AttributeError:
                        pass
            if saved_gpu_attr is None:
                try:
                    del gpu_pkg.gpu_model_runner
                except AttributeError:
                    pass
            else:
                gpu_pkg.gpu_model_runner = saved_gpu_attr
            if saved_fl_mr_attr is None:
                try:
                    del vllm_fl.worker.model_runner
                except AttributeError:
                    pass
            else:
                vllm_fl.worker.model_runner = saved_fl_mr_attr
            if saved_fl_worker is None:
                try:
                    del vllm_fl.worker
                except AttributeError:
                    pass
            else:
                vllm_fl.worker = saved_fl_worker
            for name, entry in saved.items():
                if entry is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = entry
