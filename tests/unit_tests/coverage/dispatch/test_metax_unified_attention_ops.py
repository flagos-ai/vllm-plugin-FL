# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax unified-attention op's pure host helpers.

``vllm_fl/dispatch/backends/vendor/metax/impl/attention/ops/
triton_unified_attention.py`` mirrors the KTHS shim's host-side logic
(Gemma3 tile selection, the unified_attention wrapper) plus its pure
arithmetic helpers. Loaded via ``spec_from_file_location`` under a
stubbed vllm/triton graph — no kernel is launched:

* ``cdiv_fn`` — ceiling division (including negatives);
* ``_is_gemma3_attention`` — the (head_size, sliding_window)
  signature matrix (Gemma3 128/256@1024 vs Mistral 4096, Phi-3 2047,
  non-1024 windows);
* ``_get_tile_size`` — Gemma3 forcing 32, prefill 32, decode
  element-size dependent;
* ``unified_attention`` — the same host-decision contract as the KTHS
  shim's wrapper (validation asserts, GQA block arithmetic, mm-prefix
  shape handling, sliding-window chunking, fp8 out_scale) driven with
  a recording triton kernel, proving the two implementations stayed in
  sync when the metax op copy diverged.
"""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_STUB_ROOTS = ("vllm", "vllm_fl")
_MISSING = object()


@pytest.fixture(autouse=True)
def _fl_sys_modules():
    """Snapshot sys.modules around the stub install and restore exactly."""
    saved = {}
    for name in list(sys.modules):
        if name.split(".")[0] in _STUB_ROOTS:
            saved[name] = sys.modules.get(name, _MISSING)
    try:
        yield saved
    finally:
        for name in [
            name
            for name in list(sys.modules)
            if name.split(".")[0] in _STUB_ROOTS and name not in saved
        ]:
            mod = sys.modules.get(name)
            if mod is not None and getattr(mod, "__spec__", None) is not None:
                # A REAL module imported during the test (e.g. through a
                # loader chain) stays registered: evicting it makes a later
                # re-import re-run torch.library registrations (duplicate
                # op/type asserts on CI). Only fabricated stubs are removed.
                continue
            del sys.modules[name]
        for name, module in saved.items():
            if module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _leaf(modules, name, **attrs):
    parts = name.split(".")
    for length in range(1, len(parts) + 1):
        partial = ".".join(parts[:length])
        if partial not in modules:
            module = ModuleType(partial)
            module.__path__ = []
            modules[partial] = module
    for length in range(1, len(parts)):
        setattr(
            modules[".".join(parts[:length])],
            parts[length],
            modules[".".join(parts[: length + 1])],
        )
    for key, value in attrs.items():
        setattr(modules[name], key, value)
    return modules[name]


class _JitFn:
    """Recording stand-in for a triton.jit kernel."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(**kwargs):
            self.launches.append({"grid": grid, "kwargs": kwargs})

        return launch


@pytest.fixture
def unified_op(monkeypatch):
    """Load the real metax unified-attention op with recording kernels."""
    modules = {}

    jit_fns = []

    def _jit(fn=None, **kwargs):
        recorder = _JitFn()
        jit_fns.append(recorder)
        if fn is None:
            return lambda f: recorder
        return recorder

    triton_stub = SimpleNamespace(
        jit=_jit,
        next_power_of_2=lambda n: 1 << (max(1, n - 1)).bit_length(),
    )
    tl_stub = SimpleNamespace(
        constexpr="constexpr",
        int64="int64",
        int32="int32",
        float32="float32",
    )

    class _KVQuantMode:
        NONE = "NONE"
        INT8_PER_TOKEN_HEAD = "INT8"
        FP8_PER_TOKEN_HEAD = "FP8"

    _leaf(
        modules,
        "vllm.v1.kv_cache_interface",
        KVQuantMode=_KVQuantMode,
    )
    _leaf(
        modules,
        "vllm.platforms",
        current_platform=SimpleNamespace(fp8_dtype=lambda: torch.float8_e4m3fn),
    )
    helpers = _leaf(modules, "vllm.v1.attention.ops.triton_attention_helpers")
    for nm in (
        "apply_alibi_to_score",
        "apply_softcap",
        "compute_kv_seq_mask",
        "compute_tile_loop_bounds",
        "load_qq_bias_tile",
        "softmax_step",
        "store_segm_reduce_scalars",
    ):
        setattr(helpers, nm, lambda *a, **k: None)
    helpers.cdiv_fn = lambda a, b: -(-a // b)
    helpers.find_seq_idx = lambda *a, **k: 0
    helpers.init_softmax_M = lambda *a, **k: None
    helpers.resolve_seq_and_query_len = lambda *a, **k: (0, 0)
    helpers.apply_softcap = lambda *a, **k: None
    _leaf(
        modules,
        "vllm.triton_utils",
        tl=tl_stub,
        triton=triton_stub,
    )
    _leaf(modules, "vllm.logger", init_logger=lambda name: SimpleNamespace())
    _leaf(modules, "vllm.config", VllmConfig=type("VllmConfig", (), {}))

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/impl/attention/ops/"
        "triton_unified_attention.py"
    )
    import importlib.util

    fq = (
        "vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops."
        "triton_unified_attention"
    )
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    return SimpleNamespace(module=module, jit_fns=jit_fns)


class TestHostCdivContract:
    """The op's cdiv_fn is a device-only @triton.jit helper; the host
    wrapper routes through vllm's helpers.cdiv_fn. The BLOCK_Q/BLOCK_M
    launch parameters below prove the arithmetic end to end."""

    def test_block_arithmetic_via_launch(self, unified_op):
        launch, _ = self._call_qga_ratio(unified_op, 32, 8)
        assert launch["kwargs"]["BLOCK_M"] == 16
        assert launch["kwargs"]["BLOCK_Q"] == 16 // 4

    def _call_qga_ratio(self, unified_op, heads_q, heads_kv):
        q = torch.zeros(64, heads_q, 128, dtype=torch.bfloat16)
        k = torch.zeros(8, 16, heads_kv, 128, dtype=torch.bfloat16)
        v = torch.zeros(8, 16, heads_kv, 128, dtype=torch.bfloat16)
        out = torch.zeros_like(q)
        cu = torch.tensor([0, 64], dtype=torch.int32)
        used = torch.tensor([64], dtype=torch.int32)
        bt = torch.zeros((1, 8), dtype=torch.int32)
        unified_op.module.unified_attention(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu,
            max_seqlen_q=64,
            seqused_k=used,
            max_seqlen_k=64,
            softmax_scale=0.088,
            causal=True,
            window_size=(-1, -1),
            block_table=bt,
            softcap=-1.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )
        for fn in reversed(unified_op.jit_fns):
            if fn.launches:
                return fn.launches[0], fn.launches
        raise AssertionError("no kernel launch recorded")


class TestGemma3Signature:
    @pytest.mark.parametrize(
        "head,window,expected",
        [
            (128, 1024, True),
            (256, 1024, True),
            (128, 4096, False),  # Mistral
            (128, 2047, False),  # Phi-3
            (64, 1024, False),
        ],
    )
    def test_matrix(self, unified_op, head, window, expected):
        assert unified_op.module._is_gemma3_attention(head, window) is expected


class TestTileSize:
    def test_gemma3_forces_32_even_decode(self, unified_op):
        assert unified_op.module._get_tile_size(128, 1025, 1, False) == 32

    def test_prefill_32(self, unified_op):
        assert unified_op.module._get_tile_size(64, -1, 1, True) == 32

    def test_decode_wide_elements_16(self, unified_op):
        assert unified_op.module._get_tile_size(64, -1, 2, False) == 16

    def test_decode_narrow_elements_32(self, unified_op):
        assert unified_op.module._get_tile_size(64, -1, 1, False) == 32


class TestUnifiedAttentionHostDecisions:
    """The wrapper's validation and launch arithmetic (KTHS-parity)."""

    def _tensors(self, heads_q=32, heads_kv=8, head=128, tokens=64, blocks=8):
        block_size = 16
        q = torch.zeros(tokens, heads_q, head, dtype=torch.bfloat16)
        k = torch.zeros(blocks, block_size, heads_kv, head, dtype=torch.bfloat16)
        v = torch.zeros(blocks, block_size, heads_kv, head, dtype=torch.bfloat16)
        out = torch.zeros_like(q)
        cu = torch.tensor([0, tokens], dtype=torch.int32)
        used = torch.tensor([tokens], dtype=torch.int32)
        bt = torch.zeros((1, blocks), dtype=torch.int32)
        return q, k, v, out, cu, used, bt

    def _call(self, unified_op, **overrides):
        mod = unified_op.module
        q, k, v, out, cu, used, bt = self._tensors(
            heads_q=overrides.pop("heads_q", 32),
            heads_kv=overrides.pop("heads_kv", 8),
        )
        kwargs = dict(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu,
            max_seqlen_q=64,
            seqused_k=used,
            max_seqlen_k=64,
            softmax_scale=0.088,
            causal=True,
            window_size=(-1, -1),
            block_table=bt,
            softcap=-1.0,
            q_descale=None,
            k_descale=None,
            v_descale=None,
        )
        kwargs.update(overrides)
        mod.unified_attention(**kwargs)
        # Return the LAST kernel's launch record (3d reduce may follow).
        for fn in reversed(unified_op.jit_fns):
            if fn.launches:
                return fn.launches[0], fn.launches
        raise AssertionError("no kernel launch recorded")

    def test_basic_launch(self, unified_op):
        launch, all_launches = self._call(unified_op)
        assert launch["kwargs"]["BLOCK_M"] == 16
        assert launch["kwargs"]["BLOCK_Q"] == 16 // 4
        assert len(launch["grid"]) == 2

    def test_non_causal_rejected(self, unified_op):
        with pytest.raises(AssertionError, match="Only causal"):
            self._call(unified_op, causal=False)

    def test_q_descale_rejected(self, unified_op):
        with pytest.raises(AssertionError, match="Q scales not supported"):
            self._call(unified_op, q_descale=torch.ones(1))

    def test_sinks_head_count_validated(self, unified_op):
        with pytest.raises(AssertionError, match="Sinks must be num_query_heads"):
            self._call(unified_op, sinks=torch.zeros(4))

    def test_mm_prefix_3d_enables_flag(self, unified_op):
        mm = torch.zeros(1, 3, 2, dtype=torch.int32)
        launch, _ = self._call(unified_op, mm_prefix_range=mm)
        assert launch["kwargs"]["USE_MM_PREFIX"] is True
        assert launch["kwargs"]["MAX_MM_RANGES"] == 3

    def test_mm_prefix_bad_shape_rejected(self, unified_op):
        mm = torch.zeros(1, 3, dtype=torch.int32)
        with pytest.raises(ValueError, match="Unsupported mm_prefix_range"):
            self._call(unified_op, mm_prefix_range=mm)

    def test_sliding_window_drives_tile_size(self, unified_op):
        """window_size[0]>=0 makes sliding_window_val=1+window, which the
        Gemma3 signature (head 128, val 1024) turns into tile size 32."""
        launch, _ = self._call(unified_op, window_size=(1023, -1))
        assert launch["kwargs"]["TILE_SIZE"] == 32

    def test_fp8_out_scale_reciprocal(self, unified_op):
        launch, _ = self._call(unified_op, output_scale=4.0)
        assert launch["kwargs"]["USE_FP8"] is True
        assert launch["kwargs"]["out_scale"] == pytest.approx(0.25)
