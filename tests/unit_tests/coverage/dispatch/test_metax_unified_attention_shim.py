# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU tests for the metax unified-attention shim's host-side decisions.

``vllm_fl/dispatch/backends/vendor/metax/shims/_kths_triton_unified_
attention.py`` wraps the KTHS triton kernel. The kernel launch is an
external boundary (the triton stub records the grid and constexprs);
the host-side decision logic — Gemma3 tile selection, the 2D/3D grid
shape, sliding-window chunking arithmetic, per-token-head scale
strides, and every input validation assert — runs unmodified via
``spec_from_file_location``:

* ``_is_gemma3_attention`` — the (head_size, sliding_window) signature;
* ``_get_tile_size`` — Gemma3 forcing 32, prefill 32, decode 16 for
  element_size >= 2 else 32;
* ``unified_attention`` — causal/descale/sinks validation, per-token-
  head quant scale requirement and stride plumbing, 3D-segment
  eligibility (all five conditions), mm_prefix_range handling with its
  ValueError, BLOCK_M/BLOCK_Q arithmetic across GQA ratios, the
  sliding-window chunk-size assert, and the fp8 out_scale reciprocal.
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


import enum as _enum


class _KVQuantMode(_enum.Enum):
    NONE = 0
    INT8_PER_TOKEN_HEAD = 1
    FP8_PER_TOKEN_HEAD = 2


@pytest.fixture
def shim(monkeypatch):
    """Load the real metax unified-attention shim with a recording kernel."""
    modules = {}
    launches = []

    class _JitFn:
        """Recording stand-in for a triton.jit kernel."""

        def __getitem__(self, grid):
            def launch(**kwargs):
                launches.append({"grid": grid, "kwargs": kwargs})

            return launch

    triton_stub = SimpleNamespace(
        jit=lambda fn=None, **k: (
            _JitFn() if fn is None else (fn if isinstance(fn, _JitFn) else fn)
        ),
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )

    # The file decorates two kernels with @triton.jit; both become
    # recording launchers (the kernel bodies are external boundaries).
    def jit_decorator(fn=None, **kwargs):
        if fn is None:
            return lambda f: _JitFn()
        return _JitFn()

    triton_stub.jit = jit_decorator

    _leaf(modules, "vllm.envs", VLLM_BATCH_INVARIANT=False)
    _leaf(modules, "vllm.logger", init_logger=lambda name: SimpleNamespace())
    _leaf(
        modules,
        "vllm.platforms",
        current_platform=SimpleNamespace(fp8_dtype=lambda: torch.float8_e4m3fn),
    )
    tl_stub = SimpleNamespace(
        constexpr="constexpr",
        int64="int64",
        int32="int32",
        float32="float32",
        standard=SimpleNamespace(_elementwise_max_default=lambda *a, **k: None),
    )
    _leaf(
        modules,
        "vllm.triton_utils",
        tl=tl_stub,
        triton=triton_stub,
    )
    helpers = _leaf(modules, "vllm.v1.attention.ops.triton_attention_helpers")
    for nm in (
        "apply_alibi_to_score",
        "apply_softcap",
        "compute_kv_seq_mask",
        "compute_tile_loop_bounds",
        "find_seq_idx",
        "init_softmax_M",
        "load_qq_bias_tile",
        "softmax_step",
        "store_segm_reduce_scalars",
    ):
        setattr(helpers, nm, lambda *a, **k: None)
    helpers.cdiv_fn = lambda a, b: -(-a // b)
    helpers.resolve_seq_and_query_len = lambda *a, **k: (0, 0)
    _leaf(
        modules,
        "vllm.v1.kv_cache_interface",
        KVQuantMode=_KVQuantMode,
    )

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    source = (
        Path(__file__).resolve().parents[4]
        / "vllm_fl/dispatch/backends/vendor/metax/shims/"
        "_kths_triton_unified_attention.py"
    )
    import importlib.util

    fq = "vllm_fl.dispatch.backends.vendor.metax.shims._kths_triton_unified_attention"
    spec = importlib.util.spec_from_file_location(fq, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    module._fl_launches = launches
    return module, launches


class TestGemma3Detection:
    """The Gemma3 (head_size, sliding_window) signature."""

    def test_gemma3_windows(self, shim):
        module, _ = shim
        assert module._is_gemma3_attention(128, 1024) is True
        assert module._is_gemma3_attention(256, 1024) is True

    def test_other_windows_rejected(self, shim):
        module, _ = shim
        assert module._is_gemma3_attention(128, 4096) is False  # Mistral
        assert module._is_gemma3_attention(128, 2047) is False  # Phi-3
        assert module._is_gemma3_attention(64, 1024) is False


class TestTileSizeSelection:
    """Gemma3 forcing 32; prefill 32; decode element-size dependent."""

    def test_gemma3_forces_32_even_for_decode(self, shim):
        module, _ = shim
        assert module._get_tile_size(128, 1025, 1, is_prefill=False) == 32

    def test_prefill_always_32(self, shim):
        module, _ = shim
        assert module._get_tile_size(64, -1, 1, is_prefill=True) == 32

    def test_decode_wide_elements_use_16(self, shim):
        module, _ = shim
        assert module._get_tile_size(64, -1, 2, is_prefill=False) == 16

    def test_decode_narrow_elements_use_32(self, shim):
        module, _ = shim
        assert module._get_tile_size(64, -1, 1, is_prefill=False) == 32


class TestUnifiedAttentionHostDecisions:
    """The wrapper's validation and launch-shape arithmetic."""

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

    def _call(self, shim, **overrides):
        module, launches = shim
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
        module.unified_attention(**kwargs)
        return launches[-1]

    def test_basic_2d_launch_shape(self, shim):
        launch = self._call(shim)
        grid = launch["grid"]
        assert len(grid) == 2  # (q_blocks, kv_heads)
        assert grid[1] == 8
        assert launch["kwargs"]["BLOCK_M"] == 16
        assert launch["kwargs"]["BLOCK_Q"] == 16 // 4  # GQA 32/8

    def test_wide_gqa_rounds_block_m_up(self, shim):
        # 64 query heads over 8 kv heads → ratio 8, still ≤16 → BLOCK_M 16.
        launch = self._call(shim, heads_q=64, heads_kv=8)
        assert launch["kwargs"]["BLOCK_M"] == 16

    def test_non_causal_rejected(self, shim):
        with pytest.raises(AssertionError, match="Only causal"):
            self._call(shim, causal=False)

    def test_q_descale_rejected(self, shim):
        with pytest.raises(AssertionError, match="Q scales not supported"):
            self._call(shim, q_descale=torch.ones(1))

    def test_sinks_head_count_validated(self, shim):
        with pytest.raises(AssertionError, match="Sinks must be num_query_heads"):
            self._call(shim, sinks=torch.zeros(4))

    def test_per_token_head_scales_require_caches(self, shim):
        with pytest.raises(AssertionError, match="requires k_scale_cache"):
            self._call(shim, kv_quant_mode=_KVQuantMode.INT8_PER_TOKEN_HEAD)

    def test_per_token_head_scale_strides_passed(self, shim):
        k_cache = torch.zeros(8, 16, 32, 128)
        v_cache = torch.zeros(8, 16, 32, 128)
        launch = self._call(
            shim,
            kv_quant_mode=_KVQuantMode.INT8_PER_TOKEN_HEAD,
            k_scale_cache=k_cache,
            v_scale_cache=v_cache,
        )
        kw = launch["kwargs"]
        assert kw["stride_ks_blk"] == k_cache.stride(0)
        assert kw["stride_vs_head"] == v_cache.stride(2)

    def test_mm_prefix_3d_enables_flag(self, shim):
        mm = torch.zeros(1, 3, 2, dtype=torch.int32)
        launch = self._call(shim, mm_prefix_range=mm)
        assert launch["kwargs"]["USE_MM_PREFIX"] is True
        assert launch["kwargs"]["MAX_MM_RANGES"] == 3

    def test_mm_prefix_bad_shape_rejected(self, shim):
        mm = torch.zeros(1, 3, dtype=torch.int32)
        with pytest.raises(ValueError, match="Unsupported mm_prefix_range"):
            self._call(shim, mm_prefix_range=mm)

    def test_sliding_window_chunk_arithmetic(self, shim):
        launch = self._call(shim, window_size=(1023, -1), chunk_lookback=3)
        # sliding_window_val = 1024; chunk = 1024 // (3+1) = 256.
        assert launch["kwargs"]["CHUNK_SIZE"] == 256
        assert launch["kwargs"]["CHUNK_LOOKBACK"] == 3

    def test_no_sliding_window_disables_chunk_lookback(self, shim):
        launch = self._call(shim, window_size=(-1, -1), chunk_lookback=5)
        assert launch["kwargs"]["CHUNK_LOOKBACK"] == -1
        assert launch["kwargs"]["CHUNK_SIZE"] == -1

    def test_chunk_assertion(self, shim):
        with pytest.raises(AssertionError, match="sliding_window must be"):
            # lookback so large the chunk size truncates to 0.
            self._call(shim, window_size=(0, -1), chunk_lookback=1)

    def test_fp8_out_scale_reciprocal(self, shim):
        launch = self._call(shim, output_scale=4.0)
        assert launch["kwargs"]["USE_FP8"] is True
        assert launch["kwargs"]["out_scale"] == pytest.approx(0.25)

    def test_3d_segments_eligibility(self, shim):
        # 3D requires a decode-like batch: max_seqlen_q <= 1 and few seqs.
        segm_out = torch.zeros(64, 32, 128, dtype=torch.bfloat16)
        segm_max = torch.zeros(1, 32, 64)
        segm_sum = torch.zeros(1, 32, 64)
        self._call(
            shim,
            seq_threshold_3D=8,
            num_par_softmax_segments=2,
            softmax_segm_output=segm_out,
            softmax_segm_max=segm_max,
            softmax_segm_expsum=segm_sum,
            max_seqlen_q=1,
        )
        # launches[0] is the main kernel; the trailing reduce_segments
        # launch (launches[-1]) runs after it in 3D mode.
        main = shim[1][0]
        assert main["kwargs"]["IS_3D"] is True
        assert main["kwargs"]["NUM_SEGMENTS_PER_SEQ"] == 2
        assert len(main["grid"]) == 3
        # The reduce launch also fired with the decode tile size.
        assert len(shim[1]) == 2
        assert shim[1][1]["kwargs"]["NUM_SEGMENTS_PER_SEQ"] == 2

    def test_3d_requires_all_buffers(self, shim):
        # Missing the segment buffers: falls back to 2D.
        launch = self._call(shim, seq_threshold_3D=8, num_par_softmax_segments=2)
        assert launch["kwargs"]["IS_3D"] is False
