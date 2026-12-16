# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the MetaX KTHS triton unified-attention sidecar.

``vllm_fl/dispatch/backends/vendor/metax/shims/
_kths_triton_unified_attention.py`` is the patched replacement that
``_fl_metax_kths_compat`` installs over upstream
``vllm.v1.attention.ops.triton_unified_attention`` on MetaX hosts stuck
on triton 3.0 (where names assigned inside one
``USE_PER_TOKEN_HEAD_SCALES`` constexpr-if do not leak into later
blocks). Relative to the impl/ops variant it merges the 2D/3D kernels
behind one ``IS_3D`` launch parameter and grows the wrapper with
KV-quantization dispatch (``KVQuantMode`` scale caches),
chunked-lookback sliding windows and a ``VLLM_BATCH_INVARIANT`` gate on
the 3D decode path.

On a triton-less CPU host the sidecar is loaded through
``spec_from_file_location`` under a fabricated ``vllm`` graph whose
``vllm.triton_utils`` hands out a recording triton double: ``@triton.jit``
returns a kernel object that captures every ``kernel[grid](...)``
launch. The non-kernel logic is then asserted directly:

* ``unified_attention`` — argument validation, per-token-head KV quant
  dispatch with scale-cache strides, mm_prefix_range ndim handling, the
  chunked-lookback window arithmetic, BLOCK_M/BLOCK_Q math, the
  Gemma3/prefill/fp8 tile selection, the alibi/qq_bias/sinks/softcap/
  scale plumbing and the ``IS_3D`` single-kernel selection with the
  ``reduce_segments`` epilogue (``VLLM_BATCH_INVARIANT`` keeps decode
  2D).

The ``@triton.jit`` kernel bodies are execution boundaries (real
triton compilation); they are intentionally not covered here.
"""

import enum
import importlib.util
import inspect
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_SHIMS_DIR = (
    Path(__file__).resolve().parents[4] / "vllm_fl/dispatch/backends/vendor/metax/shims"
)
_MODULE_FQ = (
    "vllm_fl.dispatch.backends.vendor.metax.shims._kths_triton_unified_attention"
)
_SOURCE = _SHIMS_DIR / "_kths_triton_unified_attention.py"

_HELPER_NAMES = (
    "apply_alibi_to_score",
    "apply_softcap",
    "cdiv_fn",
    "compute_kv_seq_mask",
    "compute_tile_loop_bounds",
    "find_seq_idx",
    "init_softmax_M",
    "load_qq_bias_tile",
    "resolve_seq_and_query_len",
    "softmax_step",
    "store_segm_reduce_scalars",
)


class KVQuantMode(enum.IntFlag):
    """Values mirror the kernel's documented KV_QUANT_MODE semantics."""

    NONE = 0
    FP8_PER_TENSOR = 1
    INT8_PER_TOKEN_HEAD = 2
    FP8_PER_TOKEN_HEAD = 3


class _RecordingKernel:
    """Test double for a ``@triton.jit`` kernel.

    ``kernel[grid](...)`` appends ``(grid, args, kwargs)`` to
    ``launches``; the wrapped function object stays reachable as ``fn``
    so the decoration contract can be asserted too.
    """

    def __init__(self, fn):
        self.fn = fn
        self.launches = []

    def __getitem__(self, grid):
        def _launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return _launch


def _next_power_of_2(value):
    return 1 if value <= 1 else 1 << (value - 1).bit_length()


def _noop(*args, **kwargs):
    return None


def _leaf(modules, name, **attrs):
    """Create ``name`` (plus ancestors) as fabricated module entries."""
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


def _install_vllm_stubs(monkeypatch, *, batch_invariant=False):
    """Install the fabricated vllm graph the sidecar imports through.

    Everything lands in ``sys.modules`` via ``monkeypatch.setitem`` so
    the teardown leaves zero residue; the real vllm is never touched.
    """
    modules = {}
    tl_mod = ModuleType("triton.language")
    for attr in (
        "constexpr",
        "int1",
        "int32",
        "int64",
        "float16",
        "bfloat16",
        "float32",
    ):
        setattr(tl_mod, attr, attr)
    triton_mod = ModuleType("triton")
    triton_mod.jit = _RecordingKernel
    triton_mod.next_power_of_2 = _next_power_of_2
    _leaf(modules, "vllm.triton_utils", tl=tl_mod, triton=triton_mod)
    _leaf(modules, "vllm.logger", init_logger=lambda name: logging.getLogger(name))
    _leaf(modules, "vllm.envs", VLLM_BATCH_INVARIANT=batch_invariant)
    _leaf(
        modules,
        "vllm.platforms",
        current_platform=SimpleNamespace(
            fp8_dtype=lambda: torch.float8_e4m3fn,
        ),
    )
    _leaf(
        modules,
        "vllm.v1.attention.ops.triton_attention_helpers",
        **dict.fromkeys(_HELPER_NAMES, _noop),
    )
    _leaf(modules, "vllm.v1.kv_cache_interface", KVQuantMode=KVQuantMode)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return triton_mod


def _load_shim(monkeypatch, *, batch_invariant=False):
    """Load the sidecar source under its production module name."""
    _install_vllm_stubs(monkeypatch, batch_invariant=batch_invariant)
    spec = importlib.util.spec_from_file_location(_MODULE_FQ, _SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _MODULE_FQ, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def shim(monkeypatch):
    return _load_shim(monkeypatch)


def _last(kernel):
    assert kernel.launches, f"{kernel.fn.__name__} was never launched"
    return kernel.launches[-1]


def _unified_kwargs(**overrides):
    """Fresh varlen-shaped arguments for ``unified_attention``.

    Defaults describe a 2-sequence GQA-4 prefill batch: 7 tokens, 8 query
    heads over 2 KV heads, head size 64, page size 16, no window.
    """
    num_seqs = overrides.pop("num_seqs", 2)
    num_query_heads = overrides.pop("num_query_heads", 8)
    num_kv_heads = overrides.pop("num_kv_heads", 2)
    head_size = overrides.pop("head_size", 64)
    dtype = overrides.pop("dtype", torch.float16)
    q = torch.zeros(7, num_query_heads, head_size, dtype=dtype)
    k = torch.zeros(4, 16, num_kv_heads, head_size, dtype=dtype)
    kwargs = dict(
        q=q,
        k=k,
        v=torch.zeros_like(k),
        out=torch.zeros_like(q),
        cu_seqlens_q=torch.zeros(num_seqs + 1, dtype=torch.int32),
        max_seqlen_q=3,
        seqused_k=torch.ones(num_seqs, dtype=torch.int32),
        max_seqlen_k=12,
        softmax_scale=0.125,
        causal=True,
        window_size=(-1, -1),
        block_table=torch.zeros(num_seqs, 4, dtype=torch.int32),
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )
    kwargs.update(overrides)
    return kwargs


def _segment_buffers(num_tokens=7, num_query_heads=8, segments=2):
    """The 3D-kernel resources that must all be present for segmentation."""
    return dict(
        seq_threshold_3D=8,
        num_par_softmax_segments=segments,
        softmax_segm_output=torch.zeros(num_tokens, num_query_heads, segments, 128),
        softmax_segm_max=torch.zeros(num_tokens, num_query_heads, segments),
        softmax_segm_expsum=torch.zeros(num_tokens, num_query_heads, segments),
    )


# ---------------------------------------------------------------------------
# module contract
# ---------------------------------------------------------------------------


class TestShimModuleContract:
    """Constants the sidecar binds at import time."""

    def test_module_level_constants(self, shim):
        assert shim.is_batch_invariant is False
        assert shim.float8_info.dtype == torch.finfo(torch.float8_e4m3fn).dtype
        assert shim.float8_info.min == -448.0
        assert shim.logger.name == _MODULE_FQ

    def test_kernel_fp8_defaults_come_from_module_finfo(self, shim):
        finfo = torch.finfo(torch.float8_e4m3fn)
        params = inspect.signature(shim.kernel_unified_attention.fn).parameters
        assert params["FP8_MIN"].default == finfo.min
        assert params["FP8_MAX"].default == finfo.max
        assert params["KV_QUANT_MODE"].default == 0
        assert params["CHUNK_LOOKBACK"].default == -1
        assert params["CHUNK_SIZE"].default == -1
        reduce_params = inspect.signature(shim.reduce_segments.fn).parameters
        assert reduce_params["FP8_MIN"].default == finfo.min
        assert reduce_params["FP8_MAX"].default == finfo.max

    def test_jit_wrapped_kernels_keep_their_functions(self, shim):
        assert shim._cast_kv_tile.fn.__name__ == "_cast_kv_tile"
        assert shim.kernel_unified_attention.fn.__name__ == "kernel_unified_attention"
        assert shim.reduce_segments.fn.__name__ == "reduce_segments"


# ---------------------------------------------------------------------------
# tile heuristics
# ---------------------------------------------------------------------------


class TestTileHeuristics:
    """The Gemma3-signature detection and tile-size selection."""

    @pytest.mark.parametrize(
        ("head_size", "sliding_window", "expected"),
        [
            (128, 1024, True),
            (256, 1024, True),
            (64, 1024, False),
            (128, 4096, False),
            (256, 2047, False),
            (128, 0, False),
        ],
    )
    def test_gemma3_signature(self, shim, head_size, sliding_window, expected):
        assert shim._is_gemma3_attention(head_size, sliding_window) is expected

    @pytest.mark.parametrize(
        ("head_size", "sliding_window", "element_size", "is_prefill", "expected"),
        [
            (128, 1024, 2, False, 32),
            (256, 1024, 1, True, 32),
            (128, 4096, 2, True, 32),
            (64, 0, 2, True, 32),
            (64, 0, 2, False, 16),
            (64, 0, 1, False, 32),
            (96, 1024, 2, False, 16),
        ],
    )
    def test_tile_size(
        self,
        shim,
        head_size,
        sliding_window,
        element_size,
        is_prefill,
        expected,
    ):
        assert (
            shim._get_tile_size(head_size, sliding_window, element_size, is_prefill)
            == expected
        )


# ---------------------------------------------------------------------------
# argument validation
# ---------------------------------------------------------------------------


class TestUnifiedValidation:
    """Checks that fire before any kernel launch."""

    def test_non_causal_is_rejected(self, shim):
        with pytest.raises(AssertionError, match="causal"):
            shim.unified_attention(**_unified_kwargs(causal=False))

    def test_q_descale_is_rejected(self, shim):
        with pytest.raises(AssertionError, match="Q scales"):
            shim.unified_attention(**_unified_kwargs(q_descale=torch.ones(1)))

    def test_sink_head_count_is_validated(self, shim):
        with pytest.raises(AssertionError, match="Sinks must be num_query_heads"):
            shim.unified_attention(**_unified_kwargs(sinks=torch.zeros(4)))

    @pytest.mark.parametrize("shape", [(2, 4), (6,)])
    def test_mm_prefix_range_must_be_3d(self, shim, shape):
        with pytest.raises(ValueError, match="Unsupported mm_prefix_range shape"):
            shim.unified_attention(
                **_unified_kwargs(mm_prefix_range=torch.zeros(shape))
            )

    def test_3d_mm_prefix_range_enables_prefix_lm(self, shim):
        mm_prefix = torch.zeros(2, 2, 2)
        shim.unified_attention(**_unified_kwargs(mm_prefix_range=mm_prefix))
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["USE_MM_PREFIX"] is True
        assert kw["MAX_MM_RANGES"] == 2
        assert kw["mm_prefix_range_ptr"] is mm_prefix

    @pytest.mark.parametrize(
        "mode",
        [KVQuantMode.INT8_PER_TOKEN_HEAD, KVQuantMode.FP8_PER_TOKEN_HEAD],
    )
    def test_per_token_head_quant_requires_scale_caches(self, shim, mode):
        with pytest.raises(
            AssertionError, match="requires k_scale_cache / v_scale_cache"
        ):
            shim.unified_attention(**_unified_kwargs(kv_quant_mode=mode))


# ---------------------------------------------------------------------------
# BLOCK_M/BLOCK_Q arithmetic
# ---------------------------------------------------------------------------


class TestUnifiedBlockMath:
    """BLOCK_M/BLOCK_Q adapt to the queries-per-KV group size."""

    @pytest.mark.parametrize(
        ("q_heads", "kv_heads", "block_m", "block_q"),
        [
            (2, 2, 16, 16),
            (8, 2, 16, 4),
            (32, 1, 32, 1),
            (48, 1, 64, 1),
        ],
    )
    def test_group_size_drives_block_shape(
        self, shim, q_heads, kv_heads, block_m, block_q
    ):
        kwargs = _unified_kwargs(num_query_heads=q_heads, num_kv_heads=kv_heads)
        shim.unified_attention(**kwargs)
        grid, _, kw = _last(shim.kernel_unified_attention)
        assert kw["BLOCK_M"] == block_m
        assert kw["BLOCK_Q"] == block_q
        expected_blocks = kwargs["q"].shape[0] // block_q + len(kwargs["seqused_k"])
        assert grid == (expected_blocks, kv_heads)

    @pytest.mark.parametrize(
        ("head_size", "padded"),
        [(64, 64), (96, 128), (120, 128)],
    )
    def test_head_size_is_padded_to_power_of_two(self, shim, head_size, padded):
        shim.unified_attention(**_unified_kwargs(head_size=head_size))
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["HEAD_SIZE"] == head_size
        assert kw["HEAD_SIZE_PADDED"] == padded


# ---------------------------------------------------------------------------
# IS_3D kernel selection
# ---------------------------------------------------------------------------


class TestUnifiedKernelSelection:
    """The IS_3D launch choice and both launch contracts."""

    def test_default_prefill_launches_2d_only(self, shim):
        kwargs = _unified_kwargs()
        shim.unified_attention(**kwargs)
        grid, args, kw = _last(shim.kernel_unified_attention)
        assert grid == (3, 2)
        assert args == ()  # fully keyword-driven launch
        assert kw["IS_3D"] is False
        assert kw["NUM_SEGMENTS_PER_SEQ"] == 1
        assert kw["TILE_SIZE"] == 32
        assert shim.reduce_segments.launches == []
        # pointers are forwarded from the caller's tensors
        assert kw["output_ptr"] is kwargs["out"]
        assert kw["segm_output_ptr"] is kwargs["out"]  # 2D stores straight to out
        assert kw["segm_max_ptr"] is kwargs["out"]
        assert kw["segm_expsum_ptr"] is kwargs["out"]
        assert kw["query_ptr"] is kwargs["q"]
        assert kw["key_cache_ptr"] is kwargs["k"]
        assert kw["value_cache_ptr"] is kwargs["v"]
        assert kw["block_tables_ptr"] is kwargs["block_table"]
        assert kw["seq_lens_ptr"] is kwargs["seqused_k"]
        assert kw["query_start_len_ptr"] is kwargs["cu_seqlens_q"]
        assert kw["sink_ptr"] is None
        assert kw["alibi_slopes_ptr"] is None
        assert kw["qq_bias_ptr"] is None
        assert kw["mm_prefix_range_ptr"] is None
        assert kw["k_scale_cache_ptr"] is kwargs["k"]  # non-quant fallback
        assert kw["v_scale_cache_ptr"] is kwargs["v"]
        # scalars and layout constants
        assert kw["scale"] == 0.125
        assert kw["k_scale"] is None
        assert kw["v_scale"] is None
        assert kw["out_scale"] == 1.0
        assert kw["softcap"] == 0.0
        assert kw["num_query_heads"] == 8
        assert kw["num_queries_per_kv"] == 4
        assert kw["BLOCK_SIZE"] == 16
        assert kw["HEAD_SIZE"] == 64
        assert kw["HEAD_SIZE_PADDED"] == 64
        assert kw["BLOCK_M"] == 16
        assert kw["BLOCK_Q"] == 4
        assert kw["num_seqs"] == 2
        assert kw["SLIDING_WINDOW"] == 0
        assert kw["USE_ALIBI_SLOPES"] is False
        assert kw["USE_ALIBI_SQRT"] is False
        assert kw["USE_QQ_BIAS"] is False
        assert kw["USE_SOFTCAP"] is False
        assert kw["USE_SINKS"] is False
        assert kw["USE_MM_PREFIX"] is False
        assert kw["MAX_MM_RANGES"] == 0
        assert kw["USE_FP8"] is False
        assert kw["KV_QUANT_MODE"] is KVQuantMode.NONE
        assert kw["CHUNK_LOOKBACK"] == -1
        assert kw["CHUNK_SIZE"] == -1
        # strides are forwarded from the caller's tensors
        assert kw["block_table_stride"] == kwargs["block_table"].stride(0)
        assert kw["query_stride_0"] == kwargs["q"].stride(0)
        assert kw["query_stride_1"] == kwargs["q"].stride(1)
        assert kw["output_stride_0"] == kwargs["out"].stride(0)
        assert kw["output_stride_1"] == kwargs["out"].stride(1)
        assert kw["qq_bias_stride_0"] == 0
        assert kw["stride_k_cache_0"] == kwargs["k"].stride(0)
        assert kw["stride_k_cache_1"] == kwargs["k"].stride(1)
        assert kw["stride_k_cache_2"] == kwargs["k"].stride(2)
        assert kw["stride_k_cache_3"] == kwargs["k"].stride(3)
        assert kw["stride_v_cache_1"] == kwargs["v"].stride(1)
        assert kw["stride_ks_blk"] == 0
        assert kw["stride_ks_slot"] == 0
        assert kw["stride_ks_head"] == 0
        assert kw["stride_vs_blk"] == 0
        assert kw["stride_vs_slot"] == 0
        assert kw["stride_vs_head"] == 0

    @pytest.mark.parametrize(
        "missing",
        [
            "seq_threshold_3D",
            "num_par_softmax_segments",
            "softmax_segm_output",
            "softmax_segm_max",
            "softmax_segm_expsum",
        ],
    )
    def test_missing_segment_resource_keeps_2d(self, shim, missing):
        kwargs = _unified_kwargs(max_seqlen_q=1, **_segment_buffers())
        kwargs[missing] = None
        shim.unified_attention(**kwargs)
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["IS_3D"] is False
        assert kw["NUM_SEGMENTS_PER_SEQ"] == 1
        assert shim.reduce_segments.launches == []

    @pytest.mark.parametrize("max_seqlen_q", [2, 3])
    def test_prefill_workload_keeps_2d(self, shim, max_seqlen_q):
        kwargs = _unified_kwargs(max_seqlen_q=max_seqlen_q, **_segment_buffers())
        shim.unified_attention(**kwargs)
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["IS_3D"] is False
        assert shim.reduce_segments.launches == []

    def test_sequence_count_above_threshold_keeps_2d(self, shim):
        kwargs = _unified_kwargs(num_seqs=9, max_seqlen_q=1, **_segment_buffers())
        shim.unified_attention(**kwargs)
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["IS_3D"] is False
        assert shim.reduce_segments.launches == []

    def test_sequence_count_at_threshold_uses_3d(self, shim):
        kwargs = _unified_kwargs(num_seqs=8, max_seqlen_q=1, **_segment_buffers())
        shim.unified_attention(**kwargs)
        grid, _, kw = _last(shim.kernel_unified_attention)
        assert grid == (9, 2, 2)  # 7 // 4 q-blocks + 8 sequences
        assert kw["IS_3D"] is True
        assert shim.reduce_segments.launches

    def test_batch_invariant_mode_keeps_2d(self, monkeypatch):
        module = _load_shim(monkeypatch, batch_invariant=True)
        assert module.is_batch_invariant is True
        kwargs = _unified_kwargs(max_seqlen_q=1, **_segment_buffers())
        module.unified_attention(**kwargs)
        _, _, kw = _last(module.kernel_unified_attention)
        assert kw["IS_3D"] is False
        assert module.reduce_segments.launches == []

    def test_full_segment_resources_launch_3d_and_reduce(self, shim):
        kwargs = _unified_kwargs(max_seqlen_q=1, **_segment_buffers())
        shim.unified_attention(**kwargs)
        grid, _, kw = _last(shim.kernel_unified_attention)
        assert grid == (3, 2, 2)
        assert kw["IS_3D"] is True
        assert kw["TILE_SIZE"] == 16  # decode tile for 2-byte elements
        assert kw["BLOCK_M"] == 16
        assert kw["BLOCK_Q"] == 4
        assert kw["NUM_SEGMENTS_PER_SEQ"] == 2
        assert kw["output_ptr"] is kwargs["out"]
        assert kw["segm_output_ptr"] is kwargs["softmax_segm_output"]
        assert kw["segm_max_ptr"] is kwargs["softmax_segm_max"]
        assert kw["segm_expsum_ptr"] is kwargs["softmax_segm_expsum"]
        assert kw["query_ptr"] is kwargs["q"]
        assert kw["num_seqs"] == 2
        assert kw["USE_FP8"] is False
        assert kw["out_scale"] == 1.0

        reduce_grid, _, rkw = _last(shim.reduce_segments)
        assert reduce_grid == (7, 8)
        assert rkw["output_ptr"] is kwargs["out"]
        assert rkw["segm_output_ptr"] is kwargs["softmax_segm_output"]
        assert rkw["segm_max_ptr"] is kwargs["softmax_segm_max"]
        assert rkw["segm_expsum_ptr"] is kwargs["softmax_segm_expsum"]
        assert rkw["seq_lens_ptr"] is kwargs["seqused_k"]
        assert rkw["query_start_len_ptr"] is kwargs["cu_seqlens_q"]
        assert rkw["num_seqs"] == 2
        assert rkw["num_query_heads"] == 8
        assert rkw["NUM_SEGMENTS_PER_SEQ"] == 2
        assert rkw["TILE_SIZE"] == 16
        assert rkw["HEAD_SIZE"] == 64
        assert rkw["HEAD_SIZE_PADDED"] == 64
        assert rkw["BLOCK_Q"] == 4
        assert rkw["USE_FP8"] is False
        assert rkw["out_scale_inv"] == 1.0
        assert rkw["output_stride_0"] == kwargs["out"].stride(0)
        assert rkw["output_stride_1"] == kwargs["out"].stride(1)
        assert rkw["block_table_stride"] == kwargs["block_table"].stride(0)


# ---------------------------------------------------------------------------
# optional-feature plumbing
# ---------------------------------------------------------------------------


class TestUnifiedLaunchConfig:
    """Optional features flow into the kernel launch constants."""

    def test_alibi_qq_bias_and_sinks_enable_flags(self, shim):
        kwargs = _unified_kwargs(
            alibi_slopes=torch.full((8,), 0.5),
            qq_bias=torch.zeros(7, 7),
            sinks=torch.full((8,), 1.0),
            use_alibi_sqrt=True,
        )
        shim.unified_attention(**kwargs)
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["USE_ALIBI_SLOPES"] is True
        assert kw["alibi_slopes_ptr"] is kwargs["alibi_slopes"]
        assert kw["USE_ALIBI_SQRT"] is True
        assert kw["USE_QQ_BIAS"] is True
        assert kw["qq_bias_ptr"] is kwargs["qq_bias"]
        assert kw["qq_bias_stride_0"] == kwargs["qq_bias"].stride(0)
        assert kw["USE_SINKS"] is True
        assert kw["sink_ptr"] is kwargs["sinks"]

    @pytest.mark.parametrize(
        ("softcap", "expected"),
        [(30.0, True), (0.0, False), (-1.0, False)],
    )
    def test_softcap_flag_follows_sign(self, shim, softcap, expected):
        shim.unified_attention(**_unified_kwargs(softcap=softcap))
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["USE_SOFTCAP"] is expected
        assert kw["softcap"] == softcap

    def test_output_scale_inverts_into_fp8_launch(self, shim):
        shim.unified_attention(**_unified_kwargs(output_scale=0.5))
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["USE_FP8"] is True
        assert kw["out_scale"] == 2.0

    def test_reduce_receives_inverted_scale_on_3d_path(self, shim):
        shim.unified_attention(
            **_unified_kwargs(max_seqlen_q=1, output_scale=0.5, **_segment_buffers())
        )
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["USE_FP8"] is True
        assert kw["out_scale"] == 2.0
        _, _, rkw = _last(shim.reduce_segments)
        assert rkw["USE_FP8"] is True
        assert rkw["out_scale_inv"] == 2.0

    @pytest.mark.parametrize(
        ("window_size", "sliding_window"),
        [((127, 0), 128), ((-1, -1), 0), ((-5, -1), -4)],
    )
    def test_window_size_maps_to_sliding_window_plus_one(
        self, shim, window_size, sliding_window
    ):
        shim.unified_attention(**_unified_kwargs(window_size=window_size))
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["SLIDING_WINDOW"] == sliding_window
        assert kw["CHUNK_LOOKBACK"] == -1
        assert kw["CHUNK_SIZE"] == -1

    def test_gemma3_signature_selects_tile_32_on_both_paths(self, shim):
        shim.unified_attention(**_unified_kwargs(head_size=128, window_size=(1023, 0)))
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["TILE_SIZE"] == 32
        shim.unified_attention(
            **_unified_kwargs(
                head_size=128,
                window_size=(1023, 0),
                max_seqlen_q=1,
                **_segment_buffers(),
            )
        )
        _, _, kw3 = _last(shim.kernel_unified_attention)
        assert kw3["TILE_SIZE"] == 32

    def test_fp8_queries_keep_decode_tile_at_32(self, shim):
        shim.unified_attention(
            **_unified_kwargs(
                max_seqlen_q=1, dtype=torch.float8_e4m3fn, **_segment_buffers()
            )
        )
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["TILE_SIZE"] == 32


# ---------------------------------------------------------------------------
# chunked-lookback sliding windows
# ---------------------------------------------------------------------------


class TestChunkedLookback:
    """The chunk_size arithmetic gated by window and chunk_lookback."""

    def test_chunk_lookback_without_window_is_reset(self, shim):
        shim.unified_attention(
            **_unified_kwargs(window_size=(-1, -1), chunk_lookback=4)
        )
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["CHUNK_LOOKBACK"] == -1
        assert kw["CHUNK_SIZE"] == -1

    @pytest.mark.parametrize(
        ("window_size", "chunk_lookback", "expected_size"),
        [
            ((127, 0), 3, 32),
            ((15, 0), 0, 16),
            ((1, 0), 1, 1),
        ],
    )
    def test_window_and_chunk_lookback_compute_chunk_size(
        self, shim, window_size, chunk_lookback, expected_size
    ):
        shim.unified_attention(
            **_unified_kwargs(window_size=window_size, chunk_lookback=chunk_lookback)
        )
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["CHUNK_LOOKBACK"] == chunk_lookback
        assert kw["CHUNK_SIZE"] == expected_size
        assert kw["SLIDING_WINDOW"] == 1 + window_size[0]

    def test_chunk_size_must_be_positive(self, shim):
        with pytest.raises(AssertionError, match="sliding_window must be"):
            shim.unified_attention(
                **_unified_kwargs(window_size=(1, 0), chunk_lookback=2)
            )
        assert shim.kernel_unified_attention.launches == []


# ---------------------------------------------------------------------------
# KV quantization dispatch
# ---------------------------------------------------------------------------


class TestKVQuantModes:
    """Per-token-head scale caches vs per-tensor descale plumbing."""

    @pytest.mark.parametrize(
        "mode_name",
        ["INT8_PER_TOKEN_HEAD", "FP8_PER_TOKEN_HEAD"],
    )
    def test_per_token_head_scales_forward_cache_strides(self, shim, mode_name):
        mode = KVQuantMode[mode_name]
        k_cache = torch.ones(4, 16, 2)
        v_cache = torch.ones(2, 8, 4)
        kwargs = _unified_kwargs(
            kv_quant_mode=mode,
            k_scale_cache=k_cache,
            v_scale_cache=v_cache,
        )
        shim.unified_attention(**kwargs)
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["KV_QUANT_MODE"] is mode
        assert kw["stride_ks_blk"] == 32
        assert kw["stride_ks_slot"] == 2
        assert kw["stride_ks_head"] == 1
        assert kw["stride_vs_blk"] == 32
        assert kw["stride_vs_slot"] == 4
        assert kw["stride_vs_head"] == 1
        assert kw["k_scale_cache_ptr"] is k_cache
        assert kw["v_scale_cache_ptr"] is v_cache

    def test_fp8_per_tensor_forwards_descales_without_strides(self, shim):
        kwargs = _unified_kwargs(
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            k_descale=0.5,
            v_descale=0.25,
        )
        shim.unified_attention(**kwargs)
        _, _, kw = _last(shim.kernel_unified_attention)
        assert kw["KV_QUANT_MODE"] is KVQuantMode.FP8_PER_TENSOR
        assert kw["k_scale"] == 0.5
        assert kw["v_scale"] == 0.25
        for stride_name in (
            "stride_ks_blk",
            "stride_ks_slot",
            "stride_ks_head",
            "stride_vs_blk",
            "stride_vs_slot",
            "stride_vs_head",
        ):
            assert kw[stride_name] == 0
        assert kw["k_scale_cache_ptr"] is kwargs["k"]
        assert kw["v_scale_cache_ptr"] is kwargs["v"]
