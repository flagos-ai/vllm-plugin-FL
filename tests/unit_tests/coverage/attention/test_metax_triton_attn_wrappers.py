# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the MetaX triton attention wrappers.

``vllm_fl/dispatch/backends/vendor/metax/impl/attention/ops/`` ships two
kernel-wrapper modules. On a triton-less CPU host both are loaded through
``spec_from_file_location`` under a fabricated ``vllm`` graph whose
``vllm.triton_utils`` hands out a recording triton double: ``@triton.jit``
returns a kernel object that captures every ``kernel[grid](...)`` launch.
The non-kernel logic is then asserted directly:

* ``triton_unified_attention`` — argument validation, mm_prefix_range ndim
  handling, BLOCK_M/BLOCK_Q arithmetic, the Gemma3/prefill/fp8 tile
  selection, the alibi/qq_bias/sinks/softcap/scale plumbing and the 2D vs
  3D kernel choice including the segment-reduce epilogue;
* ``triton_decode_attention`` — the maca/hip launch configuration, the
  ``packaging.version`` gate on the triton version, the stage-1
  normal/grouped grids, the softmax-reduce launch and the MHA vs GQA
  dispatch.

The ``@triton.jit`` kernel bodies are execution boundaries (real triton
compilation); they are intentionally not covered here.
"""

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_OPS_DIR = (
    Path(__file__).resolve().parents[4]
    / "vllm_fl/dispatch/backends/vendor/metax/impl/attention/ops"
)
_UNIFIED_FQ = (
    "vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops.triton_unified_attention"
)
_DECODE_FQ = (
    "vllm_fl.dispatch.backends.vendor.metax.impl.attention.ops.triton_decode_attention"
)


class _RecordingKernel:
    """Test double for a ``@triton.jit`` kernel.

    ``kernel[grid](...)`` appends ``(grid, args, kwargs)`` to ``launches``;
    the wrapped function object stays reachable as ``fn`` so the
    decoration contract can be asserted too.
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


def _cdiv(numerator, denominator):
    return -(-numerator // denominator)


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


def _install_vllm_stubs(monkeypatch, *, triton_version="3.2.0", is_rocm=False):
    """Install the fabricated vllm graph both modules import through.

    Everything lands in ``sys.modules`` via ``monkeypatch.setitem`` so the
    teardown leaves zero residue; the real vllm is never touched.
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
    triton_mod.__version__ = triton_version
    triton_mod.jit = _RecordingKernel
    triton_mod.next_power_of_2 = _next_power_of_2
    triton_mod.cdiv = _cdiv
    _leaf(modules, "vllm.triton_utils", tl=tl_mod, triton=triton_mod)
    _leaf(modules, "vllm.logger", init_logger=lambda name: logging.getLogger(name))
    _leaf(
        modules,
        "vllm.platforms",
        current_platform=SimpleNamespace(
            fp8_dtype=lambda: torch.float8_e4m3fn,
            is_rocm=lambda: is_rocm,
        ),
    )
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return triton_mod


def _load_ops_module(monkeypatch, fq, filename):
    """Load a real ops source file under its production module name."""
    spec = importlib.util.spec_from_file_location(fq, _OPS_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, fq, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def unified(monkeypatch):
    _install_vllm_stubs(monkeypatch)
    return _load_ops_module(monkeypatch, _UNIFIED_FQ, "triton_unified_attention.py")


@pytest.fixture
def decode(monkeypatch):
    _install_vllm_stubs(monkeypatch)
    return _load_ops_module(monkeypatch, _DECODE_FQ, "triton_decode_attention.py")


def _load_decode(monkeypatch, *, triton_version="3.2.0", is_rocm=False):
    _install_vllm_stubs(monkeypatch, triton_version=triton_version, is_rocm=is_rocm)
    return _load_ops_module(monkeypatch, _DECODE_FQ, "triton_decode_attention.py")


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


def _decode_tensors(
    *,
    batch=2,
    head_num=8,
    kv_heads=2,
    head_dim=64,
    v_dim=64,
    splits=4,
):
    """Paged decode attention tensors: 2 requests, 8 heads, 4 KV splits."""
    return dict(
        q=torch.zeros(batch, head_num, head_dim),
        k_buffer=torch.zeros(8, 16, kv_heads, head_dim),
        v_buffer=torch.zeros(8, 16, kv_heads, v_dim),
        o=torch.zeros(batch, head_num, v_dim),
        lse=torch.zeros(batch, head_num),
        req_to_token=torch.zeros(batch, 64, dtype=torch.int64),
        b_seq_len=torch.ones(batch, dtype=torch.int64),
        att_out=torch.zeros(batch, head_num, splits, v_dim + 1),
    )


# ---------------------------------------------------------------------------
# triton_unified_attention — tile heuristics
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
    def test_gemma3_signature(self, unified, head_size, sliding_window, expected):
        assert unified._is_gemma3_attention(head_size, sliding_window) is expected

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
        unified,
        head_size,
        sliding_window,
        element_size,
        is_prefill,
        expected,
    ):
        assert (
            unified._get_tile_size(head_size, sliding_window, element_size, is_prefill)
            == expected
        )


# ---------------------------------------------------------------------------
# triton_unified_attention — argument validation
# ---------------------------------------------------------------------------


class TestUnifiedValidation:
    """Checks that fire before any kernel launch."""

    def test_non_causal_is_rejected(self, unified):
        with pytest.raises(AssertionError, match="causal"):
            unified.unified_attention(**_unified_kwargs(causal=False))

    def test_q_descale_is_rejected(self, unified):
        with pytest.raises(AssertionError, match="Q scales"):
            unified.unified_attention(**_unified_kwargs(q_descale=torch.ones(1)))

    def test_sink_head_count_is_validated(self, unified):
        with pytest.raises(AssertionError, match="Sinks must be num_query_heads"):
            unified.unified_attention(**_unified_kwargs(sinks=torch.zeros(4)))

    @pytest.mark.parametrize("shape", [(2, 4), (6,)])
    def test_mm_prefix_range_must_be_3d(self, unified, shape):
        with pytest.raises(ValueError, match="Unsupported mm_prefix_range shape"):
            unified.unified_attention(
                **_unified_kwargs(mm_prefix_range=torch.zeros(shape))
            )

    def test_3d_mm_prefix_range_enables_prefix_lm(self, unified):
        mm_prefix = torch.zeros(2, 2, 2)
        unified.unified_attention(**_unified_kwargs(mm_prefix_range=mm_prefix))
        _, _, kw = _last(unified.kernel_unified_attention_2d)
        assert kw["USE_MM_PREFIX"] is True
        assert kw["MAX_MM_RANGES"] == 2
        assert kw["mm_prefix_range_ptr"] is mm_prefix


# ---------------------------------------------------------------------------
# triton_unified_attention — BLOCK_M/BLOCK_Q arithmetic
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
        self, unified, q_heads, kv_heads, block_m, block_q
    ):
        kwargs = _unified_kwargs(num_query_heads=q_heads, num_kv_heads=kv_heads)
        unified.unified_attention(**kwargs)
        grid, _, kw = _last(unified.kernel_unified_attention_2d)
        assert kw["BLOCK_M"] == block_m
        assert kw["BLOCK_Q"] == block_q
        expected_blocks = kwargs["q"].shape[0] // block_q + len(kwargs["seqused_k"])
        assert grid == (expected_blocks, kv_heads)

    @pytest.mark.parametrize(
        ("head_size", "padded"),
        [(64, 64), (96, 128), (120, 128)],
    )
    def test_head_size_is_padded_to_power_of_two(self, unified, head_size, padded):
        unified.unified_attention(**_unified_kwargs(head_size=head_size))
        _, _, kw = _last(unified.kernel_unified_attention_2d)
        assert kw["HEAD_SIZE"] == head_size
        assert kw["HEAD_SIZE_PADDED"] == padded


# ---------------------------------------------------------------------------
# triton_unified_attention — 2D vs 3D kernel selection
# ---------------------------------------------------------------------------


class TestUnifiedKernelSelection:
    """The 2D vs 3D kernel choice and both launch contracts."""

    def test_default_prefill_launches_2d_only(self, unified):
        kwargs = _unified_kwargs()
        unified.unified_attention(**kwargs)
        grid, _, kw = _last(unified.kernel_unified_attention_2d)
        assert grid == (3, 2)
        assert kw["TILE_SIZE"] == 32
        assert unified.kernel_unified_attention_3d.launches == []
        assert unified.reduce_segments.launches == []
        # pointers and strides are forwarded from the caller's tensors
        assert kw["output_ptr"] is kwargs["out"]
        assert kw["query_ptr"] is kwargs["q"]
        assert kw["key_cache_ptr"] is kwargs["k"]
        assert kw["value_cache_ptr"] is kwargs["v"]
        assert kw["block_tables_ptr"] is kwargs["block_table"]
        assert kw["seq_lens_ptr"] is kwargs["seqused_k"]
        assert kw["query_start_len_ptr"] is kwargs["cu_seqlens_q"]
        assert kw["BLOCK_SIZE"] == 16
        assert kw["HEAD_SIZE"] == 64
        assert kw["HEAD_SIZE_PADDED"] == 64
        assert kw["SLIDING_WINDOW"] == 0
        assert kw["USE_MM_PREFIX"] is False
        assert kw["MAX_MM_RANGES"] == 0
        assert kw["USE_FP8"] is False
        assert kw["out_scale"] == 1.0
        assert kw["scale"] == 0.125
        assert kw["num_seqs"] == 2
        assert kw["block_table_stride"] == kwargs["block_table"].stride(0)
        assert kw["query_stride_0"] == kwargs["q"].stride(0)
        assert kw["query_stride_1"] == kwargs["q"].stride(1)
        assert kw["output_stride_0"] == kwargs["out"].stride(0)
        assert kw["stride_k_cache_0"] == kwargs["k"].stride(0)
        assert kw["stride_v_cache_1"] == kwargs["v"].stride(1)
        assert kw["qq_bias_stride_0"] == 0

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
    def test_missing_segment_resource_keeps_2d(self, unified, missing):
        kwargs = _unified_kwargs(max_seqlen_q=1, **_segment_buffers())
        kwargs[missing] = None
        unified.unified_attention(**kwargs)
        assert unified.kernel_unified_attention_2d.launches
        assert unified.kernel_unified_attention_3d.launches == []
        assert unified.reduce_segments.launches == []

    def test_prefill_workload_keeps_2d(self, unified):
        kwargs = _unified_kwargs(max_seqlen_q=3, **_segment_buffers())
        unified.unified_attention(**kwargs)
        assert unified.kernel_unified_attention_2d.launches
        assert unified.kernel_unified_attention_3d.launches == []

    def test_sequence_count_above_threshold_keeps_2d(self, unified):
        kwargs = _unified_kwargs(num_seqs=9, max_seqlen_q=1, **_segment_buffers())
        unified.unified_attention(**kwargs)
        assert unified.kernel_unified_attention_2d.launches
        assert unified.kernel_unified_attention_3d.launches == []

    def test_full_segment_resources_launch_3d_and_reduce(self, unified):
        kwargs = _unified_kwargs(max_seqlen_q=1, **_segment_buffers())
        unified.unified_attention(**kwargs)
        assert unified.kernel_unified_attention_2d.launches == []

        grid, _, kw = _last(unified.kernel_unified_attention_3d)
        assert grid == (3, 2, 2)
        assert kw["NUM_SEGMENTS_PER_SEQ"] == 2
        assert kw["TILE_SIZE"] == 16  # decode tile for 2-byte elements
        assert kw["BLOCK_M"] == 16
        assert kw["BLOCK_Q"] == 4
        assert kw["segm_output_ptr"] is kwargs["softmax_segm_output"]
        assert kw["segm_max_ptr"] is kwargs["softmax_segm_max"]
        assert kw["segm_expsum_ptr"] is kwargs["softmax_segm_expsum"]
        assert kw["query_ptr"] is kwargs["q"]

        reduce_grid, _, rkw = _last(unified.reduce_segments)
        assert reduce_grid == (7, 8)
        assert rkw["output_ptr"] is kwargs["out"]
        assert rkw["NUM_SEGMENTS_PER_SEQ"] == 2
        assert rkw["TILE_SIZE"] == 16
        assert rkw["USE_FP8"] is False
        assert rkw["out_scale_inv"] == 1.0


# ---------------------------------------------------------------------------
# triton_unified_attention — optional-feature plumbing
# ---------------------------------------------------------------------------


class TestUnifiedLaunchConfig:
    """Optional features flow into the kernel launch constants."""

    def test_alibi_qq_bias_and_sinks_enable_flags(self, unified):
        kwargs = _unified_kwargs(
            alibi_slopes=torch.full((8,), 0.5),
            qq_bias=torch.zeros(7, 7),
            sinks=torch.full((8,), 1.0),
        )
        unified.unified_attention(**kwargs)
        _, _, kw = _last(unified.kernel_unified_attention_2d)
        assert kw["USE_ALIBI_SLOPES"] is True
        assert kw["alibi_slopes_ptr"] is kwargs["alibi_slopes"]
        assert kw["USE_QQ_BIAS"] is True
        assert kw["qq_bias_ptr"] is kwargs["qq_bias"]
        assert kw["qq_bias_stride_0"] == kwargs["qq_bias"].stride(0)
        assert kw["USE_SINKS"] is True
        assert kw["sink_ptr"] is kwargs["sinks"]

    def test_softcap_flag_follows_sign(self, unified):
        unified.unified_attention(**_unified_kwargs(softcap=30.0))
        _, _, kw = _last(unified.kernel_unified_attention_2d)
        assert kw["USE_SOFTCAP"] is True
        assert kw["softcap"] == 30.0

    def test_output_scale_inverts_into_fp8_launch(self, unified):
        unified.unified_attention(**_unified_kwargs(output_scale=0.5))
        _, _, kw = _last(unified.kernel_unified_attention_2d)
        assert kw["USE_FP8"] is True
        assert kw["out_scale"] == 2.0

    def test_reduce_receives_inverted_scale_on_3d_path(self, unified):
        unified.unified_attention(
            **_unified_kwargs(max_seqlen_q=1, output_scale=0.5, **_segment_buffers())
        )
        _, _, rkw = _last(unified.reduce_segments)
        assert rkw["USE_FP8"] is True
        assert rkw["out_scale_inv"] == 2.0

    def test_window_size_maps_to_sliding_window_plus_one(self, unified):
        unified.unified_attention(**_unified_kwargs(window_size=(127, 0)))
        _, _, kw = _last(unified.kernel_unified_attention_2d)
        assert kw["SLIDING_WINDOW"] == 128

    def test_gemma3_signature_selects_tile_32_on_both_paths(self, unified):
        unified.unified_attention(
            **_unified_kwargs(head_size=128, window_size=(1023, 0))
        )
        _, _, kw = _last(unified.kernel_unified_attention_2d)
        assert kw["TILE_SIZE"] == 32
        unified.unified_attention(
            **_unified_kwargs(
                head_size=128,
                window_size=(1023, 0),
                max_seqlen_q=1,
                **_segment_buffers(),
            )
        )
        _, _, kw3 = _last(unified.kernel_unified_attention_3d)
        assert kw3["TILE_SIZE"] == 32

    def test_fp8_queries_keep_decode_tile_at_32(self, unified):
        unified.unified_attention(
            **_unified_kwargs(
                max_seqlen_q=1, dtype=torch.float8_e4m3fn, **_segment_buffers()
            )
        )
        _, _, kw = _last(unified.kernel_unified_attention_3d)
        assert kw["TILE_SIZE"] == 32

    def test_jit_wrapped_kernels_keep_their_functions(self, unified):
        assert unified.cdiv_fn.fn.__name__ == "cdiv_fn"
        assert (
            unified.kernel_unified_attention_2d.fn.__name__
            == "kernel_unified_attention_2d"
        )


# ---------------------------------------------------------------------------
# triton_decode_attention — module contract and version gate
# ---------------------------------------------------------------------------


class TestDecodeModuleContract:
    """Module-level constants and the triton-version gate."""

    def test_maca_is_hardcoded_and_hip_follows_platform(self, decode):
        assert decode.is_maca_ is True
        assert decode.is_hip_ is False

    def test_rocm_platform_sets_hip(self, monkeypatch):
        module = _load_decode(monkeypatch, is_rocm=True)
        assert module.is_hip_ is True

    def test_old_triton_version_logs_ignore_hint(self, monkeypatch, caplog):
        _load_decode(monkeypatch, triton_version="3.1.0")
        assert any(
            "operation scheduled before its operands" in record.getMessage()
            for record in caplog.records
        )

    def test_triton_320_onwards_stays_silent(self, monkeypatch, caplog):
        _load_decode(monkeypatch, triton_version="3.3.0")
        assert not [
            record
            for record in caplog.records
            if "operation scheduled" in record.getMessage()
        ]

    def test_jit_wrapped_kernels_keep_their_functions(self, decode):
        assert decode.tanh.fn.__name__ == "tanh"
        assert decode._fwd_kernel_stage1.fn.__name__ == "_fwd_kernel_stage1"
        assert (
            decode._fwd_grouped_kernel_stage1.fn.__name__
            == "_fwd_grouped_kernel_stage1"
        )


# ---------------------------------------------------------------------------
# triton_decode_attention — stage-1 normal launch
# ---------------------------------------------------------------------------


class TestDecodeStage1Normal:
    """``_decode_att_m_fwd`` — the non-grouped stage-1 launch."""

    def test_maca_launch_contract(self, decode):
        t = _decode_tensors(head_num=8, kv_heads=2)
        decode._decode_att_m_fwd(
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            t["att_out"],
            t["req_to_token"],
            t["b_seq_len"],
            4,
            0.5,
            16,
            7.5,
        )
        grid, args, kw = _last(decode._fwd_kernel_stage1)
        assert grid == (2, 8, 4)
        assert kw["BLOCK_N"] == 8  # maca page-block
        assert kw["num_warps"] == 1  # maca grouped-query warp count
        assert kw["num_stages"] == 2
        assert kw["BLOCK_DMODEL"] == 64
        assert kw["BLOCK_DV"] == 64
        assert kw["NUM_KV_SPLITS"] == 4
        assert kw["PAGE_SIZE"] == 16
        assert kw["kv_group_num"] == 4
        assert kw["logit_cap"] == 7.5
        assert kw["Lk"] == 64
        assert kw["Lv"] == 64
        assert args[:7] == (
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            0.5,
            t["req_to_token"],
            t["b_seq_len"],
            t["att_out"],
        )
        assert args[7:] == (
            t["req_to_token"].stride(0),
            t["q"].stride(0),
            t["q"].stride(1),
            t["k_buffer"].stride(-3),
            t["k_buffer"].stride(-2),
            t["v_buffer"].stride(-3),
            t["v_buffer"].stride(-2),
            t["att_out"].stride(0),
            t["att_out"].stride(1),
            t["att_out"].stride(2),
        )

    def test_mha_keeps_default_warp_count(self, decode):
        t = _decode_tensors(head_num=8, kv_heads=8)
        decode._decode_att_m_fwd(
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            t["att_out"],
            t["req_to_token"],
            t["b_seq_len"],
            4,
            0.5,
            16,
            0.0,
        )
        _, _, kw = _last(decode._fwd_kernel_stage1)
        assert kw["kv_group_num"] == 1
        assert kw["num_warps"] == 4

    def test_non_maca_uses_upstream_block_and_warps(self, decode, monkeypatch):
        monkeypatch.setattr(decode, "is_maca_", False)
        t = _decode_tensors(head_num=8, kv_heads=2)
        decode._decode_att_m_fwd(
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            t["att_out"],
            t["req_to_token"],
            t["b_seq_len"],
            4,
            0.5,
            16,
            0.0,
        )
        _, _, kw = _last(decode._fwd_kernel_stage1)
        assert kw["BLOCK_N"] == 64
        assert kw["num_warps"] == 2


# ---------------------------------------------------------------------------
# triton_decode_attention — stage-1 grouped launch
# ---------------------------------------------------------------------------


class TestDecodeStage1Grouped:
    """``_decode_grouped_att_m_fwd`` — the grouped-query stage-1 launch."""

    def _call(self, module, t, logit_cap=7.5):
        module._decode_grouped_att_m_fwd(
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            t["att_out"],
            t["req_to_token"],
            t["b_seq_len"],
            4,
            0.5,
            16,
            logit_cap,
        )

    def test_maca_launch_contract(self, decode):
        t = _decode_tensors(head_dim=576, v_dim=512)
        self._call(decode, t)
        grid, args, kw = _last(decode._fwd_grouped_kernel_stage1)
        assert grid == (2, 2, 4)  # cdiv(8 heads, min(16, 4)) == 2
        assert kw["BLOCK_N"] == 16  # maca page-block
        assert kw["BLOCK_DMODEL"] == 512
        assert kw["BLOCK_DPE"] == 64
        assert kw["BLOCK_DV"] == 512
        assert kw["BLOCK_H"] == 16
        assert kw["scenario"] == "mla"  # maca kernel hint
        assert kw["num_stages"] == 1
        assert kw["num_warps"] == 4
        assert kw["q_head_num"] == 8
        assert kw["kv_group_num"] == 4
        assert kw["logit_cap"] == 7.5
        assert kw["Lk"] == 576
        assert kw["Lv"] == 512
        assert args[:7] == (
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            0.5,
            t["req_to_token"],
            t["b_seq_len"],
            t["att_out"],
        )

    def test_deepseek_288_split(self, decode):
        t = _decode_tensors(head_dim=288, v_dim=512)
        self._call(decode, t)
        _, _, kw = _last(decode._fwd_grouped_kernel_stage1)
        assert kw["BLOCK_DMODEL"] == 256
        assert kw["BLOCK_DPE"] == 32

    def test_generic_head_dim_disables_pe(self, decode):
        t = _decode_tensors(head_dim=64)
        self._call(decode, t)
        _, _, kw = _last(decode._fwd_grouped_kernel_stage1)
        assert kw["BLOCK_DMODEL"] == 64
        assert kw["BLOCK_DPE"] == 0

    def test_mla_grid_packs_heads_per_kv_group(self, decode):
        t = _decode_tensors(kv_heads=1)
        self._call(decode, t)
        grid, _, kw = _last(decode._fwd_grouped_kernel_stage1)
        assert kw["kv_group_num"] == 8
        assert grid == (2, 1, 4)  # cdiv(8, min(16, 8)) == 1

    def test_non_maca_uses_upstream_block(self, decode, monkeypatch):
        monkeypatch.setattr(decode, "is_maca_", False)
        t = _decode_tensors()
        self._call(decode, t)
        _, _, kw = _last(decode._fwd_grouped_kernel_stage1)
        assert kw["BLOCK_N"] == 32
        assert kw["num_stages"] == 2
        assert "scenario" not in kw


# ---------------------------------------------------------------------------
# triton_decode_attention — stage-2 softmax reduce
# ---------------------------------------------------------------------------


class TestDecodeSoftmaxReduce:
    """``_decode_softmax_reducev_fwd`` — the stage-2 launch."""

    def _call(self, module, t):
        module._decode_softmax_reducev_fwd(
            t["att_out"], t["q"], t["o"], t["lse"], t["v_buffer"], t["b_seq_len"], 4
        )

    def test_launch_contract(self, decode):
        t = _decode_tensors()
        self._call(decode, t)
        grid, args, kw = _last(decode._fwd_kernel_stage2)
        assert grid == (2, 8)
        assert kw["NUM_KV_SPLITS"] == 4
        assert kw["BLOCK_DV"] == 64
        assert kw["Lv"] == 64
        assert kw["num_warps"] == 4
        assert kw["num_stages"] == 2
        assert "waves_per_eu" not in kw
        assert args == (
            t["att_out"],
            t["o"],
            t["lse"],
            t["b_seq_len"],
            t["att_out"].stride(0),
            t["att_out"].stride(1),
            t["att_out"].stride(2),
            t["o"].stride(0),
            t["o"].stride(1),
            t["lse"].stride(0),
        )

    def test_hip_adds_amd_pipeline_hints(self, decode, monkeypatch):
        monkeypatch.setattr(decode, "is_hip_", True)
        t = _decode_tensors()
        self._call(decode, t)
        _, _, kw = _last(decode._fwd_kernel_stage2)
        assert kw["waves_per_eu"] == 4
        assert kw["matrix_instr_nonkdim"] == 16
        assert kw["kpack"] == 2


# ---------------------------------------------------------------------------
# triton_decode_attention — top-level dispatch
# ---------------------------------------------------------------------------


class TestDecodeAttentionDispatch:
    """``decode_attention_fwd`` — validation and the MHA vs GQA dispatch."""

    def test_split_count_must_match_logits(self, decode):
        t = _decode_tensors(splits=4)
        with pytest.raises(AssertionError):
            decode.decode_attention_fwd(
                t["q"],
                t["k_buffer"],
                t["v_buffer"],
                t["o"],
                t["lse"],
                t["req_to_token"],
                t["b_seq_len"],
                t["att_out"],
                3,
                0.5,
                16,
            )

    def test_mha_delegates_to_normal(self, decode, monkeypatch):
        calls = []
        monkeypatch.setattr(
            decode,
            "decode_attention_fwd_normal",
            lambda *args: calls.append(("normal", args)),
        )
        monkeypatch.setattr(
            decode,
            "decode_attention_fwd_grouped",
            lambda *args: calls.append(("grouped", args)),
        )
        t = _decode_tensors(head_num=8, kv_heads=8)
        decode.decode_attention_fwd(
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            t["o"],
            t["lse"],
            t["req_to_token"],
            t["b_seq_len"],
            t["att_out"],
            4,
            0.5,
            16,
        )
        assert [name for name, _ in calls] == ["normal"]

    def test_gqa_delegates_to_grouped(self, decode, monkeypatch):
        calls = []
        monkeypatch.setattr(
            decode,
            "decode_attention_fwd_normal",
            lambda *args: calls.append(("normal", args)),
        )
        monkeypatch.setattr(
            decode,
            "decode_attention_fwd_grouped",
            lambda *args: calls.append(("grouped", args)),
        )
        t = _decode_tensors(head_num=8, kv_heads=2)
        decode.decode_attention_fwd(
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            t["o"],
            t["lse"],
            t["req_to_token"],
            t["b_seq_len"],
            t["att_out"],
            4,
            0.5,
            16,
        )
        assert [name for name, _ in calls] == ["grouped"]

    def test_normal_forwards_to_stage1_and_reduce(self, decode, monkeypatch):
        calls = []
        monkeypatch.setattr(
            decode, "_decode_att_m_fwd", lambda *args: calls.append(("stage1", args))
        )
        monkeypatch.setattr(
            decode,
            "_decode_softmax_reducev_fwd",
            lambda *args: calls.append(("reduce", args)),
        )
        t = _decode_tensors()
        decode.decode_attention_fwd_normal(
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            t["o"],
            t["lse"],
            t["req_to_token"],
            t["b_seq_len"],
            t["att_out"],
            4,
            0.5,
            16,
            7.5,
        )
        assert calls == [
            (
                "stage1",
                (
                    t["q"],
                    t["k_buffer"],
                    t["v_buffer"],
                    t["att_out"],
                    t["req_to_token"],
                    t["b_seq_len"],
                    4,
                    0.5,
                    16,
                    7.5,
                ),
            ),
            (
                "reduce",
                (
                    t["att_out"],
                    t["q"],
                    t["o"],
                    t["lse"],
                    t["v_buffer"],
                    t["b_seq_len"],
                    4,
                ),
            ),
        ]

    def test_grouped_forwards_to_stage1_and_reduce(self, decode, monkeypatch):
        calls = []
        monkeypatch.setattr(
            decode,
            "_decode_grouped_att_m_fwd",
            lambda *args: calls.append(("stage1", args)),
        )
        monkeypatch.setattr(
            decode,
            "_decode_softmax_reducev_fwd",
            lambda *args: calls.append(("reduce", args)),
        )
        t = _decode_tensors()
        decode.decode_attention_fwd_grouped(
            t["q"],
            t["k_buffer"],
            t["v_buffer"],
            t["o"],
            t["lse"],
            t["req_to_token"],
            t["b_seq_len"],
            t["att_out"],
            4,
            0.5,
            16,
            7.5,
        )
        assert calls == [
            (
                "stage1",
                (
                    t["q"],
                    t["k_buffer"],
                    t["v_buffer"],
                    t["att_out"],
                    t["req_to_token"],
                    t["b_seq_len"],
                    4,
                    0.5,
                    16,
                    7.5,
                ),
            ),
            (
                "reduce",
                (
                    t["att_out"],
                    t["q"],
                    t["o"],
                    t["lse"],
                    t["v_buffer"],
                    t["b_seq_len"],
                    4,
                ),
            ),
        ]
