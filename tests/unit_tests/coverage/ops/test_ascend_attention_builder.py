# Copyright (c) 2026 BAAI. All rights reserved.

"""CPU contracts for the Ascend attention metadata builder and backend seql.

``vllm_fl/dispatch/backends/vendor/ascend/impl/attention.py`` imports the
vLLM attention contracts and ``torch_npu`` at module scope. Those runtimes are
not available on a CPU runner, so the source is loaded with a private
``__import__`` that answers the vLLM imports, ``torch_npu`` and the relative
``attention_mask`` import from in-memory stand-ins. Only the CPU-executable
seams are exercised: metadata construction, decode/prefill splitting, planar
KV block copies, the graph-capture guards and the forward argument guards.
"""

import builtins
import importlib.util
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SOURCE = _REPO_ROOT / "vllm_fl/dispatch/backends/vendor/ascend/impl/attention.py"
_MM_SOURCE = (
    _REPO_ROOT / "vllm_fl/dispatch/backends/vendor/ascend/impl/mm_encoder_attention.py"
)


class _CUDAGraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = 3


class _AttentionCGSupport(Enum):
    ALWAYS = 0
    NEVER = 1


class _AttentionType(Enum):
    DECODER = 0
    ENCODER_ONLY = 1
    ENCODER_DECODER = 2


class _AttentionBackendEnum(Enum):
    CUSTOM = 0


class _AttentionBackend:
    """Minimal stand-in for the vLLM attention backend base class."""


class _AttentionImpl:
    """Minimal stand-in for the vLLM attention implementation base class."""


class _AttentionLayer:
    """Minimal stand-in for the vLLM attention layer wrapper."""


class _CommonAttentionMetadata:
    """Base class for the Ascend metadata dataclass."""


class _AttentionMetadataBuilder:
    """Subscriptable stand-in for the generic upstream builder."""

    def __class_getitem__(cls, item):
        return cls


class _MaskBuilder:
    """Recording stand-in for ``AttentionMaskBuilder``."""

    instances = []

    def __init__(self, device):
        self.device = device
        self.calls = []
        _MaskBuilder.instances.append(self)

    def get_attn_mask(self, size, dtype):
        self.calls.append(("pooling", size, dtype))
        return ("pooling-mask", size, dtype)

    def get_mla_mask(self, dtype):
        self.calls.append(("mla", dtype))
        return ("mla-mask", dtype)

    def get_splitfuse_attn_mask(self):
        self.calls.append(("splitfuse",))
        return "splitfuse-mask"


def _register_backend(_enum):
    def decorate(cls):
        return cls

    return decorate


def _cdiv(a, b):
    return -(-a // b)


_VLLM_MODULES = {
    "vllm.config": ModuleType("vllm.config"),
    "vllm.forward_context": ModuleType("vllm.forward_context"),
    "vllm.utils.math_utils": ModuleType("vllm.utils.math_utils"),
    "vllm.utils.torch_utils": ModuleType("vllm.utils.torch_utils"),
    "vllm.v1.attention.backend": ModuleType("vllm.v1.attention.backend"),
    "vllm.v1.attention.backends.registry": ModuleType(
        "vllm.v1.attention.backends.registry"
    ),
}
_VLLM_MODULES["vllm.config"].CUDAGraphMode = _CUDAGraphMode
_VLLM_MODULES["vllm.config"].VllmConfig = object
_VLLM_MODULES["vllm.config"].get_current_vllm_config = lambda: None
_VLLM_MODULES["vllm.forward_context"].get_forward_context = lambda: None
_VLLM_MODULES["vllm.utils.math_utils"].cdiv = _cdiv
_VLLM_MODULES["vllm.utils.torch_utils"].get_dtype_size = lambda dtype: 2
_ATTN_BACKEND = _VLLM_MODULES["vllm.v1.attention.backend"]
_ATTN_BACKEND.AttentionBackend = _AttentionBackend
_ATTN_BACKEND.AttentionCGSupport = _AttentionCGSupport
_ATTN_BACKEND.AttentionImpl = _AttentionImpl
_ATTN_BACKEND.AttentionLayer = _AttentionLayer
_ATTN_BACKEND.AttentionMetadataBuilder = _AttentionMetadataBuilder
_ATTN_BACKEND.AttentionType = _AttentionType
_ATTN_BACKEND.CommonAttentionMetadata = _CommonAttentionMetadata
_REGISTRY = _VLLM_MODULES["vllm.v1.attention.backends.registry"]
_REGISTRY.AttentionBackendEnum = _AttentionBackendEnum
_REGISTRY.register_backend = _register_backend

_ATTENTION_MASK_MODULE = ModuleType("attention_mask")
_ATTENTION_MASK_MODULE.AttentionMaskBuilder = _MaskBuilder
_TORCH_NPU = ModuleType("torch_npu")
_RELATIVE_MODULES = {("attention_mask", 1): _ATTENTION_MASK_MODULE}
_REAL_IMPORT = builtins.__import__


def _source_import(name, globals=None, locals=None, fromlist=(), level=0):
    relative = _RELATIVE_MODULES.get((name, level))
    if relative is not None:
        return relative
    if level == 0 and name == "torch_npu":
        return _TORCH_NPU
    fake = _VLLM_MODULES.get(name)
    if fake is not None:
        return fake
    return _REAL_IMPORT(name, globals, locals, fromlist, level)


def _load(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {
        **vars(builtins),
        "__import__": _source_import,
    }
    # ``@dataclass`` resolves the defining module through ``sys.modules``.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[module_name]
    return module


_LOADED = False


def _load_under_test():
    """Load the attention sources once, at test time (never at collection)."""
    global _LOADED, attention, AscendAttentionMetadataBuilder, AscendAttentionBackend
    global AscendAttentionBackendImpl, AscendAttentionState, AscendMetadata
    global mm_attention
    if _LOADED:
        return
    attention = _load(_SOURCE, "_ascend_attention_under_test")
    AscendAttentionMetadataBuilder = attention.AscendAttentionMetadataBuilder
    AscendAttentionBackend = attention.AscendAttentionBackend
    AscendAttentionBackendImpl = attention.AscendAttentionBackendImpl
    AscendAttentionState = attention.AscendAttentionState
    AscendMetadata = attention.AscendMetadata
    mm_attention = _load_mm()
    _LOADED = True


@pytest.fixture(autouse=True)
def _isolate_module_state(monkeypatch):
    """Keep the class-level mask cache and module registry local to each test."""
    _load_under_test()
    monkeypatch.setattr(AscendAttentionMetadataBuilder, "_mask_builder", None)
    monkeypatch.setattr(AscendAttentionMetadataBuilder, "_mask_builder_device", None)
    monkeypatch.setattr(_MaskBuilder, "instances", [])
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    yield
    sys.modules.pop("_ascend_attention_under_test", None)
    sys.modules.pop("_ascend_mm_encoder_under_test", None)


def _builder(
    *,
    runner_type="generate",
    use_mla=False,
    decode_threshold=1,
    chunked_prefill=False,
    use_v2=False,
):
    builder = object.__new__(AscendAttentionMetadataBuilder)
    builder.vllm_config = SimpleNamespace(use_v2_model_runner=use_v2)
    builder.model_config = SimpleNamespace(
        runner_type=runner_type,
        use_mla=use_mla,
        max_model_len=4096,
    )
    builder.device = torch.device("cpu")
    builder.speculative_config = None
    builder.decode_threshold = decode_threshold
    builder.chunked_prefill_enabled = chunked_prefill
    return builder


_DEFAULT_ATTN_STATE = object()


def _common(
    *,
    num_reqs,
    num_actual_tokens,
    query_start_loc_cpu,
    seq_lens_cpu=None,
    max_query_len=1,
    block_table=None,
    slot_mapping=None,
    attn_state=_DEFAULT_ATTN_STATE,
    causal=True,
):
    if attn_state is _DEFAULT_ATTN_STATE:
        attn_state = AscendAttentionState.DecodeOnly
    metadata = SimpleNamespace(
        num_reqs=num_reqs,
        num_actual_tokens=num_actual_tokens,
        query_start_loc_cpu=torch.tensor(query_start_loc_cpu, dtype=torch.int32),
        max_query_len=max_query_len,
        block_table_tensor=block_table,
        slot_mapping=slot_mapping,
        attn_state=attn_state,
        causal=causal,
        seq_lens=torch.tensor(
            seq_lens_cpu if seq_lens_cpu is not None else [0] * num_reqs,
            dtype=torch.int32,
        ),
    )
    if seq_lens_cpu is not None:
        metadata._seq_lens_cpu = torch.tensor(seq_lens_cpu, dtype=torch.int32)
    return metadata


@pytest.mark.parametrize(
    ("runner_type", "use_mla", "expected"),
    [
        ("pooling", False, ("pooling-mask", 2048, torch.bool)),
        ("generate", True, ("mla-mask", torch.float16)),
        ("generate", False, "splitfuse-mask"),
    ],
)
def test_make_attention_mask_selects_each_upstream_path(runner_type, use_mla, expected):
    builder = _builder(runner_type=runner_type, use_mla=use_mla)

    mask = builder._make_attention_mask(AscendAttentionState.DecodeOnly)

    assert mask == expected
    assert len(_MaskBuilder.instances) == 1
    assert _MaskBuilder.instances[0].device == torch.device("cpu")


@pytest.mark.parametrize(
    "seq_lens_source",
    ["private", "public", "device"],
)
def test_build_prefers_authoritative_cpu_sequence_lengths(seq_lens_source):
    builder = _builder()
    metadata = _common(
        num_reqs=2,
        num_actual_tokens=2,
        query_start_loc_cpu=[0, 1, 2],
        slot_mapping=torch.tensor([0, 1]),
        block_table=torch.tensor([[0], [1]], dtype=torch.int32),
    )
    if seq_lens_source == "private":
        metadata._seq_lens_cpu = torch.tensor([5, 7], dtype=torch.int32)
        metadata.seq_lens_cpu = torch.tensor([100, 100], dtype=torch.int32)
    elif seq_lens_source == "public":
        metadata.seq_lens_cpu = torch.tensor([5, 7], dtype=torch.int32)
        metadata.seq_lens = torch.tensor([100, 100], dtype=torch.int32)
    else:
        metadata.seq_lens = torch.tensor([5, 7], dtype=torch.int32)

    result = builder.build(0, metadata)

    assert result.seq_lens_list == [5, 7]
    assert result.actual_seq_lengths_q == [1, 2]
    assert result.num_actual_tokens == 2
    assert result.num_decodes == 2
    assert result.num_prefills == 0
    assert result.attn_state is AscendAttentionState.DecodeOnly


@pytest.mark.parametrize(
    ("query_lens", "max_query_len", "expected"),
    [
        ([1, 1, 1], 1, (3, 0, 3, 0)),
        ([1, 4, 2], 4, (1, 2, 1, 6)),
        ([4, 2, 1], 4, (0, 3, 0, 7)),
    ],
)
def test_split_decodes_and_prefills_follows_query_threshold(
    query_lens, max_query_len, expected
):
    builder = _builder()
    starts = [0]
    for length in query_lens:
        starts.append(starts[-1] + length)
    metadata = _common(
        num_reqs=len(query_lens),
        num_actual_tokens=sum(query_lens),
        query_start_loc_cpu=starts,
        max_query_len=max_query_len,
    )

    assert builder._split_decodes_and_prefills(metadata) == expected


def test_split_decodes_and_prefills_honours_multi_token_threshold():
    builder = _builder(decode_threshold=3)
    metadata = _common(
        num_reqs=2,
        num_actual_tokens=7,
        query_start_loc_cpu=[0, 3, 7],
        max_query_len=4,
    )

    assert builder._split_decodes_and_prefills(metadata) == (1, 1, 3, 4)


def test_build_pads_dummy_fia_rows_to_query_prefix_width():
    builder = _builder()
    metadata = _common(
        num_reqs=3,
        num_actual_tokens=3,
        query_start_loc_cpu=[0, 1, 2, 3],
        slot_mapping=torch.tensor([0, 1, 2]),
        block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
    )
    metadata._seq_lens_cpu = torch.tensor([5, 6], dtype=torch.int32)

    result = builder.build(0, metadata)

    assert result.seq_lens_list == [5, 6, 1]
    assert result.seq_lens.tolist() == [5, 6, 1]
    assert result.block_tables.shape == (3, 2)
    assert result.block_tables[2].tolist() == [0, 0]
    assert result.actual_seq_lengths_q == [1, 2, 3]


def test_build_applies_v2_decode_padding_through_native_path():
    builder = _builder(use_v2=True)
    metadata = _common(
        num_reqs=4,
        num_actual_tokens=4,
        query_start_loc_cpu=[0, 1, 1, 1, 1],
        slot_mapping=torch.tensor([0, -1, -1, -1]),
        block_table=torch.tensor([[0], [0], [0], [0]], dtype=torch.int32),
    )
    metadata._seq_lens_cpu = torch.tensor([5, 0, 0, 0], dtype=torch.int32)

    result = builder.build(0, metadata)

    assert result.seq_lens_list == [5, 1, 1, 1]
    assert result.actual_seq_lengths_q == [1, 2, 3, 4]
    # The upstream buffers stay untouched.
    assert metadata._seq_lens_cpu.tolist() == [5, 0, 0, 0]
    assert metadata.query_start_loc_cpu.tolist() == [0, 1, 1, 1, 1]


def test_build_classifies_missing_state_for_v2_runner():
    builder = _builder(use_v2=True)
    metadata = _common(
        num_reqs=2,
        num_actual_tokens=1,
        query_start_loc_cpu=[0, 1, 1],
        slot_mapping=torch.tensor([0]),
        block_table=torch.tensor([[0], [0]], dtype=torch.int32),
        attn_state=None,
    )
    metadata._seq_lens_cpu = torch.tensor([6, 0], dtype=torch.int32)

    result = builder.build(0, metadata)

    assert result.attn_state is AscendAttentionState.DecodeOnly


def test_build_requires_an_attention_state_for_eager_runner():
    builder = _builder()
    metadata = _common(
        num_reqs=1,
        num_actual_tokens=1,
        query_start_loc_cpu=[0, 1],
        slot_mapping=torch.tensor([0]),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        attn_state=None,
    )

    with pytest.raises(AssertionError, match="attention state"):
        builder.build(0, metadata)


def test_build_for_graph_capture_only_supports_decode():
    builder = _builder()
    builder.build = lambda **kwargs: SimpleNamespace(attn_state=None)
    metadata = object()

    assert (
        builder.build_for_graph_capture(
            metadata, attn_state=AscendAttentionState.DecodeOnly
        ).attn_state
        is AscendAttentionState.DecodeOnly
    )
    assert (
        builder.build_for_cudagraph_capture(metadata).attn_state
        is AscendAttentionState.DecodeOnly
    )
    with pytest.raises(NotImplementedError, match="DecodeOnly"):
        builder.build_for_graph_capture(
            metadata, attn_state=AscendAttentionState.PrefillNoCache
        )


def test_batch_reorder_and_cascade_attention_are_disabled():
    builder = _builder()

    assert builder.reorder_batch(None, None) is False
    assert builder.use_cascade_attention() is False


def test_swap_blocks_copies_selected_planar_blocks():
    src = [torch.arange(8).view(4, 2), torch.arange(8, 16).view(4, 2)]
    dst = [torch.full((4, 2), -1), torch.full((4, 2), -1)]
    src_to_dst = torch.tensor([[3, 1], [0, 2]])

    AscendAttentionBackend.swap_blocks(src, dst, src_to_dst)

    assert dst[0][1].tolist() == src[0][3].tolist()
    assert dst[0][2].tolist() == src[0][0].tolist()
    assert dst[1][1].tolist() == src[1][3].tolist()
    assert dst[1][2].tolist() == src[1][0].tolist()
    assert dst[0][0].tolist() == [-1, -1]


def test_copy_blocks_copies_key_and_value_planes_in_place():
    kv_cache = torch.arange(2 * 4 * 2).view(2, 4, 2)
    src_to_dists = torch.tensor([[0, 2], [1, 3]])

    AscendAttentionBackend.copy_blocks([kv_cache], src_to_dists)

    torch.testing.assert_close(kv_cache[0][2], torch.tensor([0, 1]))
    torch.testing.assert_close(kv_cache[0][3], torch.tensor([2, 3]))
    torch.testing.assert_close(kv_cache[1][2], torch.tensor([8, 9]))
    torch.testing.assert_close(kv_cache[1][3], torch.tensor([10, 11]))


def test_kv_cache_shape_is_planar_blocks():
    assert AscendAttentionBackend.get_kv_cache_shape(4, 128, 2, 64) == (
        2,
        4,
        128,
        2,
        64,
    )


def test_customize_spec_keeps_two_planes_and_sizes_state_content():
    @dataclass
    class Spec:
        num_kv_heads: int
        head_size: int
        dtype: torch.dtype
        num_head_slots: int = 1
        state_content_bytes: int = 0

    spec = Spec(num_kv_heads=4, head_size=8, dtype=torch.float16)

    customized = AscendAttentionBackend.customize_spec(spec)

    assert customized.num_head_slots == 2
    assert customized.state_content_bytes == 4 * 8 * 2
    assert customized is not spec


def _impl(**config):
    impl = object.__new__(AscendAttentionBackendImpl)
    impl.vllm_config = SimpleNamespace(
        speculative_config=config.get("speculative_config"),
        quant_config=config.get("quant_config"),
    )
    impl.sinks = config.get("sinks")
    impl.attn_type = config.get("attn_type", _AttentionType.DECODER)
    return impl


def _decode_metadata():
    return AscendMetadata(attn_state=AscendAttentionState.DecodeOnly)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"speculative_config": object()}, "speculative"),
        ({"quant_config": object()}, "quantized"),
        ({"sinks": torch.zeros(1)}, "sinks"),
    ],
)
def test_regular_graph_capture_rejects_unsupported_features(config, message):
    impl = _impl(**config)

    with pytest.raises(NotImplementedError, match=message):
        impl._require_regular_graph_capture(
            _decode_metadata(), SimpleNamespace(layer_name="layer0")
        )


def test_regular_graph_capture_requires_decode_state():
    impl = _impl()
    metadata = AscendMetadata(attn_state=AscendAttentionState.ChunkedPrefill)

    with pytest.raises(NotImplementedError, match="DecodeOnly"):
        impl._require_regular_graph_capture(
            metadata, SimpleNamespace(layer_name="layer0")
        )


@pytest.mark.parametrize("layer", [None, SimpleNamespace(layer_name="")])
def test_regular_graph_capture_requires_layer_name(layer):
    impl = _impl()

    with pytest.raises(RuntimeError, match="layer_name"):
        impl._require_regular_graph_capture(_decode_metadata(), layer)


def test_regular_graph_capture_returns_layer_name():
    impl = _impl()

    assert (
        impl._require_regular_graph_capture(
            _decode_metadata(), SimpleNamespace(layer_name="model.layers.0")
        )
        == "model.layers.0"
    )


def test_forward_rejects_quantized_output_and_layer_scales():
    impl = _impl()
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)
    output = torch.zeros(1, 4)

    with pytest.raises(AssertionError, match="Output tensor"):
        impl.forward(layer, None, None, None, None, _decode_metadata())
    with pytest.raises(NotImplementedError, match="output quantization"):
        impl.forward(
            layer,
            None,
            None,
            None,
            None,
            _decode_metadata(),
            output=output,
            output_scale=torch.ones(1),
        )
    with pytest.raises(NotImplementedError, match="output quantization"):
        impl.forward(
            layer,
            None,
            None,
            None,
            None,
            _decode_metadata(),
            output=output,
            output_block_scale=torch.ones(1),
        )
    with pytest.raises(AssertionError):
        impl.forward(
            SimpleNamespace(_k_scale_float=2.0, _v_scale_float=1.0),
            None,
            None,
            None,
            None,
            _decode_metadata(),
            output=output,
        )


def test_forward_rejects_cross_attention_type():
    impl = _impl(attn_type=_AttentionType.ENCODER_DECODER)
    layer = SimpleNamespace(_k_scale_float=1.0, _v_scale_float=1.0)

    with pytest.raises(NotImplementedError, match="cross-attention"):
        impl.forward(
            layer,
            None,
            None,
            None,
            None,
            _decode_metadata(),
            output=torch.zeros(1, 4),
        )


def test_mla_backend_remains_unimplemented():
    with pytest.raises(NotImplementedError, match="MLA"):
        attention.AscendMLABackend()


# --- Multimodal encoder attention bolt-on (cu_seqlens=None + padded head) ---

_MM_FIA_CALLS = []


def _mm_attention_score(**kwargs):
    _MM_FIA_CALLS.append(kwargs)
    query = kwargs["query"]
    context = torch.ones_like(query)
    return context, torch.zeros(1)


class _MMEncoderAttentionBase:
    def __init__(self, num_heads, head_size, scale):
        self.num_heads = num_heads
        self.num_kv_heads = num_heads
        self.head_size = head_size
        self.scale = scale


class _Rearrange:
    @staticmethod
    def rearrange(tensor, pattern, **kwargs):
        batch = kwargs["b"]
        return tensor.reshape(batch, tensor.shape[0] // batch, -1)


_MM_MODULES = {
    "einops": ModuleType("einops"),
    "torch_npu": ModuleType("torch_npu"),
    "vllm.model_executor.layers.attention.mm_encoder_attention": ModuleType(
        "mm_encoder_attention_upstream"
    ),
}
_MM_MODULES["einops"].rearrange = _Rearrange.rearrange
_MM_MODULES["torch_npu"].npu_fused_infer_attention_score = _mm_attention_score
_MM_MODULES[
    "vllm.model_executor.layers.attention.mm_encoder_attention"
].MMEncoderAttention = _MMEncoderAttentionBase


def _mm_import(name, globals=None, locals=None, fromlist=(), level=0):
    fake = _MM_MODULES.get(name)
    if fake is not None:
        return fake
    return _REAL_IMPORT(name, globals, locals, fromlist, level)


def _load_mm():
    spec = importlib.util.spec_from_file_location(
        "_ascend_mm_encoder_under_test", _MM_SOURCE
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = {
        **vars(builtins),
        "__import__": _mm_import,
    }
    sys.modules["_ascend_mm_encoder_under_test"] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules["_ascend_mm_encoder_under_test"]
    return module


def test_mm_encoder_generates_cu_seqlens_and_pads_head_size():
    _MM_FIA_CALLS.clear()
    impl = object.__new__(mm_attention.AscendMMEncoderAttention)
    impl.num_heads = 2
    impl.num_kv_heads = 2
    impl.head_size = 72
    impl.scale = 72**-0.5
    query = torch.zeros(2, 3, 2, 72)
    key = torch.zeros(2, 3, 2, 72)
    value = torch.zeros(2, 3, 2, 72)

    output = impl.forward_oot(query, key, value)

    assert output.shape == (2, 3, 2 * 72)
    assert _MM_FIA_CALLS[0]["actual_seq_lengths"] == [3, 6]
    assert _MM_FIA_CALLS[0]["query"].shape[-1] == 128
