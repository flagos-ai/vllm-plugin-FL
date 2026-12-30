# Copyright (c) 2026 BAAI. All rights reserved.
"""Segmented LPUGraph wrapper helpers (graph mode stays opt-in)."""

import pytest

from vllm_fl.dispatch.backends.vendor.evas import graph as evas_graph


class _FakeGraph:
    def __init__(self, log, name, fail=False):
        self.log = log
        self.name = name
        self.fail = fail
        self.resets = 0

    def replay(self):
        self.log.append(self.name)
        if self.fail:
            raise RuntimeError("replay failed")

    def reset(self):
        self.resets += 1


class _Handle:
    def __init__(self, fail=False):
        self.fail = fail
        self.resets = 0
        self.begins = 0
        self.ends = 0
        self.pool = None

    def capture_begin(self, pool=None):
        self.begins += 1
        self.pool = pool

    def capture_end(self):
        if self.fail:
            raise RuntimeError("capture_end failed")
        self.ends += 1

    def reset(self):
        self.resets += 1


def test_segmented_graph_replays_all_segments_in_order():
    log = []
    segmented = evas_graph._SegmentedLPUGraph(
        [_FakeGraph(log, "a"), _FakeGraph(log, "b"), _FakeGraph(log, "c")]
    )
    segmented.replay()
    segmented.replay()
    assert log == ["a", "b", "c", "a", "b", "c"]
    assert segmented._replays == 2


def test_segmented_graph_propagates_replay_failure():
    log = []
    segmented = evas_graph._SegmentedLPUGraph(
        [_FakeGraph(log, "a"), _FakeGraph(log, "b", fail=True)]
    )
    with pytest.raises(RuntimeError, match="replay failed"):
        segmented.replay()
    assert log == ["a", "b"]


def test_reset_resets_every_segment_and_clears():
    log = []
    a = _FakeGraph(log, "a")
    b = _FakeGraph(log, "b")
    segmented = evas_graph._SegmentedLPUGraph([a, b])
    segmented.reset()
    assert a.resets == 1 and b.resets == 1
    assert segmented.graphs == []


def test_safe_reset_retains_a_broken_handle():
    class _Broken:
        def reset(self):
            raise RuntimeError("evError_t=2058")

    broken = _Broken()
    before = len(evas_graph._BROKEN_LPU_GRAPHS)
    evas_graph._safe_reset_graph(broken)
    assert len(evas_graph._BROKEN_LPU_GRAPHS) == before + 1
    assert evas_graph._BROKEN_LPU_GRAPHS[-1] is broken


def test_layers_per_segment_parsing(monkeypatch):
    monkeypatch.delenv("VLLM_FL_EVAS_GRAPH_LAYERS_PER_SEGMENT", raising=False)
    assert evas_graph._layers_per_segment() == evas_graph._DEFAULT_LAYERS_PER_SEGMENT
    monkeypatch.setenv("VLLM_FL_EVAS_GRAPH_LAYERS_PER_SEGMENT", "7")
    assert evas_graph._layers_per_segment() == 7
    monkeypatch.setenv("VLLM_FL_EVAS_GRAPH_LAYERS_PER_SEGMENT", "0")
    assert evas_graph._layers_per_segment() == 1
    monkeypatch.setenv("VLLM_FL_EVAS_GRAPH_LAYERS_PER_SEGMENT", "bad")
    assert evas_graph._layers_per_segment() == evas_graph._DEFAULT_LAYERS_PER_SEGMENT


def test_eager_fallback_graph_is_a_noop():
    evas_graph._EagerFallbackGraph().reset()


def test_platform_hook_selects_the_evas_wrapper(monkeypatch):
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "lpu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "evas")
    assert (
        PlatformFL.get_static_graph_wrapper_cls()
        == "vllm_fl.dispatch.backends.vendor.evas.graph.LPUGraphWrapper"
    )
    assert PlatformFL.support_static_graph_mode()


def _make_graph_policy_cfg(
    *,
    is_moe=False,
    num_layers=64,
    graph_mode="full_and_piecewise",
    tp=1,
    pp=None,
    dp=1,
    async_scheduling=True,
):
    from types import SimpleNamespace

    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    mode_map = {
        "full_and_piecewise": CUDAGraphMode.FULL_AND_PIECEWISE,
        "none": CUDAGraphMode.NONE,
    }
    parallel_kwargs = {
        "worker_cls": "auto",
        "data_parallel_size": dp,
        "tensor_parallel_size": tp,
        "all2all_backend": "allgather_reducescatter",
        "disable_custom_all_reduce": False,
    }
    if pp is not None:
        parallel_kwargs["pipeline_parallel_size"] = pp
    return SimpleNamespace(
        parallel_config=SimpleNamespace(**parallel_kwargs),
        cache_config=SimpleNamespace(block_size=None, enable_prefix_caching=False),
        model_config=SimpleNamespace(
            is_moe=is_moe,
            enforce_eager=False,
            hf_text_config=SimpleNamespace(num_hidden_layers=num_layers),
            hf_config=None,
            disable_cascade_attn=False,
            use_mla=False,
            is_mm_prefix_lm=False,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=8,
            async_scheduling=async_scheduling,
            enable_chunked_prefill=True,
        ),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=mode_map[graph_mode],
            cudagraph_capture_sizes=[1, 2, 4, 8, 16],
            max_cudagraph_capture_size=16,
            cudagraph_mm_encoder=True,
            use_inductor_graph_partition=False,
            splitting_ops=[],
            compile_sizes=None,
        ),
        attention_config=None,
        speculative_config=None,
        lora_config=None,
    )


_EAGER_POLICY = {
    "cudagraph_mode": "NONE",
    "cudagraph_capture_sizes": [],
    "max_cudagraph_capture_size": 0,
}


@pytest.mark.parametrize(
    "config_kwargs, expected",
    [
        pytest.param(
            {"is_moe": False, "num_layers": 64},
            {
                "async_scheduling": False,
                "mode": "NONE",
                "cudagraph_mm_encoder": False,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 8],
                "max_cudagraph_capture_size": 8,
            },
            id="dense",
        ),
        pytest.param(
            {"is_moe": True, "num_layers": 40},
            {"cudagraph_capture_sizes": [1, 8]},
            id="moe-compact",
        ),
        pytest.param(
            {"is_moe": True, "num_layers": 61},
            {"cudagraph_capture_sizes": [8]},
            id="moe-deep",
        ),
        pytest.param(
            {"tp": 4},
            {
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [1, 8],
            },
            id="tp4",
        ),
        pytest.param({"tp": 2}, _EAGER_POLICY, id="tp2"),
        pytest.param({"tp": 2, "pp": 2, "dp": 1}, _EAGER_POLICY, id="topology-tp2-pp2"),
        pytest.param({"tp": 1, "pp": 1, "dp": 4}, _EAGER_POLICY, id="topology-dp4"),
        pytest.param({"tp": 4, "pp": 1, "dp": 2}, _EAGER_POLICY, id="topology-tp4-dp2"),
        pytest.param(
            {"graph_mode": "none"},
            {"async_scheduling": False, "cudagraph_mode": "NONE"},
            id="eager",
        ),
        pytest.param(
            {"async_scheduling": None},
            {"async_scheduling": False},
            id="async-unset",
        ),
        pytest.param(
            {"async_scheduling": False},
            {"async_scheduling": False},
            id="async-off",
        ),
    ],
)
def test_evas_platform_graph_policy(monkeypatch, config_kwargs, expected):
    from vllm_fl.platform import PlatformFL

    monkeypatch.setattr(PlatformFL, "device_type", "lpu")
    monkeypatch.setattr(PlatformFL, "vendor_name", "evas")
    # The graph policy no longer reads EVAS-specific env knobs; leaving these
    # set proves they are ignored rather than merely unset.
    monkeypatch.setenv("VLLM_FL_EVAS_TP_CUDAGRAPH", "1")
    monkeypatch.setenv("VLLM_FL_EVAS_CUDAGRAPH_SIZES", "1,4")
    monkeypatch.setenv("VLLM_FL_EVAS_MAX_CUDAGRAPH_SIZE", "3")

    cfg = _make_graph_policy_cfg(**config_kwargs)
    PlatformFL.check_and_update_config(cfg)
    for key, value in expected.items():
        if key == "async_scheduling":
            assert cfg.scheduler_config.async_scheduling is value
        elif key in ("mode", "cudagraph_mode"):
            assert getattr(cfg.compilation_config, key).name == value
        else:
            assert getattr(cfg.compilation_config, key) == value


def test_evas_v2_graph_manager_prunes_and_remaps_failed_bucket():
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    mgr_cls = evas_graph.get_evas_model_graph_manager_cls()
    mgr = object.__new__(mgr_cls)
    d8 = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    d1 = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1, uniform_token_count=1
    )
    mgr.graphs = {d8: _FakeGraph([], "g8")}
    mgr._candidates = {(1, 0): [d1], (2, 0): [d8], (8, 0): [d8]}

    mgr._prune_failed_descriptor(d1)
    # Remapped to the already-captured larger bucket d8.
    assert mgr._candidates[(1, 0)] == [d8]

    # If no larger bucket exists, pruning drops the entry cleanly to eager.
    mgr.graphs.clear()
    mgr._candidates = {(8, 0): [d8]}
    mgr._prune_failed_descriptor(d8)
    assert (8, 0) not in mgr._candidates


def test_evas_attention_builder_supports_uniform_decode_capture():
    from types import SimpleNamespace

    from vllm.v1.attention.backend import AttentionCGSupport

    from vllm_fl.dispatch.backends.vendor.evas.impl.attention.attention import (
        EvasAttentionMetadataBuilder,
    )

    assert (
        EvasAttentionMetadataBuilder._cudagraph_support
        == AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )
    builder = object.__new__(EvasAttentionMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=4096)
    )
    common = SimpleNamespace(
        num_actual_tokens=1,
        max_query_len=1,
        query_start_loc=None,
        max_seq_len=1,
        seq_lens=None,
        block_table_tensor=None,
        slot_mapping=None,
        causal=True,
    )
    meta = builder.build_for_cudagraph_capture(common)
    assert meta.max_seq_len == 4096


def test_evas_moe_resolve_fuse_silu(monkeypatch):
    from vllm_fl.dispatch.backends.vendor.evas.impl.moe.moe_experts import (
        _resolve_fuse_silu,
    )

    monkeypatch.delenv("VLLM_FL_MOE_FUSE_SILU", raising=False)
    assert _resolve_fuse_silu(native_expert_split=True) is True
    assert _resolve_fuse_silu(native_expert_split=False) is False

    monkeypatch.setenv("VLLM_FL_MOE_FUSE_SILU", "0")
    assert _resolve_fuse_silu(native_expert_split=True) is False

    monkeypatch.setenv("VLLM_FL_MOE_FUSE_SILU", "1")
    assert _resolve_fuse_silu(native_expert_split=False) is True


def test_evas_gemm_3d_linear_flattens_to_2d_fg_mm(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_fl.dispatch.backends.vendor.evas.patches import gemm

    class _FakeLpu:
        def __init__(self, data: torch.Tensor):
            self._data = data
            self.device = SimpleNamespace(type="lpu")
            self.dtype = data.dtype
            self.shape = data.shape

        def dim(self):
            return self._data.dim()

        def numel(self):
            return self._data.numel()

        def element_size(self):
            return self._data.element_size()

        def reshape(self, *shape):
            return _FakeLpu(self._data.reshape(*shape))

        def t(self):
            return _FakeLpu(self._data.t())

    calls = []

    def _fake_mm(a, b):
        calls.append((tuple(a.shape), tuple(b.shape)))
        return _FakeLpu(a._data @ b._data)

    monkeypatch.setattr(gemm, "_fg_mm", _fake_mm)
    monkeypatch.setattr(torch._C, "_is_torch_function_mode_enabled", lambda: False)

    x3 = _FakeLpu(torch.ones((2, 4, 8), dtype=torch.bfloat16))
    w = _FakeLpu(torch.ones((16, 8), dtype=torch.bfloat16))
    out = gemm._einsum_linear(x3, w, bias=None)
    assert tuple(out.shape) == (2, 4, 16)
    assert calls == [((8, 8), (8, 16))]


def test_evas_kv_cache_alloc_alternates_single_die_affinity(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm_fl.dispatch.backends.vendor.evas.patches import kv_cache_alloc

    recorded = []

    def _fake_empty(shape, *, dtype, device, split_dim, die_affinity):
        recorded.append((tuple(shape), dtype, split_dim, die_affinity))
        return torch.empty(shape, dtype=dtype)

    monkeypatch.setattr(kv_cache_alloc, "_is_lpu_double_die", lambda dev: True)
    monkeypatch.setattr(
        torch.ops, "lpu", SimpleNamespace(empty_with_format=_fake_empty), raising=False
    )

    plans = [((2, 4), torch.bfloat16, 8, (4, 1))]
    slots = kv_cache_alloc._build_states(plans, n_layers=4, num_blocks=2, device="cpu")
    assert len(slots) == 4
    assert [r[2] for r in recorded] == [None, None, None, None]
    assert [r[3] for r in recorded] == [0, 1, 0, 1]


def test_evas_patch_gdn_binds_packed_decode(monkeypatch):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent,
        fused_sigmoid_gating,
    )

    from vllm_fl.dispatch.backends.vendor.evas.patches import (
        _patch_utils,
        gdn_fused_update,
    )
    from vllm_fl.dispatch.backends.vendor.evas.patches.gdn_fused_update import (
        fused_recurrent_gated_delta_rule_packed_decode,
        patch_gdn_fused_update,
    )

    mark = _patch_utils.undo_mark()
    monkeypatch.setattr(gdn_fused_update, "_PATCHED", False)
    monkeypatch.setattr(
        qwen_gdn_linear_attn,
        "fused_recurrent_gated_delta_rule_packed_decode",
        fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode,
    )
    monkeypatch.setattr(
        qwen_gdn_linear_attn,
        "fused_sigmoid_gating_delta_rule_update",
        fused_sigmoid_gating.fused_sigmoid_gating_delta_rule_update,
    )
    try:
        patch_gdn_fused_update()
        assert (
            qwen_gdn_linear_attn.fused_recurrent_gated_delta_rule_packed_decode
            is fused_recurrent_gated_delta_rule_packed_decode
        )
    finally:
        _patch_utils.undo_to(mark)


def test_evas_v2_graph_manager_per_desc_hidden_states():
    import torch

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    mgr_cls = evas_graph.get_evas_model_graph_manager_cls()
    mgr = object.__new__(mgr_cls)
    d8 = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    d1 = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=1, num_reqs=1, uniform_token_count=1
    )
    log = []
    mgr.graphs = {d8: _FakeGraph(log, "g8"), d1: _FakeGraph(log, "g1")}
    mgr.is_last_pp_rank = True
    mgr.use_aux_hidden_state_outputs = False
    mgr.hidden_states = torch.zeros((8, 16))
    mgr.aux_hidden_states = []
    mgr.intermediate_tensors = None
    mgr.breakable_cg_runner = None
    h8 = torch.ones((8, 16)) * 8.0
    h1 = torch.ones((1, 16)) * 1.0
    mgr._desc_hidden_states = {d8: h8, d1: h1}
    mgr._desc_aux_hidden_states = {}
    mgr._desc_intermediate_tensors = {}

    out8 = mgr.run_fullgraph(d8)
    out1 = mgr.run_fullgraph(d1)
    assert out8 is h8
    assert out1 is h1
    assert log == ["g8", "g1"]

    mgr.release_graphs()
    assert mgr.graphs == {}
    assert mgr._desc_hidden_states == {}


def test_evas_input_batch_padded_graph_slicing():
    import torch

    from vllm_fl.dispatch.backends.vendor.evas.patches import input_batch as evas_ib

    # 2 real requests inside a FULL graph bucket padded to 8 requests.
    idx_mapping = torch.tensor([3, 1], dtype=torch.int64)
    query_start_loc = torch.tensor([0, 1, 2, 2, 2, 2, 2, 2, 2], dtype=torch.int32)
    num_computed = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    pos = torch.full((8,), -1, dtype=torch.int64)
    seq_lens = torch.full((8,), 99, dtype=torch.int32)

    evas_ib.prepare_pos_seq_lens(
        idx_mapping, query_start_loc, num_computed, pos, seq_lens
    )
    assert pos[:2].tolist() == [40, 20]
    assert seq_lens.tolist() == [41, 21, 0, 0, 0, 0, 0, 0]

    input_ids = torch.zeros(8, dtype=torch.int32)
    last_sampled = torch.tensor([100, 200, 300, 400], dtype=torch.int32)
    prefill_len = torch.tensor([10, 10, 10, 10], dtype=torch.int32)
    draft_tokens = torch.zeros((4, 1), dtype=torch.int32)
    cu_num_logits = torch.tensor([0, 1, 2, 2, 2, 2, 2, 2, 2], dtype=torch.int32)
    logits_idx = evas_ib.combine_sampled_and_draft_tokens(
        input_ids,
        idx_mapping,
        last_sampled,
        query_start_loc,
        seq_lens,
        prefill_len,
        draft_tokens,
        cu_num_logits,
        num_logits=2,
    )
    assert logits_idx.tolist() == [0, 1]
    assert input_ids[:2].tolist() == [400, 200]

    num_sampled = torch.tensor([1, 1], dtype=torch.int32)
    ns, nr = evas_ib.get_num_sampled_and_rejected(
        num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len
    )
    assert ns.tolist() == [1, 1]
    assert nr.tolist() == [0, 0]

    exp_idx, exp_pos = evas_ib.expand_idx_mapping(
        idx_mapping, total_num_logits=2, cu_num_logits=cu_num_logits, max_expand_len=1
    )
    assert exp_idx.tolist() == [3, 1]
    assert exp_pos.tolist() == [0, 0]


def test_evas_gdn_prefill_state_gather_and_scatter():
    import torch

    from vllm_fl.dispatch.backends.vendor.evas.patches.gdn_prefill_state import (
        _GATHER_CALL,
        _SCATTER_CALL,
        _evas_gather_ssm_rows,
        _evas_scatter_ssm_rows,
        _rewrite_forward_core,
    )

    sample = (
        "def _forward_core(self):\n"
        "    initial_state = ssm_state[prefill_state_indices]\n"
        "    initial_state[~prefill_has_initial_state, ...] = 0\n"
        "    ssm_state[prefill_state_indices] = last_recurrent_state.to(ssm_state.dtype)\n"
    )
    patched = _rewrite_forward_core(sample)
    assert _GATHER_CALL in patched
    assert _SCATTER_CALL in patched

    pool = torch.arange(4 * 2 * 3, dtype=torch.float32).reshape(4, 2, 3)
    gathered = _evas_gather_ssm_rows(pool, torch.tensor([2, -1, 1], dtype=torch.int32))
    assert torch.equal(gathered[0], pool[2])
    assert torch.equal(gathered[1], torch.zeros_like(pool[0]))
    assert torch.equal(gathered[2], pool[1])

    updated = torch.full((3, 2, 3), 7.0, dtype=torch.bfloat16)
    before_slot0 = pool[0].clone()
    _evas_scatter_ssm_rows(pool, torch.tensor([0, 3, -1], dtype=torch.int32), updated)
    # Slot 0 (NULL_BLOCK_ID) and -1 (PAD) must stay untouched; slot 3 updated.
    assert torch.equal(pool[0], before_slot0)
    assert torch.equal(pool[3], torch.full((2, 3), 7.0))


def test_evas_shared_hybrid_alloc_and_block_zero_merge(monkeypatch):
    from types import SimpleNamespace

    import torch

    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    from vllm_fl.dispatch.backends.vendor.evas.patches import (
        kv_block_zero,
        kv_cache_alloc,
    )

    recorded = []

    def _fake_empty(shape, *, dtype, device, split_dim, die_affinity):
        recorded.append((tuple(shape), dtype, split_dim, die_affinity))
        return torch.empty(shape, dtype=dtype)

    monkeypatch.setattr(kv_cache_alloc, "_is_lpu_double_die", lambda dev: True)
    monkeypatch.setattr(
        torch.ops, "lpu", SimpleNamespace(empty_with_format=_fake_empty), raising=False
    )

    # Attention block page = 32 bf16 elems (64 bytes), manager stride = 128 bytes
    # (64 bf16 elems) so Mamba state (80 bytes) fits inside mgr_stride_bytes.
    views = [
        ("attn.0", (4, 1, 32), (64, 32, 1), 4 * 64, 128),
        ("attn.1", (4, 1, 32), (64, 32, 1), 4 * 64, 128),
    ]
    plans = [
        ((2, 4), torch.bfloat16, 8, (4, 1)),  # 16 bytes -> aligned offset 0
        ((4, 4), torch.float32, 16, (4, 1)),  # 64 bytes -> aligned offset 16
    ]
    cfg = SimpleNamespace(num_blocks=4)
    assert kv_cache_alloc._can_share_hybrid_buffers(
        views, torch.bfloat16, plans, 2, 4, cfg
    )
    attn_caches, slots = kv_cache_alloc._build_shared_hybrid(
        views, torch.bfloat16, plans, num_blocks=4, device="cpu"
    )
    assert len(attn_caches) == 2 and len(slots) == 2
    assert [r[2] for r in recorded] == [None, None]
    assert [r[3] for r in recorded] == [0, 1]
    # Backing storage is shared between attn and mamba views per slot.
    assert (
        attn_caches["attn.0"].untyped_storage().data_ptr()
        == slots[0][0].untyped_storage().data_ptr()
        == slots[0][1].untyped_storage().data_ptr()
    )
    # Merging attn runs (page=32) with shared hybrid runs (page=64) keeps one
    # entry per storage with page=64 so Mamba state tails are zeroed too.
    context = {
        **{
            name: SimpleNamespace(kv_cache=cache) for name, cache in attn_caches.items()
        },
        **{
            f"mamba.{i}": SimpleNamespace(kv_cache=states)
            for i, states in enumerate(slots)
        },
    }
    groups = [
        SimpleNamespace(
            kv_cache_spec=FullAttentionSpec(
                block_size=1, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
            ),
            layer_names=list(attn_caches),
            kv_cache_group_id=0,
            kernel_block_stride=0,
        ),
        SimpleNamespace(
            kv_cache_spec=MambaSpec(
                block_size=1,
                shapes=((2, 4), (4, 4)),
                dtypes=(torch.bfloat16, torch.float32),
            ),
            layer_names=["mamba.0", "mamba.1"],
        ),
    ]
    zeroer = SimpleNamespace()
    kv_block_zero._init_kv_block_zeroer(
        zeroer, torch.device("cpu"), iter(groups), [1, 1], context, 4
    )
    assert len(zeroer._evas_kv_segments) == 2
    assert zeroer._evas_kv_segments[0][2] == [(0, 64, 64)]
    assert zeroer._evas_kv_segments[1][2] == [(0, 64, 64)]


def test_evas_gdn_prefill_dense_guard_and_qkv_gate_patch():
    import torch

    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    from vllm_fl.dispatch.backends.vendor.evas.local.lpu_tensors import (
        dense_lpu_tensor,
    )
    from vllm_fl.dispatch.backends.vendor.evas.patches import gdn_prefill_evas
    from vllm_fl.dispatch.backends.vendor.evas.patches.qwen2_moe_gate import (
        patch_qwen2_moe_gate,
    )
    from vllm_fl.dispatch.backends.vendor.evas.patches.qwen3_next_qkv_gate import (
        patch_qwen3_next_qkv_gate,
    )

    base = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    tail = base[2:]
    assert tail.storage_offset() > 0
    assert gdn_prefill_evas.dense_lpu_tensor is dense_lpu_tensor
    fixed = dense_lpu_tensor(tail)
    assert fixed.storage_offset() == 0 and fixed.is_contiguous()
    assert torch.equal(fixed, tail)

    patch_qwen3_next_qkv_gate()
    assert getattr(Qwen3NextAttention._project_qkv_gate, "_lpu_qkv_gate_patched", False)
    patch_qwen2_moe_gate()
    assert getattr(Qwen2MoeMLP.forward, "_lpu_moe_gate_patched", False)


def test_evas_block_table_batched_slot_mapping_cp_and_bounds():
    from types import SimpleNamespace

    import torch

    from vllm.v1.worker.gpu.block_table import PAD_SLOT_ID

    from vllm_fl.dispatch.backends.vendor.evas.patches.block_table import (
        compute_slot_mappings,
        gather_block_tables,
    )

    class _ExplodingTable:
        @property
        def gpu(self):
            raise AssertionError("disabled group must not read block_table.gpu")

    bt0 = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.int32)
    dummy = SimpleNamespace(
        num_kv_cache_groups=2,
        block_sizes=[4, 4],
        _slot_mapping_enabled=[True, False],
        dcp_sharded=torch.tensor([False, False], dtype=torch.bool),
        block_tables=[SimpleNamespace(gpu=bt0), _ExplodingTable()],
        slot_mappings=torch.full((2, 8), 999, dtype=torch.int64),
        cp_size=1,
        cp_rank=0,
        cp_interleave=1,
    )
    idx_mapping = torch.tensor([1, 0, -1], dtype=torch.int32)
    query_start_loc = torch.tensor([0, 2, 5, 6], dtype=torch.int32)
    positions = torch.tensor([0, 5, 3, 4, 9, 0], dtype=torch.int64)

    out = compute_slot_mappings(
        dummy, idx_mapping, query_start_loc, positions, num_tokens_padded=8
    )
    assert out.shape == (2, 8)
    # req=1: pos 0 -> blk 40*4+0=160, pos 5 -> blk 50*4+1=201
    # req=0: pos 3 -> blk 10*4+3=43, pos 4 -> blk 20*4+0=80, pos 9 -> blk 30*4+1=121
    # req=-1 & padded tail -> PAD_SLOT_ID
    expected_g0 = [160, 201, 43, 80, 121, PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID]
    assert out[0].tolist() == expected_g0
    assert out[1].tolist() == [PAD_SLOT_ID] * 8

    # Out-of-range position raises IndexError with diagnostic details.
    bad_positions = torch.tensor([0, 12, 3, 4, 9, 0], dtype=torch.int64)
    with pytest.raises(IndexError, match="group_id=0.*req_idx=1.*max_blocks=3"):
        compute_slot_mappings(
            dummy, idx_mapping, query_start_loc, bad_positions, num_tokens_padded=8
        )

    # Context-parallel sharding (cp_size=2, cp_rank=1, cp_interleave=2).
    cp_dummy = SimpleNamespace(
        num_kv_cache_groups=1,
        block_sizes=[4],
        _slot_mapping_enabled=[True],
        dcp_sharded=torch.tensor([True], dtype=torch.bool),
        block_tables=[SimpleNamespace(gpu=torch.tensor([[3, 7]], dtype=torch.int32))],
        slot_mappings=torch.full((1, 8), 999, dtype=torch.int64),
        cp_size=2,
        cp_rank=1,
        cp_interleave=2,
    )
    cp_out = compute_slot_mappings(
        cp_dummy,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0, 8], dtype=torch.int32),
        torch.arange(8, dtype=torch.int64),
        num_tokens_padded=8,
    )
    # virtual_block_size=8, interleave=2, rank=1 owns offsets [2,3,6,7] -> local [0,1,2,3] in block 3.
    assert cp_out[0].tolist() == [
        PAD_SLOT_ID,
        PAD_SLOT_ID,
        12,
        13,
        PAD_SLOT_ID,
        PAD_SLOT_ID,
        14,
        15,
    ]

    # gather_block_tables zeroes negative req rows as well as padded rows.
    gather_dummy = SimpleNamespace(
        num_kv_cache_groups=1,
        input_block_tables=[torch.full((3, 3), 99, dtype=torch.int32)],
        block_tables=[SimpleNamespace(gpu=bt0)],
        num_blocks=SimpleNamespace(gpu=torch.tensor([[2, 3]], dtype=torch.int32)),
    )
    gathered = gather_block_tables(
        gather_dummy, torch.tensor([1, -1], dtype=torch.int32), num_reqs_padded=3
    )
    assert gathered[0][0].tolist() == [40, 50, 60]
    assert gathered[0][1].tolist() == [0, 0, 0]
    assert gathered[0][2].tolist() == [0, 0, 0]


def test_handle_tracker_resets_the_last_segment_on_capture_end_failure():
    tracker = evas_graph._GraphHandleTracker()
    good = tracker.begin(_Handle(fail=False))
    tracker.finish(good, succeeded=True)
    bad = tracker.begin(_Handle(fail=True))
    with pytest.raises(RuntimeError, match="capture_end failed"):
        tracker.finish(bad, succeeded=True)
    # The failing last segment is reset even though it never reached the
    # captured list; the completed segment stays tracked.
    assert bad.resets == 1
    assert tracker.captured == [good]
    assert tracker.pending == []


def test_handle_tracker_abort_resets_captured_and_pending():
    tracker = evas_graph._GraphHandleTracker()
    done = tracker.begin(_Handle())
    tracker.finish(done, succeeded=True)
    pending = tracker.begin(_Handle())
    tracker.abort()
    assert done.resets == 1 and pending.resets == 1
    assert tracker.captured == [] and tracker.pending == []


def test_handle_tracker_rotate_owns_segments_until_detached():
    handles = []

    def factory():
        handle = _Handle()
        handles.append(handle)
        return handle

    tracker = evas_graph._GraphHandleTracker(factory, pool="pool-a")
    first = tracker.start_segment()
    second = tracker.rotate()
    assert tracker.captured == [first]
    assert tracker.pending == [second]
    assert tracker.current is second
    assert first.ends == 1 and second.begins == 1
    assert first.pool == "pool-a" and second.pool == "pool-a"

    segmented = tracker.detach_captured("desc")
    assert segmented.graphs == [first]
    assert tracker.captured == []
    # The detached graph is owned by the segmented wrapper; abort only resets
    # the still-pending handle.
    tracker.abort()
    assert first.resets == 0 and second.resets == 1
    assert tracker.pending == [] and tracker.current is None
    segmented.reset()
    assert first.resets == 1 and segmented.graphs == []


def test_handle_tracker_rotate_cleans_failed_boundary():
    bad = _Handle(fail=True)
    tracker = evas_graph._GraphHandleTracker(lambda: bad)
    tracker.start_segment()
    with pytest.raises(RuntimeError, match="capture_end failed"):
        tracker.rotate()
    assert bad.resets == 1
    assert tracker.current is None
    assert tracker.captured == [] and tracker.pending == []


def test_tp_vote_aggregates_one_hot_counts_on_cpu_group(monkeypatch):
    import torch

    import vllm.distributed.parallel_state as ps

    mgr_cls = evas_graph.get_evas_model_graph_manager_cls()
    mgr = object.__new__(mgr_cls)
    mgr.device = "cpu"

    cpu_group = object()
    seen = []

    def fake_all_reduce(flags, group=None):
        seen.append((tuple(flags.tolist()), group, flags.device.type))
        # Peer rank reports OK while the local rank reports DROP.
        flags.add_(torch.tensor([1, 0, 0, 0], dtype=torch.int32))

    class _Group:
        world_size = 2

        def __init__(self):
            self.cpu_group = cpu_group

    monkeypatch.setattr(ps, "get_tp_group", lambda: _Group())
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    assert mgr._tp_vote(evas_graph._VOTE_DROP) == (1, 1, 0, 0)
    assert seen == [((0, 1, 0, 0), cpu_group, "cpu")]


def test_tp_vote_is_local_when_single_process(monkeypatch):
    from types import SimpleNamespace

    import vllm.distributed.parallel_state as ps

    mgr_cls = evas_graph.get_evas_model_graph_manager_cls()
    mgr = object.__new__(mgr_cls)
    mgr.device = "cpu"
    monkeypatch.setattr(ps, "get_tp_group", lambda: SimpleNamespace(world_size=1))
    assert mgr._tp_vote(evas_graph._VOTE_FATAL) == (0, 0, 0, 1)
    assert mgr._tp_vote(evas_graph._VOTE_OK) == (1, 0, 0, 0)


def test_prune_failed_descriptor_drops_capture_buffers():
    import torch

    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    mgr_cls = evas_graph.get_evas_model_graph_manager_cls()
    mgr = object.__new__(mgr_cls)
    d = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=8, num_reqs=8, uniform_token_count=1
    )
    mgr.graphs = {}
    mgr._candidates = {(8, 0): [d]}
    mgr._desc_hidden_states = {d: torch.zeros(1)}
    mgr._desc_aux_hidden_states = {d: [torch.zeros(1)]}
    mgr._desc_intermediate_tensors = {d: object()}
    mgr._prune_failed_descriptor(d)
    assert mgr._candidates == {}
    assert mgr._desc_hidden_states == {}
    assert mgr._desc_aux_hidden_states == {}
    assert mgr._desc_intermediate_tensors == {}


def test_launch_reports_late_taskmem_failure_as_fatal(monkeypatch):
    from contextlib import nullcontext

    class _Graph:
        def __init__(self, fail=False):
            self.fail = fail

        def replay(self):
            if self.fail:
                raise RuntimeError("evError_t=2057")

        def reset(self):
            pass

    monkeypatch.setattr(evas_graph, "_default_stream_context", nullcontext)
    mgr_cls = evas_graph.get_evas_model_graph_manager_cls()
    mgr = object.__new__(mgr_cls)
    mgr.device = "cpu"

    first_only = evas_graph._SegmentedLPUGraph([_Graph(fail=True)])
    drop, exc = mgr._launch_segmented_graph(first_only)
    assert drop is True and "2057" in str(exc)

    second_segment = evas_graph._SegmentedLPUGraph([_Graph(), _Graph(fail=True)])
    drop, exc = mgr._launch_segmented_graph(second_segment)
    assert drop is False and "2057" in str(exc)
