# Copyright (c) 2026 BAAI. All rights reserved.

"""Deep CPU coverage for the kunlunxin input-batch compat patch.

``vllm_fl/dispatch/backends/vendor/kunlunxin/patches/input_batch_compat.py``
rewrites the V2 input-batch Triton kernel into a single-exit form, replaces
the seven Python launchers with pure-torch implementations and propagates
them into the model_runner / sampler / rejection_sampler namespaces.  All of
it is driven here without kunlunxin hardware, triton or a real ``vllm``
install:

* ``_build_kernel`` runs against a fabricated ``vllm.triton_utils`` whose
  ``tl`` is a list-buffer emulator, so the kernel body executes as plain
  Python; its writes are compared bit-for-bit with the pure-torch launcher
  and hand-computed expectations over six request mixes (prefill-only,
  prompt-tail, boundary, pure decode, speculative decoding off with the
  BLOCK_SIZE=1 draft widening, and oversized blocks);
* every pure-torch launcher is driven on CPU tensors through each branch:
  empty query spans, padded seq_lens rows, negative state indices,
  out-of-vocab token ids and absent optional buffers;
* ``apply_input_batch_compat`` runs against fabricated ``vllm`` module
  trees: the full install (kernel + launchers + consumer modules),
  idempotence, each skip/short-circuit branch, per-module import failures,
  partial attribute sets and the unguarded ``vllm.triton_utils`` edge.
"""

import inspect
import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

import vllm_fl.dispatch.backends.vendor.kunlunxin.patches.input_batch_compat as ibc

# ---------------------------------------------------------------------------
# triton.language emulator: the kernel runs as plain Python over list buffers
# ---------------------------------------------------------------------------


class _Mask:
    """Lane predicate produced by vector comparisons."""

    def __init__(self, values):
        self.values = [bool(v) for v in values]


class _Vec:
    """Lane vector produced by tl.arange and masked loads."""

    def __init__(self, values):
        self.values = list(values)

    def __radd__(self, other):
        return _Vec([other + v for v in self.values])

    def __lt__(self, other):
        return _Mask([v < other for v in self.values])


class _Ref:
    """Scalar pointer reference (pointer + offset)."""

    def __init__(self, ptr, offset):
        self.ptr = ptr
        self.offset = offset

    def __add__(self, other):
        if isinstance(other, _Vec):
            return _VecRef(self.ptr, self.offset, other)
        return _Ref(self.ptr, self.offset + other)

    def __sub__(self, other):
        return _Ref(self.ptr, self.offset - other)


class _VecRef:
    """Vector pointer reference (pointer + base offset + lane vector)."""

    def __init__(self, ptr, offset, vec):
        self.ptr = ptr
        self.offset = offset
        self.vec = vec


class _Ptr:
    """Pointer over a plain python list buffer."""

    def __init__(self, data):
        self.data = list(data)

    def __add__(self, other):
        return _Ref(self, 0) + other


class _FakeTl:
    """``triton.language`` stand-in executing the kernel on list buffers."""

    def __init__(self):
        self.current_pid = 0
        self.constexpr = int

    def program_id(self, axis=0):
        assert axis == 0
        return self.current_pid

    def arange(self, start, end):
        return _Vec(range(start, end))

    def where(self, cond, a, b):
        return a if cond else b

    def load(self, ref, mask=None, other=0):
        if mask is None:
            assert isinstance(ref, _Ref)
            return ref.ptr.data[ref.offset]
        assert isinstance(ref, _VecRef)
        return _Vec(
            [
                ref.ptr.data[ref.offset + i] if m else other
                for i, m in enumerate(mask.values)
            ]
        )

    def store(self, ref, value, mask=None):
        if mask is None:
            assert isinstance(ref, _Ref)
            ref.ptr.data[ref.offset] = value
            return
        assert isinstance(ref, _VecRef)
        for i, m in enumerate(mask.values):
            if m:
                ref.ptr.data[ref.offset + i] = value.values[i]


def _install_triton_utils(monkeypatch):
    """Fabricate ``vllm.triton_utils`` binding the emulator into the kernel."""
    tl = _FakeTl()

    def jit(fn):
        jit.decorated.append(fn.__name__)
        return fn

    jit.decorated = []
    triton = SimpleNamespace(jit=jit)
    module = ModuleType("vllm.triton_utils")
    module.tl = tl
    module.triton = triton
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", module)
    return tl, triton, jit.decorated


# ---------------------------------------------------------------------------
# request-mix scenarios shared by the kernel emulator and the torch launcher
# ---------------------------------------------------------------------------


def _scenario(
    idx, prefill_len, seq_lens, n_logits, query_lens, drafts, last_sampled, k, block
):
    """A request mix plus its derived cumulative-sum tables."""
    cu = [0]
    for n in n_logits:
        cu.append(cu[-1] + n)
    qsl = [0]
    for q in query_lens:
        qsl.append(qsl[-1] + q)
    return SimpleNamespace(
        idx=idx,
        prefill_len=prefill_len,
        seq_lens=seq_lens,
        n_logits=n_logits,
        query_lens=query_lens,
        drafts=drafts,
        last_sampled=last_sampled,
        k=k,
        block=block,
        fill=-100,
        cu=cu,
        qsl=qsl,
    )


_SCN_MIXED = _scenario(
    idx=[2, 0, 1, 3],
    prefill_len=[3, 2, 4, 5],
    seq_lens=[4, 5, 2, 9],
    n_logits=[1, 1, 1, 3],
    query_lens=[2, 3, 1, 4],
    drafts=[[10, 11], [12, 13], [14, 15], [16, 17]],
    last_sampled=[21, 22, 23, 24],
    k=1,
    block=4,
)
_SCN_DRAFTS_ONLY = _scenario(
    idx=[1, 0],
    prefill_len=[2, 3],
    seq_lens=[5, 4],
    n_logits=[2, 3],
    query_lens=[3, 3],
    drafts=[[31, 32, 33], [41, 42, 43]],
    last_sampled=[51, 52],
    k=0,
    block=4,
)
_SCN_BLOCK_ONE = _scenario(
    idx=[1, 2, 0],
    prefill_len=[5, 6, 7],
    seq_lens=[6, 5, 7],
    n_logits=[1, 1, 1],
    query_lens=[1, 2, 1],
    drafts=[[61, 62], [63, 64], [65, 66]],
    last_sampled=[71, 72, 73],
    k=1,
    block=1,
)
_SCN_OVERSIZED = _scenario(
    idx=[0, 1],
    prefill_len=[2, 4],
    seq_lens=[6, 8],
    n_logits=[2, 3],
    query_lens=[3, 4],
    drafts=[[81, 82], [83, 84]],
    last_sampled=[91, 92],
    k=1,
    block=16,
)
_SCN_PREFILL_ONLY = _scenario(
    idx=[0, 1],
    prefill_len=[5, 6],
    seq_lens=[5, 6],
    n_logits=[1, 2],
    query_lens=[2, 2],
    drafts=[[101, 102], [103, 104]],
    last_sampled=[111, 112],
    k=1,
    block=4,
)
_SCN_PROMPT_TAIL = _scenario(
    idx=[0, 1],
    prefill_len=[10, 3],
    seq_lens=[12, 8],
    n_logits=[3, 1],
    query_lens=[4, 2],
    drafts=[[121, 122], [123, 124]],
    last_sampled=[131, 132],
    k=1,
    block=4,
)

_CROSS_CASES = (
    (
        "mixed-batch",
        _SCN_MIXED,
        [-100, -100, -100, -100, 21, -100, -100, 24, 16, 17],
        [1, 4, 5, 7, 8, 9],
    ),
    ("drafts-only", _SCN_DRAFTS_ONLY, [-100, 41, 42, 31, 32, 33], [1, 2, 3, 4, 5]),
    ("block-one-widening", _SCN_BLOCK_ONE, [-100, -100, -100, 71], [0, 2, 3]),
    (
        "oversized-block",
        _SCN_OVERSIZED,
        [-100, 91, 81, -100, 92, 83, 84],
        [1, 2, 4, 5, 6],
    ),
    (
        "all-prefill-only",
        _SCN_PREFILL_ONLY,
        [-100, -100, -100, -100],
        [1, 2, 3],
    ),
    (
        "prompt-tail-guard",
        _SCN_PROMPT_TAIL,
        [-100, -100, 121, 122, -100, 132],
        [1, 2, 3, 5],
    ),
)


def _run_kernel_on_emulator(monkeypatch, scn):
    """Build the kernel against the emulator and run one program per request."""
    tl, _, decorated = _install_triton_utils(monkeypatch)
    kernel = ibc._build_kernel()
    assert decorated == ["_combine_sampled_and_draft_tokens_kernel"]
    ptrs = SimpleNamespace(
        input_ids=_Ptr([scn.fill] * scn.qsl[-1]),
        idx_mapping=_Ptr(scn.idx),
        last_sampled=_Ptr(scn.last_sampled),
        query_start_loc=_Ptr(scn.qsl),
        seq_lens=_Ptr(scn.seq_lens),
        prefill_len=_Ptr(scn.prefill_len),
        draft_tokens=_Ptr([t for row in scn.drafts for t in row]),
        cu_num_logits=_Ptr(scn.cu),
        logits_indices=_Ptr([scn.fill] * scn.cu[-1]),
    )
    stride = len(scn.drafts[0])
    for batch_idx in range(len(scn.idx)):
        tl.current_pid = batch_idx
        kernel(
            ptrs.input_ids,
            ptrs.idx_mapping,
            ptrs.last_sampled,
            ptrs.query_start_loc,
            ptrs.seq_lens,
            ptrs.prefill_len,
            ptrs.draft_tokens,
            stride,
            ptrs.cu_num_logits,
            ptrs.logits_indices,
            scn.block,
            scn.k,
        )
    return ptrs


def _run_torch_launcher(scn, num_new_sampled_tokens=None):
    """Run the pure-torch launcher over tensor views of the same scenario."""
    fn = ibc._make_combine_sampled_and_draft_tokens_torch()
    input_ids = torch.full((scn.qsl[-1],), scn.fill, dtype=torch.int64)
    kwargs = {}
    if num_new_sampled_tokens is not None:
        kwargs["num_new_sampled_tokens"] = num_new_sampled_tokens
    logits_indices = fn(
        input_ids,
        torch.tensor(scn.idx, dtype=torch.int64),
        torch.tensor(scn.last_sampled, dtype=torch.int64),
        torch.tensor(scn.qsl, dtype=torch.int64),
        torch.tensor(scn.seq_lens, dtype=torch.int64),
        torch.tensor(scn.prefill_len, dtype=torch.int64),
        torch.tensor(scn.drafts, dtype=torch.int64),
        torch.tensor(scn.cu, dtype=torch.int64),
        scn.cu[-1],
        **kwargs,
    )
    return input_ids, logits_indices


class TestBuildKernel:
    def test_jit_decoration_and_closure_binding(self, monkeypatch):
        tl, _, _ = _install_triton_utils(monkeypatch)
        kernel = ibc._build_kernel()
        assert kernel.__name__ == "_combine_sampled_and_draft_tokens_kernel"
        assert kernel.__code__.co_freevars == ("tl",)
        assert kernel.__closure__[0].cell_contents is tl

    def test_builder_does_not_set_the_patch_flag(self, monkeypatch):
        _install_triton_utils(monkeypatch)
        kernel = ibc._build_kernel()
        assert getattr(kernel, ibc._PATCH_FLAG, None) is None

    def test_signature_shape(self, monkeypatch):
        _install_triton_utils(monkeypatch)
        params = inspect.signature(ibc._build_kernel()).parameters
        assert list(params) == [
            "input_ids_ptr",
            "idx_mapping_ptr",
            "last_sampled_tokens_ptr",
            "query_start_loc_ptr",
            "seq_lens_ptr",
            "prefill_len_ptr",
            "draft_tokens_ptr",
            "draft_tokens_stride",
            "cu_num_logits_ptr",
            "logits_indices_ptr",
            "BLOCK_SIZE",
            "NUM_NEW_SAMPLED_TOKENS",
        ]
        assert params["NUM_NEW_SAMPLED_TOKENS"].default == 1


class TestKernelAgainstTorchReference:
    @pytest.mark.parametrize(
        ("scn", "expected_ids", "expected_logits"),
        [(case[1], case[2], case[3]) for case in _CROSS_CASES],
        ids=[case[0] for case in _CROSS_CASES],
    )
    def test_kernel_and_launcher_agree_with_hand_oracle(
        self, monkeypatch, scn, expected_ids, expected_logits
    ):
        ptrs = _run_kernel_on_emulator(monkeypatch, scn)
        input_ids, logits_indices = _run_torch_launcher(scn, scn.k)
        assert ptrs.input_ids.data == expected_ids
        assert ptrs.logits_indices.data == expected_logits
        assert input_ids.tolist() == expected_ids
        assert logits_indices.tolist() == expected_logits


class TestCombineSampledAndDraftTokensTorch:
    def test_logits_indices_is_a_fresh_int64_buffer(self):
        input_ids, logits_indices = _run_torch_launcher(_SCN_MIXED, _SCN_MIXED.k)
        assert logits_indices.dtype == torch.int64
        assert logits_indices.shape == (_SCN_MIXED.cu[-1],)
        assert logits_indices is not input_ids

    def test_input_ids_is_mutated_in_place(self):
        scn = _SCN_PROMPT_TAIL
        input_ids, _ = _run_torch_launcher(scn, scn.k)
        assert input_ids.tolist() == [-100, -100, 121, 122, -100, 132]

    def test_num_new_sampled_tokens_defaults_to_one(self):
        input_ids, logits_indices = _run_torch_launcher(_SCN_BLOCK_ONE)
        assert input_ids.tolist() == [-100, -100, -100, 71]
        assert logits_indices.tolist() == [0, 2, 3]


class TestPreparePosSeqLens:
    @pytest.fixture
    def fn(self):
        return ibc._make_prepare_pos_seq_lens_torch()

    def test_positions_and_lengths_across_permutation(self, fn):
        idx_mapping = torch.tensor([2, 0, 1], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 2, 5, 6], dtype=torch.int64)
        num_computed_tokens = torch.tensor([4, 1, 7], dtype=torch.int64)
        pos = torch.full((6,), -1, dtype=torch.int64)
        seq_lens = torch.full((4,), 99, dtype=torch.int64)
        fn(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens)
        assert seq_lens.tolist() == [9, 7, 2, 0]
        assert pos.tolist() == [7, 8, 4, 5, 6, 1]

    def test_zero_length_query_writes_no_positions(self, fn):
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        query_start_loc = torch.tensor([3, 3], dtype=torch.int64)
        num_computed_tokens = torch.tensor([5], dtype=torch.int64)
        pos = torch.full((3,), -1, dtype=torch.int64)
        seq_lens = torch.tensor([7], dtype=torch.int64)
        fn(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens)
        assert pos.tolist() == [-1, -1, -1]
        assert seq_lens.tolist() == [5]

    def test_exact_fit_seq_lens_needs_no_padding(self, fn):
        idx_mapping = torch.tensor([1, 0], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 1, 3], dtype=torch.int64)
        num_computed_tokens = torch.tensor([10, 20], dtype=torch.int64)
        pos = torch.full((3,), -1, dtype=torch.int64)
        seq_lens = torch.full((2,), 99, dtype=torch.int64)
        fn(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens)
        assert seq_lens.tolist() == [21, 12]
        assert pos.tolist() == [20, 10, 11]

    def test_pos_dtype_is_honoured(self, fn):
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 2], dtype=torch.int64)
        num_computed_tokens = torch.tensor([3], dtype=torch.int64)
        pos = torch.full((2,), -1, dtype=torch.int32)
        seq_lens = torch.zeros(1, dtype=torch.int32)
        fn(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens)
        assert pos.tolist() == [3, 4]
        assert pos.dtype == torch.int32


class TestGetNumSampledAndRejected:
    @pytest.fixture
    def fn(self):
        return ibc._make_get_num_sampled_and_rejected_torch()

    def test_prefill_boundary_requests_report_zero(self, fn):
        num_sampled = torch.tensor([6, 2], dtype=torch.int64)
        seq_lens = torch.tensor([3, 10], dtype=torch.int64)
        cu_num_logits = torch.tensor([0, 2, 5], dtype=torch.int64)
        idx_mapping = torch.tensor([1, 0], dtype=torch.int64)
        prefill_len = torch.tensor([7, 4], dtype=torch.int64)
        out_sampled, out_rejected = fn(
            num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len
        )
        assert out_sampled.tolist() == [0, 2]
        assert out_rejected.tolist() == [0, 1]

    def test_returns_same_tensor_and_a_fresh_rejected(self, fn):
        num_sampled = torch.tensor([2], dtype=torch.int64)
        seq_lens = torch.tensor([9], dtype=torch.int64)
        cu_num_logits = torch.tensor([0, 3], dtype=torch.int64)
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        prefill_len = torch.tensor([1], dtype=torch.int64)
        out_sampled, out_rejected = fn(
            num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len
        )
        assert out_sampled is num_sampled
        assert out_rejected is not num_sampled
        assert out_rejected.dtype == num_sampled.dtype
        assert out_rejected.tolist() == [1]


class TestPostUpdate:
    @pytest.fixture
    def fn(self):
        return ibc._make_post_update_torch()

    def test_writes_history_bins_and_advances(self, fn):
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        num_computed_tokens = torch.tensor([5], dtype=torch.int64)
        last_sampled = torch.tensor([-1], dtype=torch.int64)
        output_bin_counts = torch.zeros(1, 8, dtype=torch.int64)
        sampled_tokens = torch.tensor([[7, 12]], dtype=torch.int64)
        num_sampled = torch.tensor([2], dtype=torch.int64)
        num_rejected = torch.tensor([0], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 2], dtype=torch.int64)
        all_token_ids = torch.full((1, 8), -1, dtype=torch.int64)
        total_len = torch.tensor([3], dtype=torch.int64)
        fn(
            idx_mapping,
            num_computed_tokens,
            last_sampled,
            output_bin_counts,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            all_token_ids,
            total_len,
        )
        assert last_sampled.tolist() == [12]
        assert total_len.tolist() == [5]
        assert all_token_ids[0].tolist() == [-1, -1, -1, 7, 12, -1, -1, -1]
        assert output_bin_counts[0].tolist() == [0, 0, 0, 0, 0, 0, 0, 1]
        assert num_computed_tokens.tolist() == [7]

    def test_negative_state_index_is_skipped(self, fn):
        idx_mapping = torch.tensor([-1], dtype=torch.int64)
        num_computed_tokens = torch.tensor([5], dtype=torch.int64)
        last_sampled = torch.tensor([-1], dtype=torch.int64)
        output_bin_counts = torch.zeros(1, 8, dtype=torch.int64)
        sampled_tokens = torch.tensor([[3]], dtype=torch.int64)
        num_sampled = torch.tensor([1], dtype=torch.int64)
        num_rejected = torch.tensor([0], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 1], dtype=torch.int64)
        all_token_ids = torch.full((1, 4), -1, dtype=torch.int64)
        total_len = torch.tensor([2], dtype=torch.int64)
        fn(
            idx_mapping,
            num_computed_tokens,
            last_sampled,
            output_bin_counts,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            all_token_ids,
            total_len,
        )
        assert num_computed_tokens.tolist() == [5]
        assert last_sampled.tolist() == [-1]
        assert total_len.tolist() == [2]
        assert all_token_ids[0].tolist() == [-1, -1, -1, -1]
        assert output_bin_counts[0].tolist() == [0] * 8

    def test_zero_sampled_still_advances_computed_tokens(self, fn):
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        num_computed_tokens = torch.tensor([5], dtype=torch.int64)
        last_sampled = torch.tensor([-1], dtype=torch.int64)
        sampled_tokens = torch.zeros(1, 2, dtype=torch.int64)
        num_sampled = torch.tensor([0], dtype=torch.int64)
        num_rejected = torch.tensor([1], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 2], dtype=torch.int64)
        all_token_ids = torch.full((1, 4), -1, dtype=torch.int64)
        total_len = torch.tensor([3], dtype=torch.int64)
        fn(
            idx_mapping,
            num_computed_tokens,
            last_sampled,
            None,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            all_token_ids,
            total_len,
        )
        assert num_computed_tokens.tolist() == [6]
        assert last_sampled.tolist() == [-1]
        assert total_len.tolist() == [3]
        assert all_token_ids[0].tolist() == [-1, -1, -1, -1]

    def test_none_query_start_loc_uses_negative_delta(self, fn):
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        num_computed_tokens = torch.tensor([5], dtype=torch.int64)
        last_sampled = torch.tensor([-1], dtype=torch.int64)
        sampled_tokens = torch.tensor([[4]], dtype=torch.int64)
        num_sampled = torch.tensor([1], dtype=torch.int64)
        num_rejected = torch.tensor([2], dtype=torch.int64)
        all_token_ids = torch.full((1, 4), -1, dtype=torch.int64)
        total_len = torch.tensor([1], dtype=torch.int64)
        fn(
            idx_mapping,
            num_computed_tokens,
            last_sampled,
            None,
            sampled_tokens,
            num_sampled,
            num_rejected,
            None,
            all_token_ids,
            total_len,
        )
        assert num_computed_tokens.tolist() == [3]
        assert last_sampled.tolist() == [4]
        assert total_len.tolist() == [2]
        assert all_token_ids[0].tolist() == [-1, 4, -1, -1]

    def test_zero_delta_leaves_computed_tokens(self, fn):
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        num_computed_tokens = torch.tensor([5], dtype=torch.int64)
        sampled_tokens = torch.zeros(1, 1, dtype=torch.int64)
        num_sampled = torch.tensor([0], dtype=torch.int64)
        num_rejected = torch.tensor([2], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 2], dtype=torch.int64)
        fn(
            idx_mapping,
            num_computed_tokens,
            torch.zeros(1, dtype=torch.int64),
            None,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            torch.zeros(1, 4, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
        )
        assert num_computed_tokens.tolist() == [5]


class TestPreparePrefillInputs:
    @pytest.fixture
    def fn(self):
        return ibc._make_prepare_prefill_inputs_torch()

    def test_partial_prefill_copies_history_slice(self, fn):
        input_ids = torch.full((3,), -1, dtype=torch.int64)
        next_prefill_tokens = torch.zeros(0, 1, dtype=torch.int64)
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 3], dtype=torch.int64)
        all_token_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int64)
        prefill_len = torch.tensor([5], dtype=torch.int64)
        num_computed_tokens = torch.tensor([1], dtype=torch.int64)
        fn(
            input_ids,
            next_prefill_tokens,
            idx_mapping,
            query_start_loc,
            all_token_ids,
            prefill_len,
            num_computed_tokens,
        )
        assert input_ids.tolist() == [2, 3, 4]
        assert next_prefill_tokens.shape == (0, 1)

    def test_completed_prefill_is_skipped(self, fn):
        input_ids = torch.full((2,), -1, dtype=torch.int64)
        next_prefill_tokens = torch.full((1, 1), -7, dtype=torch.int64)
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 2], dtype=torch.int64)
        all_token_ids = torch.tensor([[9, 9, 9, 9]], dtype=torch.int64)
        prefill_len = torch.tensor([3], dtype=torch.int64)
        num_computed_tokens = torch.tensor([3], dtype=torch.int64)
        fn(
            input_ids,
            next_prefill_tokens,
            idx_mapping,
            query_start_loc,
            all_token_ids,
            prefill_len,
            num_computed_tokens,
        )
        assert input_ids.tolist() == [-1, -1]
        assert next_prefill_tokens.tolist() == [[-7]]

    def test_zero_query_len_writes_no_input_ids(self, fn):
        input_ids = torch.full((2,), -1, dtype=torch.int64)
        next_prefill_tokens = torch.full((1, 1), -7, dtype=torch.int64)
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        query_start_loc = torch.tensor([2, 2], dtype=torch.int64)
        all_token_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int64)
        prefill_len = torch.tensor([5], dtype=torch.int64)
        num_computed_tokens = torch.tensor([1], dtype=torch.int64)
        fn(
            input_ids,
            next_prefill_tokens,
            idx_mapping,
            query_start_loc,
            all_token_ids,
            prefill_len,
            num_computed_tokens,
        )
        assert input_ids.tolist() == [-1, -1]
        assert next_prefill_tokens.tolist() == [[2]]

    def test_lookahead_beyond_prefill_reads_zero(self, fn):
        input_ids = torch.full((1,), -1, dtype=torch.int64)
        next_prefill_tokens = torch.full((2, 1), -7, dtype=torch.int64)
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 1], dtype=torch.int64)
        all_token_ids = torch.tensor([[5, 6, 7]], dtype=torch.int64)
        prefill_len = torch.tensor([2], dtype=torch.int64)
        num_computed_tokens = torch.tensor([0], dtype=torch.int64)
        fn(
            input_ids,
            next_prefill_tokens,
            idx_mapping,
            query_start_loc,
            all_token_ids,
            prefill_len,
            num_computed_tokens,
        )
        assert input_ids.tolist() == [5]
        assert next_prefill_tokens.tolist() == [[6], [0]]


class TestExpandIdxMapping:
    @pytest.fixture
    def fn(self):
        return ibc._make_expand_idx_mapping_torch()

    def test_spans_expand_with_positions(self, fn):
        idx_mapping = torch.tensor([2, 0], dtype=torch.int64)
        cu_num_logits = torch.tensor([0, 3, 5], dtype=torch.int64)
        expanded, local_pos = fn(idx_mapping, 5, cu_num_logits, 4)
        assert expanded.tolist() == [2, 2, 2, 0, 0]
        assert local_pos.tolist() == [0, 1, 2, 0, 1]
        assert expanded.dtype == torch.int64
        assert local_pos.dtype == torch.int32

    def test_empty_span_request_is_skipped(self, fn):
        idx_mapping = torch.tensor([1, 0], dtype=torch.int64)
        cu_num_logits = torch.tensor([0, 0, 2], dtype=torch.int64)
        expanded, local_pos = fn(idx_mapping, 2, cu_num_logits, 2)
        assert expanded.tolist() == [0, 0]
        assert local_pos.tolist() == [0, 1]

    def test_empty_batch_shapes_only(self, fn):
        idx_mapping = torch.zeros(0, dtype=torch.int64)
        cu_num_logits = torch.tensor([0], dtype=torch.int64)
        expanded, local_pos = fn(idx_mapping, 3, cu_num_logits, 0)
        assert expanded.shape == (3,)
        assert local_pos.shape == (3,)
        assert expanded.dtype == torch.int64
        assert local_pos.dtype == torch.int32


class TestPostUpdateNumComputedTokens:
    @pytest.fixture
    def fn(self):
        return ibc._make_post_update_num_computed_tokens_torch()

    def test_accumulates_query_lengths(self, fn):
        idx_mapping = torch.tensor([1, 0], dtype=torch.int64)
        num_computed_tokens = torch.tensor([10, 20], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int64)
        fn(idx_mapping, num_computed_tokens, query_start_loc)
        assert num_computed_tokens.tolist() == [13, 22]

    def test_zero_query_length(self, fn):
        idx_mapping = torch.tensor([0], dtype=torch.int64)
        num_computed_tokens = torch.tensor([7], dtype=torch.int64)
        query_start_loc = torch.tensor([4, 4], dtype=torch.int64)
        fn(idx_mapping, num_computed_tokens, query_start_loc)
        assert num_computed_tokens.tolist() == [7]


# ---------------------------------------------------------------------------
# apply_input_batch_compat against fabricated vllm module trees
# ---------------------------------------------------------------------------


_LAUNCHERS = (
    "combine_sampled_and_draft_tokens",
    "prepare_pos_seq_lens",
    "get_num_sampled_and_rejected",
    "post_update",
    "prepare_prefill_inputs",
    "expand_idx_mapping",
    "post_update_num_computed_tokens",
)

_TREE_MODULES = (
    "vllm",
    "vllm.v1",
    "vllm.v1.worker",
    "vllm.v1.worker.gpu",
    "vllm.v1.worker.gpu.input_batch",
    "vllm.v1.worker.gpu.model_runner",
    "vllm.v1.worker.gpu.sample",
    "vllm.v1.worker.gpu.sample.sampler",
    "vllm.v1.worker.gpu.spec_decode",
    "vllm.v1.worker.gpu.spec_decode.rejection_sampler",
    "vllm.triton_utils",
)


def _sentinel(name):
    """A callable that fails the test if the compat patch did not replace it."""

    def _forbidden(*args, **kwargs):
        raise AssertionError(f"{name} must have been replaced before use")

    _forbidden.__name__ = name
    return _forbidden


def _leaf(name, **attrs):
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _pkg(name, **attrs):
    module = _leaf(name, **attrs)
    module.__path__ = []
    return module


def _make_tree(
    monkeypatch,
    kernel="unpatched",
    launchers=_LAUNCHERS,
    launcher_flag=False,
    mr=_LAUNCHERS,
    sampler=True,
    sampler_attr=True,
    rejection=True,
    rejection_attr=True,
    triton_utils=True,
):
    """Fabricate the ``vllm`` import graph the compat patch targets.

    Real ``vllm`` sys.modules entries are evicted first (and restored by
    monkeypatch at teardown) so the fabricated tree wins on hosts that do
    have vllm installed.
    """
    for name in _TREE_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)

    vllm = _pkg("vllm")
    v1 = _pkg("vllm.v1")
    worker = _pkg("vllm.v1.worker")
    gpu = _pkg("vllm.v1.worker.gpu")
    vllm.v1 = v1
    v1.worker = worker
    worker.gpu = gpu
    for name, module in (
        ("vllm", vllm),
        ("vllm.v1", v1),
        ("vllm.v1.worker", worker),
        ("vllm.v1.worker.gpu", gpu),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    ib_attrs = {}
    if kernel == "unpatched":
        ib_attrs["_combine_sampled_and_draft_tokens_kernel"] = _sentinel("kernel")
    elif kernel == "flagged":
        flagged_kernel = _sentinel("kernel")
        setattr(flagged_kernel, ibc._PATCH_FLAG, True)
        ib_attrs["_combine_sampled_and_draft_tokens_kernel"] = flagged_kernel
    elif kernel == "none":
        ib_attrs["_combine_sampled_and_draft_tokens_kernel"] = None
    for attr in launchers:
        ib_attrs[attr] = _sentinel(attr)
    if launcher_flag:
        ib_attrs[ibc._PATCH_FLAG_LAUNCHERS] = True
    input_batch = _leaf("vllm.v1.worker.gpu.input_batch", **ib_attrs)
    gpu.input_batch = input_batch
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.input_batch", input_batch)

    if triton_utils:
        tl, triton, _ = _install_triton_utils(monkeypatch)
        vllm.triton_utils = sys.modules["vllm.triton_utils"]

    model_runner = None
    if mr is not None:
        mr_attrs = {attr: _sentinel(f"mr_{attr}") for attr in mr}
        model_runner = _leaf("vllm.v1.worker.gpu.model_runner", **mr_attrs)
        gpu.model_runner = model_runner
        monkeypatch.setitem(
            sys.modules, "vllm.v1.worker.gpu.model_runner", model_runner
        )

    sampler_module = None
    if sampler:
        sample_pkg = _pkg("vllm.v1.worker.gpu.sample")
        gpu.sample = sample_pkg
        monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.sample", sample_pkg)
        s_attrs = {}
        if sampler_attr:
            s_attrs["get_num_sampled_and_rejected"] = _sentinel("sampler_gnsr")
        sampler_module = _leaf("vllm.v1.worker.gpu.sample.sampler", **s_attrs)
        sample_pkg.sampler = sampler_module
        monkeypatch.setitem(
            sys.modules, "vllm.v1.worker.gpu.sample.sampler", sampler_module
        )

    rejection_module = None
    if rejection:
        spec_decode_pkg = _pkg("vllm.v1.worker.gpu.spec_decode")
        gpu.spec_decode = spec_decode_pkg
        monkeypatch.setitem(
            sys.modules, "vllm.v1.worker.gpu.spec_decode", spec_decode_pkg
        )
        r_attrs = {}
        if rejection_attr:
            r_attrs["get_num_sampled_and_rejected"] = _sentinel("rejection_gnsr")
        rejection_module = _leaf(
            "vllm.v1.worker.gpu.spec_decode.rejection_sampler", **r_attrs
        )
        spec_decode_pkg.rejection_sampler = rejection_module
        monkeypatch.setitem(
            sys.modules,
            "vllm.v1.worker.gpu.spec_decode.rejection_sampler",
            rejection_module,
        )

    return SimpleNamespace(
        input_batch=input_batch,
        model_runner=model_runner,
        sampler=sampler_module,
        rejection=rejection_module,
    )


class TestApplyInputBatchCompat:
    def test_full_install(self, monkeypatch, caplog):
        tree = _make_tree(monkeypatch)
        caplog.set_level(logging.INFO, logger=ibc.logger.name)
        ibc.apply_input_batch_compat()
        input_batch = tree.input_batch
        kernel = input_batch._combine_sampled_and_draft_tokens_kernel
        assert kernel.__name__ == "_combine_sampled_and_draft_tokens_kernel"
        assert getattr(kernel, ibc._PATCH_FLAG) is True
        for attr in _LAUNCHERS:
            fn = getattr(input_batch, attr)
            assert fn.__name__ == f"{attr}_torch"
            assert getattr(fn, ibc._PATCH_FLAG_LAUNCHERS) is True
            assert getattr(tree.model_runner, attr) is fn
        assert getattr(input_batch, ibc._PATCH_FLAG_LAUNCHERS) is True
        gnsr = input_batch.get_num_sampled_and_rejected
        assert tree.sampler.get_num_sampled_and_rejected is gnsr
        assert tree.rejection.get_num_sampled_and_rejected is gnsr
        messages = [rec.getMessage() for rec in caplog.records]
        assert any(
            "replaced _combine_sampled_and_draft_tokens_kernel" in m for m in messages
        )
        assert any("patched 7 launcher(s)" in m for m in messages)
        assert any("propagated 7 torch launcher(s)" in m for m in messages)
        assert any("vllm.v1.worker.gpu.sample.sampler" in m for m in messages)
        assert any(
            "vllm.v1.worker.gpu.spec_decode.rejection_sampler" in m for m in messages
        )

    def test_idempotent_second_apply(self, monkeypatch):
        tree = _make_tree(monkeypatch)
        ibc.apply_input_batch_compat()
        input_batch = tree.input_batch
        kernel_first = input_batch._combine_sampled_and_draft_tokens_kernel
        launchers_first = {attr: getattr(input_batch, attr) for attr in _LAUNCHERS}
        model_runner_first = {
            attr: getattr(tree.model_runner, attr) for attr in _LAUNCHERS
        }
        ibc.apply_input_batch_compat()
        assert input_batch._combine_sampled_and_draft_tokens_kernel is kernel_first
        for attr in _LAUNCHERS:
            assert getattr(input_batch, attr) is launchers_first[attr]
            assert getattr(tree.model_runner, attr) is model_runner_first[attr]

    def test_input_batch_import_error_returns_silently(self, monkeypatch):
        for name in _TREE_MODULES:
            monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
        assert ibc.apply_input_batch_compat() is None
        assert "vllm.v1.worker.gpu.input_batch" not in sys.modules

    def test_flagged_kernel_is_not_replaced(self, monkeypatch):
        tree = _make_tree(monkeypatch, kernel="flagged")
        before = tree.input_batch._combine_sampled_and_draft_tokens_kernel
        ibc.apply_input_batch_compat()
        assert tree.input_batch._combine_sampled_and_draft_tokens_kernel is before
        assert tree.input_batch.post_update.__name__ == "post_update_torch"

    def test_absent_and_none_kernel_skip_replacement(self, monkeypatch):
        tree = _make_tree(monkeypatch, kernel="missing")
        ibc.apply_input_batch_compat()
        assert not hasattr(tree.input_batch, "_combine_sampled_and_draft_tokens_kernel")
        assert tree.input_batch.post_update.__name__ == "post_update_torch"

        tree = _make_tree(monkeypatch, kernel="none")
        ibc.apply_input_batch_compat()
        assert tree.input_batch._combine_sampled_and_draft_tokens_kernel is None
        assert tree.input_batch.post_update.__name__ == "post_update_torch"

    def test_launcher_flag_short_circuits(self, monkeypatch):
        tree = _make_tree(monkeypatch, launcher_flag=True)
        ibc.apply_input_batch_compat()
        input_batch = tree.input_batch
        assert (
            input_batch._combine_sampled_and_draft_tokens_kernel.__name__
            == "_combine_sampled_and_draft_tokens_kernel"
        )
        for attr in _LAUNCHERS:
            assert getattr(input_batch, attr).__name__ == attr
            assert getattr(tree.model_runner, attr).__name__ == f"mr_{attr}"
        assert tree.sampler.get_num_sampled_and_rejected.__name__ == "sampler_gnsr"
        assert tree.rejection.get_num_sampled_and_rejected.__name__ == "rejection_gnsr"

    def test_partial_launchers_patch_only_present_ones(self, monkeypatch, caplog):
        present = _LAUNCHERS[:3]
        tree = _make_tree(monkeypatch, launchers=present)
        caplog.set_level(logging.INFO, logger=ibc.logger.name)
        ibc.apply_input_batch_compat()
        input_batch = tree.input_batch
        for attr in present:
            assert getattr(input_batch, attr).__name__ == f"{attr}_torch"
        assert getattr(input_batch, ibc._PATCH_FLAG_LAUNCHERS) is True
        for attr in present:
            assert getattr(tree.model_runner, attr) is getattr(input_batch, attr)
        messages = [rec.getMessage() for rec in caplog.records]
        assert any("patched 3 launcher(s)" in m for m in messages)
        assert any("propagated 3 torch launcher(s)" in m for m in messages)

    def test_no_launchers_sets_no_module_flag(self, monkeypatch):
        tree = _make_tree(monkeypatch, launchers=())
        ibc.apply_input_batch_compat()
        input_batch = tree.input_batch
        assert getattr(input_batch, ibc._PATCH_FLAG_LAUNCHERS, None) is None
        assert tree.model_runner.post_update.__name__ == "mr_post_update"
        assert tree.sampler.get_num_sampled_and_rejected.__name__ == "sampler_gnsr"
        assert tree.rejection.get_num_sampled_and_rejected.__name__ == "rejection_gnsr"
        kernel = input_batch._combine_sampled_and_draft_tokens_kernel
        assert getattr(kernel, ibc._PATCH_FLAG) is True

    def test_model_runner_absent_is_tolerated(self, monkeypatch):
        tree = _make_tree(monkeypatch, mr=None)
        ibc.apply_input_batch_compat()
        assert tree.input_batch.post_update.__name__ == "post_update_torch"
        assert (
            tree.sampler.get_num_sampled_and_rejected
            is tree.input_batch.get_num_sampled_and_rejected
        )

    def test_model_runner_partial_attrs(self, monkeypatch):
        mr_attrs = _LAUNCHERS[:2]
        tree = _make_tree(monkeypatch, mr=mr_attrs)
        ibc.apply_input_batch_compat()
        for attr in mr_attrs:
            assert getattr(tree.model_runner, attr) is getattr(tree.input_batch, attr)
        for attr in _LAUNCHERS[2:]:
            assert not hasattr(tree.model_runner, attr)

    def test_sampler_import_error_continues_to_rejection(self, monkeypatch):
        tree = _make_tree(monkeypatch, sampler=False)
        ibc.apply_input_batch_compat()
        assert (
            tree.rejection.get_num_sampled_and_rejected
            is tree.input_batch.get_num_sampled_and_rejected
        )

    def test_rejection_import_error_stops_cleanly(self, monkeypatch):
        tree = _make_tree(monkeypatch, rejection=False)
        ibc.apply_input_batch_compat()
        assert (
            tree.sampler.get_num_sampled_and_rejected
            is tree.input_batch.get_num_sampled_and_rejected
        )

    def test_sampler_without_attr_is_skipped(self, monkeypatch):
        tree = _make_tree(monkeypatch, sampler_attr=False)
        ibc.apply_input_batch_compat()
        assert not hasattr(tree.sampler, "get_num_sampled_and_rejected")
        assert (
            tree.rejection.get_num_sampled_and_rejected
            is tree.input_batch.get_num_sampled_and_rejected
        )

    def test_missing_triton_utils_raises_import_error(self, monkeypatch):
        _make_tree(monkeypatch, triton_utils=False)
        with pytest.raises(ImportError):
            ibc.apply_input_batch_compat()

    def test_patched_launchers_execute_torch_semantics(self, monkeypatch):
        tree = _make_tree(monkeypatch)
        ibc.apply_input_batch_compat()
        idx_mapping = torch.tensor([1, 0], dtype=torch.int64)
        num_computed_tokens = torch.tensor([10, 20], dtype=torch.int64)
        query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int64)
        tree.input_batch.post_update_num_computed_tokens(
            idx_mapping, num_computed_tokens, query_start_loc
        )
        assert num_computed_tokens.tolist() == [13, 22]
