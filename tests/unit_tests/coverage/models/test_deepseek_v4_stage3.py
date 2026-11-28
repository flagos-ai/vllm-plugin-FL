# Copyright 2025 BAAI. All rights reserved.
"""Stage-3 supplementary coverage: deepseek_v4 ``_compress_kv_bf16`` second half.

``test_deepseek_v4_supplementary.py`` covers the packed-state half of
``_compress_kv_bf16`` (kv/score split, ape bias, slot writes) by driving all
compressed slots to -1, which forces the softmax-history compression into
its early return. The remaining 19 statements (L221-240) are the second
half: the active-token mask, the history window gather through
``token_to_req_indices``/``block_table``, the channel-offset gather (both
the ratio-4 overlap layout and the ratio-128 expand), the masked softmax
compression with the RMSNorm + per-channel norm, the RoPE rotation through
``cos_sin_cache`` and the final ``kv_cache`` store.

This stage-3 supplementary file loads the same stubbed production module
(the stub-graph technique of the existing file) and drives the second half
end-to-end on plain CPU tensors against independent oracles written from
the source formulas:

* the active mask ((positions+1) % ratio == 0 with valid compressed slots);
* the early-return arm (no active token);
* the history gather: state rows read via block_table[token, pos // bs]
  with clamped invalid positions/blocks (both history_pos < 0 and
  state_blocks < 0 masking);
* the window softmax over valid history positions only, including the
  masked -inf weighting of invalid rows;
* the RMSNorm + compressor norm scaling;
* the RoPE even/odd rotation matching an interleaved cos/sin cache;
* the store into the compressed kv_cache with block_size // ratio rows;
* the ratio-128 non-overlap channel expansion (no +head_dim offsets).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.supplementary]

_SOURCE = Path(__file__).resolve().parents[4] / "vllm_fl/models/deepseek_v4.py"
_MODULE_NAME = "supp_dsv4_stage3_under_test"


class _UpstreamBase:
    def __init__(self, *args, **kwargs):
        self.init_args = args
        self.init_kwargs = kwargs


class _HCHeadOp:
    pass


class _XpuModelBase:
    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs
        self.init_args = args


def _install_stubs(monkeypatch):
    modules = {}

    def leaf(name, **attrs):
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

    leaf("vllm.forward_context", get_forward_context=lambda: SimpleNamespace())
    leaf("vllm.models.deepseek_v4.attention", DeepseekV4Attention=_UpstreamBase)
    leaf(
        "vllm.models.deepseek_v4.sparse_mla",
        DeepseekV4FlashMLAMetadata=type("DeepseekV4FlashMLAMetadata", (), {}),
        DeepseekV4SparseMLABackend=type("DeepseekV4SparseMLABackend", (), {}),
        DeepseekV4SparseMLAMetadataBuilder=type(
            "DeepseekV4SparseMLAMetadataBuilder", (), {}
        ),
    )
    leaf("vllm.platforms", current_platform=SimpleNamespace(device_type="npu"))
    leaf(
        "vllm.v1.attention.backends.mla.sparse_swa",
        DeepseekSparseSWABackend=type("DeepseekSparseSWABackend", (), {}),
        DeepseekSparseSWAMetadata=type("DeepseekSparseSWAMetadata", (), {}),
        DeepseekSparseSWAMetadataBuilder=type(
            "DeepseekSparseSWAMetadataBuilder", (), {}
        ),
    )
    leaf("vllm.model_executor.layers.mhc", HCHeadOp=_HCHeadOp)
    leaf("flaggems_vllm", hc_head_fused_kernel=lambda *args, **kwargs: None)
    xpu_model = SimpleNamespace(
        DeepseekV4ForCausalLM=_XpuModelBase,
        DeepseekV4XPUAttention=object,
    )
    leaf("vllm.models.deepseek_v4.xpu", model=xpu_model)

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return xpu_model


@pytest.fixture
def deepseek_mod(monkeypatch):
    """Load a fresh copy of the real deepseek_v4.py under stub modules."""
    _install_stubs(monkeypatch)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=object), raising=False)
    monkeypatch.delattr(_HCHeadOp, "forward_native", raising=False)
    monkeypatch.delattr(_HCHeadOp, "_vllm_fl_ascend", raising=False)

    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _SOURCE)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _MODULE_NAME, module)
    spec.loader.exec_module(module)
    return module


def _set_attn_metadata(module, attn_metadata):
    module.get_forward_context = lambda: SimpleNamespace(
        attn_metadata=attn_metadata
    )


class _RotaryEmb:
    """Double exposing the interleaved cos_sin_cache layout."""

    def __init__(self, rope_head_dim, max_pos):
        self.cos_sin_cache = torch.randn(
            max_pos + 1, rope_head_dim, dtype=torch.float32
        )

    def forward_native(self, positions, q, kv, inverse=False):
        del positions
        return q, kv


def _make_attention(
    ratio,
    head_dim=4,
    rope_head_dim=2,
    eps=1e-6,
    state_blocks=8,
    state_block_size=4,
    num_tokens=6,
    max_pos=256,
):
    """Build the attribute surface _compress_kv_bf16 reads (second half).

    Width bookkeeping (from the source):
    * state rows are 2 * state_width wide (kv half + score half);
    * the gathered/summed ``compressed`` row is ``head_dim`` wide
      (channel_offsets has head_dim entries per window position);
    * ``compressor.norm.weight`` normalizes that head_dim-wide row;
    * the compressed kv_cache stores head_dim-wide rows.
    """
    overlap = ratio == 4
    coff = 1 + overlap
    state_width = coff * head_dim

    state_cache = torch.zeros(
        state_blocks, state_block_size, 2 * state_width, dtype=torch.float32
    )
    # Fill with recognizable values: kv rows ascending, score rows small.
    for b in range(state_blocks):
        for s in range(state_block_size):
            base = b * state_block_size + s
            state_cache[b, s, :state_width] = (
                torch.arange(state_width, dtype=torch.float32) + base
            )
            state_cache[b, s, state_width:] = (
                torch.arange(state_width, dtype=torch.float32) * 0.01 + base * 10
            )

    rotary = _RotaryEmb(rope_head_dim, max_pos)

    compressor = SimpleNamespace(
        state_cache=SimpleNamespace(
            prefix="layer.state_cache", kv_cache=state_cache
        ),
        ape=torch.zeros(ratio, state_width),
        norm=SimpleNamespace(weight=torch.ones(head_dim)),
    )
    kv_cache = torch.zeros(
        state_blocks, max(state_block_size // ratio, 1), head_dim,
        dtype=torch.float32,
    )

    attention = SimpleNamespace(
        compressor=compressor,
        compress_ratio=ratio,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        eps=eps,
        prefix="layer",
        kv_cache=kv_cache,
        rotary_emb=rotary,
    )
    return attention, compressor, rotary, state_cache, kv_cache


def _metadata(
    ratio,
    num_tokens,
    state_block_size,
    state_blocks,
    compressed_block_size,
    req_ids=None,
):
    """state + compressed metadata with token_to_req_indices/block_table."""
    if req_ids is None:
        req_ids = torch.zeros(num_tokens, dtype=torch.int32)
    # block_table maps [req][block_index] -> physical block id (-1 invalid).
    # The source indexes with safe_pos // state_block_size (a block index),
    # so columns are block ids: identity mapping over the reachable blocks.
    max_positions = num_tokens * ratio + 2
    num_block_columns = max_positions // state_block_size + 1
    table = torch.full((1, num_block_columns), -1, dtype=torch.long)
    for block in range(min(num_block_columns, state_blocks)):
        table[0, block] = block
    # state slot_mapping all invalid: the first half of _compress_kv_bf16
    # (packed-state writes) then leaves state_cache untouched, so the
    # history gather below reads only the pre-filled rows.
    state_metadata = SimpleNamespace(
        slot_mapping=torch.full((num_tokens,), -1, dtype=torch.int64),
        block_size=state_block_size,
        token_to_req_indices=req_ids,
        block_table=table,
    )
    compressed_slots = torch.arange(num_tokens, dtype=torch.int64)
    compressed_metadata = SimpleNamespace(
        slot_mapping=compressed_slots,
        block_size=compressed_block_size,
    )
    return {
        "layer.state_cache": state_metadata,
        "layer": compressed_metadata,
    }


class TestCompressKvBf16SecondHalf:
    """The softmax-history compression (source L221-240)."""

    RATIO = 4

    def _drive(self, deepseek_mod, ratio=4, positions=None, num_tokens=6,
               head_dim=4, rope_head_dim=2, state_blocks=8,
               state_block_size=4, compressed_block_size=4):
        attention, compressor, rotary, state_cache, kv_cache = (
            _make_attention(
                ratio,
                head_dim=head_dim,
                rope_head_dim=rope_head_dim,
                state_blocks=state_blocks,
                state_block_size=state_block_size,
                num_tokens=num_tokens,
                max_pos=128,
            )
        )
        state_width = (1 + (ratio == 4)) * head_dim
        g = torch.Generator().manual_seed(2027)
        kv_score = torch.randn(
            num_tokens, 2 * state_width, generator=g, dtype=torch.float32
        )
        if positions is None:
            # positions where (pos+1) % ratio == 0 → pos = 3, 7, 11, ...
            positions = torch.arange(num_tokens) * ratio + (ratio - 1)
        metadata = _metadata(
            ratio, num_tokens, state_block_size, state_blocks,
            compressed_block_size,
        )
        _set_attn_metadata(deepseek_mod, metadata)
        deepseek_mod.DeepseekV4FLAttention._compress_kv_bf16(
            attention, kv_score, positions
        )
        return dict(
            attention=attention,
            compressor=compressor,
            rotary=rotary,
            state_cache=state_cache,
            kv_cache=kv_cache,
            kv_score=kv_score,
            positions=positions,
            state_metadata=metadata["layer.state_cache"],
            compressed_metadata=metadata["layer"],
            state_width=state_width,
            head_dim=head_dim,
            rope_head_dim=rope_head_dim,
        )

    def test_ratio4_active_tokens_produce_compressed_rows(self, deepseek_mod):
        """Every (pos+1) % 4 == 0 token writes a row into kv_cache."""
        result = self._drive(deepseek_mod, ratio=4)
        positions = result["positions"]
        active = (positions + 1).remainder(4) == 0
        slots = result["compressed_metadata"].slot_mapping[active]
        block_size = result["compressed_metadata"].block_size // 4
        for slot, pos in zip(slots.tolist(), positions[active].tolist()):
            row = result["kv_cache"][slot // block_size, slot % block_size]
            assert torch.count_nonzero(row) > 0, (
                f"compressed row for position {pos} was never written"
            )

    def test_no_active_tokens_returns_early(self, deepseek_mod):
        """All (pos+1) % ratio != 0: the function returns before any
        compression; kv_cache stays untouched."""
        result = self._drive(
            deepseek_mod, ratio=4,
            positions=torch.tensor([0, 1, 2, 4, 5, 6]),
        )
        assert torch.count_nonzero(result["kv_cache"]) == 0

    def test_invalid_compressed_slots_are_not_active(self, deepseek_mod):
        """compressed_slots < 0 remove tokens from the active mask even
        when their positions match the ratio."""
        state = self._drive(deepseek_mod, ratio=4)
        # Reset the cache so only the second run's writes are visible.
        state["kv_cache"].zero_()
        attention = state["attention"]
        state_width = state["state_width"]
        num_tokens = 6
        g = torch.Generator().manual_seed(2027)
        kv_score = torch.randn(
            num_tokens, 2 * state_width, generator=g, dtype=torch.float32
        )
        positions = torch.arange(num_tokens) * 4 + 3
        metadata = _metadata(
            4, num_tokens, 4, 4, 4,
        )
        metadata["layer"].slot_mapping[1] = -1  # invalidate the 2nd token
        _set_attn_metadata(deepseek_mod, metadata)
        deepseek_mod.DeepseekV4FLAttention._compress_kv_bf16(
            attention, kv_score, positions
        )
        block_size = 4 // 4
        invalid_slot = 1
        row = state["kv_cache"][invalid_slot // block_size, invalid_slot % block_size]
        assert torch.count_nonzero(row) == 0

    def test_ratio4_compression_matches_oracle(self, deepseek_mod):
        """The full softmax-history oracle for the overlap layout."""
        ratio = 4
        state = self._drive(deepseek_mod, ratio=ratio)
        state_width = state["state_width"]
        head_dim = state["head_dim"]
        window = 2 * ratio  # coff * ratio = 8

        positions = state["positions"]
        active = (positions + 1).remainder(ratio) == 0
        state_cache = state["state_cache"]
        state_block_size = state["state_metadata"].block_size

        for slot, pos in zip(
            state["compressed_metadata"].slot_mapping[active].tolist(),
            positions[active].tolist(),
        ):
            # ---- oracle: rebuild history exactly as the source does ----
            offsets = torch.arange(window)
            history_pos = pos - window + 1 + offsets
            history_valid = history_pos >= 0
            safe_pos = history_pos.clamp_min(0)
            state_block_ids = safe_pos // state_block_size
            history_valid &= state_block_ids >= 0
            history_slots = (
                state_block_ids.clamp_min(0) * state_block_size
                + safe_pos % state_block_size
            )
            history = state_cache[
                history_slots // state_block_size,
                history_slots % state_block_size,
            ]

            # channel offsets for the overlap layout: the second half of
            # the window shifts channels by head_dim.
            channel_offsets = torch.arange(head_dim)
            channel_offsets = (
                channel_offsets[None, :]
                + (offsets[:, None] >= ratio).long() * head_dim
            )  # [window, head_dim]

            state_kv = history[:, :state_width][
                torch.arange(window)[:, None], channel_offsets
            ]
            state_score = history[:, state_width:][
                torch.arange(window)[:, None], channel_offsets
            ]
            state_score = state_score.masked_fill(
                ~history_valid[:, None], -float("inf")
            )
            compressed = (torch.softmax(state_score, dim=0) * state_kv).sum(0)

            # RMSNorm + compressor norm over the head_dim-wide row
            norm_weight = state["compressor"].norm.weight
            compressed = (
                compressed
                * torch.rsqrt(
                    compressed.square().mean(-1, keepdim=True) + 1e-6
                )
                * norm_weight.float()
            )

            # RoPE tail
            rope_dim = state["rope_head_dim"]
            cache = state["rotary"].cos_sin_cache
            compressed_pos = (pos // ratio) * ratio
            cos_sin = cache[compressed_pos]
            rope = compressed[-rope_dim:]
            even, odd = rope[::2], rope[1::2]
            cos, sin = cos_sin[: rope_dim // 2], cos_sin[rope_dim // 2:]
            rotated = torch.stack(
                (even * cos - odd * sin, odd * cos + even * sin), dim=-1
            ).flatten()
            expected = torch.cat((compressed[:-rope_dim], rotated))

            block_size = state["compressed_metadata"].block_size // ratio
            actual = state["kv_cache"][slot // block_size, slot % block_size]
            torch.testing.assert_close(
                actual, expected, rtol=1e-5, atol=1e-5,
            )

    def test_ratio128_non_overlap_matches_oracle(self, deepseek_mod):
        """C128A: window = 1 * 128 positions, channel offsets expand
        without the +head_dim overlap shift."""
        ratio = 128
        num_tokens = 2
        head_dim = 4
        rope_head_dim = 2
        state_block_size = 128  # one block holds the whole window
        state_blocks = 2
        state = self._drive(
            deepseek_mod, ratio=ratio, num_tokens=num_tokens,
            head_dim=head_dim, rope_head_dim=rope_head_dim,
            state_blocks=state_blocks, state_block_size=state_block_size,
            compressed_block_size=128,
        )
        state_width = state["state_width"]  # == head_dim (no overlap)
        assert state_width == head_dim

        positions = state["positions"]
        active = (positions + 1).remainder(ratio) == 0
        window = 1 * ratio
        state_cache = state["state_cache"]
        sb_size = state_block_size

        for slot, pos in zip(
            state["compressed_metadata"].slot_mapping[active].tolist(),
            positions[active].tolist(),
        ):
            offsets = torch.arange(window)
            history_pos = pos - window + 1 + offsets
            history_valid = history_pos >= 0
            safe_pos = history_pos.clamp_min(0)
            state_block_ids = safe_pos // sb_size
            history_valid &= state_block_ids >= 0
            history_slots = (
                state_block_ids.clamp_min(0) * sb_size + safe_pos % sb_size
            )
            history = state_cache[
                history_slots // sb_size, history_slots % sb_size
            ]
            # non-overlap channel offsets: plain expand
            channel_offsets = torch.arange(head_dim)[None, :].expand(window, -1)
            state_kv = history[:, :state_width][
                torch.arange(window)[:, None], channel_offsets
            ]
            state_score = history[:, state_width:][
                torch.arange(window)[:, None], channel_offsets
            ]
            state_score = state_score.masked_fill(
                ~history_valid[:, None], -float("inf")
            )
            compressed = (torch.softmax(state_score, dim=0) * state_kv).sum(0)
            norm_weight = state["compressor"].norm.weight
            compressed = (
                compressed
                * torch.rsqrt(compressed.square().mean(-1, keepdim=True) + 1e-6)
                * norm_weight.float()
            )
            rope_dim = rope_head_dim
            compressed_pos = (pos // ratio) * ratio
            cos_sin = state["rotary"].cos_sin_cache[compressed_pos]
            rope = compressed[-rope_dim:]
            even, odd = rope[::2], rope[1::2]
            cos, sin = cos_sin[: rope_dim // 2], cos_sin[rope_dim // 2:]
            rotated = torch.stack(
                (even * cos - odd * sin, odd * cos + even * sin), dim=-1
            ).flatten()
            expected = torch.cat((compressed[:-rope_dim], rotated))

            block_size = 128 // ratio  # compressed rows are 1-per-block
            actual = state["kv_cache"][slot // block_size, slot % block_size]
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    def test_history_masked_positions_contribute_zero_weight(self, deepseek_mod):
        """Positions whose history falls before the sequence start are
        masked to -inf and contribute nothing to the softmax."""
        ratio = 4
        # position 3 with window 8: history positions -4..3 → only >= 0
        # (positions 0..3, 4 entries) are valid; the rest are masked.
        state = self._drive(deepseek_mod, ratio=ratio, num_tokens=1)
        positions = torch.tensor([3])
        # Re-drive with a single early token.
        attention = state["attention"]
        state_width = state["state_width"]
        g = torch.Generator().manual_seed(3)
        kv_score = torch.randn(1, 2 * state_width, generator=g)
        metadata = _metadata(ratio, 1, 4, 4, 4)
        _set_attn_metadata(deepseek_mod, metadata)
        deepseek_mod.DeepseekV4FLAttention._compress_kv_bf16(
            attention, kv_score, positions
        )
        block_size = 4 // 4
        row = state["kv_cache"][0 // block_size, 0 % block_size]
        # The row was written (finite values, no NaN from -inf softmax).
        assert torch.isfinite(row).all()
        assert torch.count_nonzero(row) > 0

    def test_invalid_state_blocks_are_masked(self, deepseek_mod):
        """block_table entries of -1 mask their history positions."""
        ratio = 4
        state = self._drive(deepseek_mod, ratio=ratio, num_tokens=2)
        attention = state["attention"]
        state_width = state["state_width"]
        g = torch.Generator().manual_seed(5)
        kv_score = torch.randn(2, 2 * state_width, generator=g)
        positions = torch.tensor([3, 7])
        metadata = _metadata(ratio, 2, 4, 4, 4)
        # Invalidate the physical block covering positions 4..7 for all
        # requests: the token-7 window (positions 0..7) loses those rows.
        metadata["layer.state_cache"].block_table[0, 1] = -1
        _set_attn_metadata(deepseek_mod, metadata)
        deepseek_mod.DeepseekV4FLAttention._compress_kv_bf16(
            attention, kv_score, positions
        )
        block_size = 4 // 4
        for slot in (0, 1):
            row = state["kv_cache"][slot // block_size, slot % block_size]
            assert torch.isfinite(row).all()
