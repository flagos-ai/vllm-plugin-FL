# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors

"""Adapt upstream GDN metadata to FL-dispatched numerical operators."""

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

from vllm_fl.dispatch import CachedOp

_gdn_decode = CachedOp("gdn_decode")
_gdn_prefill = CachedOp("gdn_prefill")


class AscendQwenGatedDeltaNetAttention(QwenGatedDeltaNetAttention):
    """Reference GDN with fixed-width graph and ragged eager verification."""

    def bind_kv_cache(self, kv_cache) -> None:
        from vllm_fl.kv_cache.ascend.hybrid import (
            dense_mamba_views,
            uses_dense_hybrid_cache,
        )

        if not uses_dense_hybrid_cache(self.model_config):
            super().bind_kv_cache(kv_cache)
            return
        # vLLM 0.28 binds raw byte pages through the layer. Preserve Ascend's
        # dense convolution/SSM slabs over the scheduler's shared allocation.
        self.kv_cache = tuple(
            dense_mamba_views(
                kv_cache.view(-1),
                self.get_state_shape(),
                self.get_state_dtype(),
                kv_cache.shape[0],
            )
        )

    def _warmup_prefill_kernels(self, *args, **kwargs):
        # There are no Triton prefill kernels in this reference implementation.
        return

    def _operator_kwargs(self):
        return dict(
            conv_weights=self.conv1d.weight.view(self.conv1d.weight.size(0), -1),
            conv_bias=self.conv1d.bias,
            activation=self.activation,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            num_key_heads=self.num_k_heads // self.tp_size,
            num_value_heads=self.num_v_heads // self.tp_size,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
        )

    def _forward_core(self, mixed_qkv, b, a, core_attn_out):
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            return
        metadata = metadata[self.prefix]
        conv_state, ssm_state = self.kv_cache
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        if metadata.spec_sequence_masks is not None:
            self._spec_decode(
                metadata, mixed_qkv, a, b, core_attn_out, conv_state, ssm_state
            )
            if not metadata.num_prefills:
                return
            # The builder folds regular decodes into prefills in mixed batches.
            tokens = metadata.non_spec_token_indx
            output = core_attn_out.new_empty((tokens.numel(), *core_attn_out.shape[1:]))
            self._regular_forward(
                metadata,
                mixed_qkv.index_select(0, tokens),
                a.index_select(0, tokens),
                b.index_select(0, tokens),
                output,
                conv_state,
                ssm_state,
            )
            core_attn_out.index_copy_(0, tokens.long(), output)
            return
        self._regular_forward(
            metadata, mixed_qkv, a, b, core_attn_out, conv_state, ssm_state
        )

    def _spec_decode(self, metadata, x, a, b, output, conv, ssm):
        # Each sequence has a single sliding convolution history and one
        # recurrent checkpoint per verified token. Snapshot the accepted
        # prefix before writing any of this round's checkpoints.
        table = metadata.spec_state_indices_tensor
        if not metadata.num_prefills and getattr(
            metadata, "uniform_spec_sequence_length", None
        ) == table.size(1):
            # V2 stages the table and accepted counts at stable addresses.
            # Keep padded lanes at slot zero and never read them on the host.
            n, length = table.shape
            self._verify_group(
                x,
                a,
                b,
                output,
                conv,
                ssm,
                table.long().clamp_min(0),
                metadata.num_accepted_tokens[:n].long()[:, None] - 1,
                torch.arange(n * length, device=x.device).view(n, length),
            )
            return
        count = metadata.num_spec_decodes
        starts = metadata.spec_query_start_loc[: count + 1].long()
        slots = metadata.spec_state_indices_tensor[:count].long()
        offsets = metadata.num_accepted_tokens[:count].long() - 1
        kwargs = self._operator_kwargs()
        width = kwargs["conv_weights"].size(-1) - 1
        groups = {}
        # One host read for the eager plan. Validate all active rows before
        # dispatch so a bad later group cannot partially advance the cache.
        plan = torch.cat((starts.diff()[:, None], offsets[:, None], slots), dim=1)
        for row, (length, offset, *blocks) in enumerate(plan.tolist()):
            if not 0 < length <= slots.size(1) or width + length - 1 > conv.size(-1):
                raise ValueError("Invalid GDN speculative checkpoint capacity")
            if not 0 <= offset < len(blocks) or width + offset > conv.size(-1):
                raise ValueError("Invalid GDN accepted-token offset")
            if any(
                not 0 < block < ssm.size(0)
                for block in (*blocks[:length], blocks[offset])
            ):
                raise ValueError("Invalid GDN speculative state slot")
            groups.setdefault(length, []).append(row)

        for length, rows in groups.items():
            idx = torch.tensor(rows, device=x.device)
            table = slots.index_select(0, idx)
            accepted = offsets.index_select(0, idx)[:, None]
            first = starts.index_select(0, idx)
            positions = first[:, None] + torch.arange(length, device=x.device)
            tokens = metadata.spec_token_indx.index_select(
                0, positions.flatten()
            ).long()
            self._verify_group(
                x, a, b, output, conv, ssm, table, accepted, tokens.view(-1, length)
            )

    def _verify_group(self, x, a, b, output, conv, ssm, table, accepted, token_indices):
        n, length = token_indices.shape
        kwargs = self._operator_kwargs()
        width = kwargs["conv_weights"].size(-1) - 1
        if width + length - 1 > conv.size(-1):
            raise ValueError("Invalid GDN speculative checkpoint capacity")
        initial = table.gather(1, accepted).flatten()
        history = conv.index_select(0, table[:, 0])
        window = accepted + torch.arange(width, device=x.device)
        # gdn_decode reserves row zero for padding.
        lanes = torch.arange(1, n + 1, device=x.device)
        local_conv = conv.new_empty((n + 1, conv.size(1), width))
        local_ssm = ssm.new_empty((n + 1, *ssm.shape[1:]))
        local_conv[1:].copy_(
            history.gather(2, window[:, None, :].expand(-1, conv.size(1), -1))
        )
        local_ssm[1:].copy_(ssm.index_select(0, initial))
        for step in range(length):
            tokens = token_indices[:, step].contiguous()
            out = output.new_empty((n, *output.shape[1:]))
            _gdn_decode(
                x.index_select(0, tokens),
                a.index_select(0, tokens),
                b.index_select(0, tokens),
                lanes,
                local_conv,
                local_ssm,
                out,
                packed_beta=self.enable_packed_recurrent_decode,
                **kwargs,
            )
            output.index_copy_(
                0, tokens, torch.where((table[:, 0] > 0)[:, None, None], out, 0)
            )
            dest = table[:, step].contiguous()
            ssm.index_copy_(
                0,
                dest,
                torch.where((dest > 0)[:, None, None, None], local_ssm[1:], ssm[:1]),
            )
            history[..., step : step + width].copy_(local_conv[1:])
        base = table[:, 0].contiguous()
        conv.index_copy_(
            0, base, torch.where((base > 0)[:, None, None], history, conv[:1])
        )

    def _regular_forward(
        self, metadata, mixed_qkv, a, b, core_attn_out, conv_state, ssm_state
    ):
        indices = metadata.non_spec_state_indices_tensor
        num_decode = metadata.num_decode_tokens
        op_kwargs = self._operator_kwargs()
        conv_state = conv_state[..., : op_kwargs["conv_weights"].size(-1) - 1]
        if metadata.num_prefills == 0:
            n = metadata.num_actual_tokens
            _gdn_decode(
                mixed_qkv[:n],
                a[:n],
                b[:n],
                indices[:n],
                conv_state,
                ssm_state,
                core_attn_out[:n],
                packed_beta=self.enable_packed_recurrent_decode,
                **op_kwargs,
            )
            return
        if num_decode:
            _gdn_decode(
                mixed_qkv[:num_decode],
                a[:num_decode],
                b[:num_decode],
                indices[:num_decode],
                conv_state,
                ssm_state,
                core_attn_out[:num_decode],
                packed_beta=False,
                **op_kwargs,
            )

        # Variable-length prefill is outside FULL_DECODE_ONLY capture. Sequence
        # boundaries may be read on host here; never do so in the decode path.
        starts = metadata.non_spec_query_start_loc.cpu().tolist()
        slots = indices.cpu().tolist()
        for seq in range(metadata.num_decodes, len(starts) - 1):
            start, end = starts[seq : seq + 2]
            slot = slots[seq]
            if slot <= 0 or start == end:
                continue
            _gdn_prefill(
                mixed_qkv[start:end],
                a[start:end],
                b[start:end],
                indices[seq : seq + 1],
                metadata.has_initial_state[seq : seq + 1],
                conv_state,
                ssm_state[slot],
                core_attn_out[start:end],
                **op_kwargs,
            )
