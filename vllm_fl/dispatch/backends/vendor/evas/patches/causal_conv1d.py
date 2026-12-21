# Copyright (c) 2026 BAAI. All rights reserved.
"""Causal convolution for GDN prefill and decode on LPU.

Routes LPU calls to ``flaggems_vllm``'s EVAS Triton ``causal_conv1d_fn``
(tiled 2-D prefill) and ``causal_conv1d_update`` (capture-safe decode, zero
host syncs), while retaining the pure-PyTorch reference path for CPU unit tests
or when the EVAS Triton ops are unavailable.
"""

from __future__ import annotations

import os

import torch

from ..local.gems_ops import get_gems_op
from ._patch_utils import rebind, record_binding

_PATCHED = False
_EVAS_TRITON_CONV_FN = None
_EVAS_TRITON_CONV_UPDATE = None
_EVAS_TRITON_PROBED = False


def _evas_conv_ops():
    global _EVAS_TRITON_CONV_FN, _EVAS_TRITON_CONV_UPDATE
    if os.environ.get("VLLM_FL_EVAS_TRITON_CONV1D", "1").strip() == "0":
        return None, None
    if not _EVAS_TRITON_PROBED:
        globals()["_EVAS_TRITON_PROBED"] = True
        _EVAS_TRITON_CONV_FN = get_gems_op("causal_conv1d_fn", required=False)
        _EVAS_TRITON_CONV_UPDATE = get_gems_op("causal_conv1d_update", required=False)
    return _EVAS_TRITON_CONV_FN, _EVAS_TRITON_CONV_UPDATE


def _contig_or_none(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    if not tensor.is_contiguous() or tensor.storage_offset() != 0:
        return tensor.clone(memory_format=torch.contiguous_format)
    if (
        tensor.device.type == "lpu"
        and tensor.numel() > 0
        and getattr(tensor, "split_dim", lambda: -1)() != -1
        and tensor.untyped_storage().size() // tensor.element_size() != tensor.numel()
    ):
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor

_SILU_NAMES = ("silu", "swish")


def _silu(values: torch.Tensor) -> torch.Tensor:
    return values * torch.sigmoid(values)


def _apply_activation(values: torch.Tensor, activation) -> torch.Tensor:
    if activation is True or activation in _SILU_NAMES:
        return _silu(values)
    return values


def _weights(weight: torch.Tensor) -> torch.Tensor:
    """The [D, width] taps in fp32: the kernels accumulate in fp32."""
    return weight.to(torch.float32)


def _conv_one(
    out_row: torch.Tensor,
    history: torch.Tensor,
    values: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation,
) -> torch.Tensor:
    """Write one row's outputs; return the next history [D, width - 1].

    ``values`` is [D, tokens]; ``history`` is [D, width - 1]; the shifted
    slices replay the causal window the kernels load per token.
    """
    width = weight.shape[1]
    tokens = values.shape[1]
    padded = torch.cat([history, values], dim=1).to(torch.float32)
    acc = padded[:, :tokens] * weight[:, 0:1]
    for j in range(1, width):
        acc = acc + padded[:, j : j + tokens] * weight[:, j : j + 1]
    if bias is not None:
        acc = acc + bias.to(torch.float32).unsqueeze(1)
    out_row.copy_(_apply_activation(acc, activation).to(out_row.dtype))
    return padded[:, tokens : tokens + width - 1]


def _conv_prefill(
    x, weight, bias, conv_states, query_start_loc, cache_indices,
    has_initial_state, activation, pad_slot_id, null_block_id,
):
    out = torch.empty_like(x)
    starts = query_start_loc.cpu().tolist()
    slots = cache_indices.cpu().tolist() if cache_indices is not None else None
    initial = (
        has_initial_state.cpu().tolist() if has_initial_state is not None else None
    )
    taps = _weights(weight)
    skip = (pad_slot_id, null_block_id)
    for batch_idx in range(len(starts) - 1):
        start, end = starts[batch_idx], starts[batch_idx + 1]
        if end <= start:
            continue
        slot = slots[batch_idx] if slots is not None else batch_idx
        if slot in skip:
            # Padded and null cache lines keep zeros and are never touched.
            out[:, start:end] = 0
            continue
        history = conv_states[slot]
        if initial is not None and not initial[batch_idx]:
            # A fresh request starts from zeros.  ``zeros_like`` of a window
            # over a shared state backing stages the whole backing (2x on
            # LPU), so build the same-shaped zeros without reading it.
            history = torch.zeros(
                history.shape, dtype=history.dtype, device=history.device
            )
        new_history = _conv_one(
            out[:, start:end], history, x[:, start:end], taps, bias, activation
        )
        conv_states[slot].copy_(new_history.to(conv_states.dtype))
    return out


def _conv_update(
    x, conv_state, weight, bias, activation, conv_state_indices,
    query_start_loc, pad_slot_id, null_block_id,
):
    taps = _weights(weight)
    skip = (pad_slot_id, null_block_id)
    out = torch.empty_like(x)

    if query_start_loc is not None:
        # Varlen rows: one state slot per token, grouped by request.
        starts = query_start_loc.cpu().tolist()
        slots = conv_state_indices.cpu().tolist()
        for batch_idx in range(len(starts) - 1):
            for token in range(starts[batch_idx], starts[batch_idx + 1]):
                _update_one(
                    out, x, token, conv_state, taps, bias, activation,
                    slots[token], skip,
                )
        return out

    if x.dim() == 3:
        slots = conv_state_indices.cpu().tolist()
        for row in range(x.shape[0]):
            slot = slots[row]
            if slot in skip:
                out[row] = 0
                continue
            history = conv_state[slot]
            new_history = _conv_one(
                out[row], history, x[row], taps, bias, activation
            )
            conv_state[slot].copy_(new_history.to(conv_state.dtype))
        return out

    # [tokens, dim]: each row is one token against its own cache line.
    slots = conv_state_indices.cpu().tolist()
    for row in range(x.shape[0]):
        _update_one(
            out, x, row, conv_state, taps, bias, activation,
            slots[row], skip,
        )
    return out


def _update_one(
    out, x, row, conv_state, taps, bias, activation, slot, skip,
):
    if slot in skip:
        out[row] = 0
        return
    history = conv_state[slot]  # [dim, width - 1]
    values = x[row].reshape(history.shape[0], -1)  # [dim, 1]
    new_history = _conv_one(
        out[row].reshape(history.shape[0], -1), history, values, taps, bias,
        activation,
    )
    conv_state[slot].copy_(new_history.to(conv_state.dtype))


def _wrap():
    from vllm.model_executor.layers.mamba.ops import causal_conv1d as upstream

    pad_slot_id = getattr(upstream, "PAD_SLOT_ID", -1)
    null_block_id = getattr(upstream, "NULL_BLOCK_ID", 0)

    def causal_conv1d_fn(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices=None,
        has_initial_state=None,
        activation="silu",
        pad_slot_id=pad_slot_id,
        null_block_id=null_block_id,
        block_idx_first_scheduled_token=None,
        block_idx_last_scheduled_token=None,
        initial_state_idx=None,
        num_computed_tokens=None,
        block_size_to_align=0,
        metadata=None,
        validate_data=False,
    ):
        if (
            block_idx_first_scheduled_token is not None
            or block_idx_last_scheduled_token is not None
            or initial_state_idx is not None
            or num_computed_tokens is not None
            or block_size_to_align not in (0, None)
        ):
            # The fallback path below has no APC block-alignment semantics;
            # fail fast instead of silently computing with unrotated state.
            raise NotImplementedError(
                "Causal convolution block-aligned prefill rotation is unsupported"
            )
        dtype = x.dtype
        if x.device.type == "lpu":
            evas_fn, _ = _evas_conv_ops()
            if evas_fn is not None:
                # Upstream causal_conv1d_fn preserves the caller's (1, D)
                # column-major layout (e.g. mixed_qkv.transpose(0, 1)) so a
                # subsequent .transpose(0, 1) yields contiguous [T, D] for
                # fused_post_conv_prep.  EVAS's tiled kernel always returns
                # row-major [D, T]; restore column-major strides when needed.
                preserve_col_major = (
                    x.ndim == 2
                    and x.shape[0] > 1
                    and x.stride(0) == 1
                    and x.stride(1) >= x.shape[0]
                )
                x_in = x if dtype == conv_states.dtype else x.to(conv_states.dtype)
                x_in = _contig_or_none(x_in)
                w_in = _contig_or_none(weight)
                qsl = _contig_or_none(query_start_loc)
                reqs = int(qsl.numel()) - 1
                slots = cache_indices
                if slots is not None:
                    slots = slots.reshape(-1)
                    if slots.numel() > reqs:
                        slots = slots[:reqs]
                    slots = _contig_or_none(slots)
                init_mask = has_initial_state
                if init_mask is not None:
                    init_mask = init_mask.reshape(-1)
                    if init_mask.numel() > reqs:
                        init_mask = init_mask[:reqs]
                    init_mask = _contig_or_none(init_mask)
                out = evas_fn(
                    x_in,
                    w_in,
                    _contig_or_none(bias),
                    conv_states,
                    qsl,
                    cache_indices=slots,
                    has_initial_state=init_mask,
                    activation=activation,
                    pad_slot_id=pad_slot_id,
                    null_block_id=null_block_id,
                )
                if out.dtype != dtype:
                    out = out.to(dtype)
                if preserve_col_major and out.stride(0) != 1:
                    out = out.transpose(0, 1).contiguous().transpose(0, 1)
                return out

        if dtype != conv_states.dtype:
            x = x.to(conv_states.dtype)
        out = _conv_prefill(
            x, weight, bias, conv_states, query_start_loc, cache_indices,
            has_initial_state, activation, pad_slot_id, null_block_id,
        )
        return out.to(dtype)

    def causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias=None,
        activation=None,
        conv_state_indices=None,
        num_accepted_tokens=None,
        query_start_loc=None,
        max_query_len=-1,
        null_block_id=null_block_id,
        block_idx_last_scheduled_token=None,
        initial_state_idx=None,
        validate_data=False,
        out=None,
    ):
        if num_accepted_tokens is not None:
            raise NotImplementedError(
                "Causal convolution speculative rotation is unsupported"
            )
        if (
            block_idx_last_scheduled_token is not None
            or initial_state_idx is not None
        ):
            # The fallback path below ignores block-aligned state rotation;
            # fail fast instead of silently writing an unrotated state.
            raise NotImplementedError(
                "Causal convolution block-aligned state rotation is unsupported"
            )
        dtype = x.dtype
        if x.device.type == "lpu":
            _, evas_update = _evas_conv_ops()
            if evas_update is not None:
                x_in = x if dtype == conv_state.dtype else x.to(conv_state.dtype)
                x_in = _contig_or_none(x_in)
                w_in = _contig_or_none(weight)
                qsl = _contig_or_none(query_start_loc)
                slots = conv_state_indices
                if slots is not None:
                    slots = slots.reshape(-1)
                    expected_reqs = (
                        int(qsl.numel()) - 1 if qsl is not None else int(x_in.shape[0])
                    )
                    if slots.numel() > expected_reqs:
                        slots = slots[:expected_reqs]
                    slots = _contig_or_none(slots)
                result = evas_update(
                    x_in,
                    conv_state,
                    w_in,
                    bias=_contig_or_none(bias),
                    activation=activation,
                    conv_state_indices=slots,
                    num_accepted_tokens=None,
                    query_start_loc=qsl,
                    max_query_len=max_query_len,
                    null_block_id=null_block_id,
                    validate_data=False,
                )
                if result.dtype != dtype:
                    result = result.to(dtype)
                if out is not None:
                    out.copy_(result)
                    return out
                return result

        if dtype != conv_state.dtype:
            x = x.to(conv_state.dtype)
        result = _conv_update(
            x, conv_state, weight, bias, activation, conv_state_indices,
            query_start_loc, pad_slot_id, null_block_id,
        )
        result = result.to(dtype)
        if out is not None:
            out.copy_(result)
            return out
        return result

    return causal_conv1d_fn, causal_conv1d_update


def patch_causal_conv1d() -> None:
    """Swap the GDN causal-convolution entry points for the torch contract."""
    if _PATCHED:
        return
    from vllm.model_executor.layers.mamba.ops import causal_conv1d as upstream

    fn, update = _wrap()
    replacements = {
        "causal_conv1d_fn": (upstream.causal_conv1d_fn, fn),
        "causal_conv1d_update": (upstream.causal_conv1d_update, update),
    }
    record_binding(upstream, "causal_conv1d_fn")
    upstream.causal_conv1d_fn = fn
    record_binding(upstream, "causal_conv1d_update")
    upstream.causal_conv1d_update = update
    rebind(replacements)
    globals()["_PATCHED"] = True
