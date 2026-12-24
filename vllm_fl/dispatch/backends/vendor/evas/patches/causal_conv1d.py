# Copyright (c) 2026 BAAI. All rights reserved.
"""Causal convolution for GDN prefill and decode on LPU.

Routes LPU calls to ``flaggems_vllm``'s EVAS Triton ``causal_conv1d_fn``
(tiled 2-D prefill) and ``causal_conv1d_update`` (capture-safe decode, zero
host syncs).  The public provider is required on LPU; unsupported rotation
arguments fail fast, and a missing provider raises instead of running a second
pure-PyTorch copy of the convolution and state update.
"""

from __future__ import annotations

from ..local.gems_ops import get_gems_op
from ..local.lpu_tensors import dense_lpu_tensor
from ._patch_utils import rebind, record_binding

_PATCHED = False
_EVAS_TRITON_CONV_FN = None
_EVAS_TRITON_CONV_UPDATE = None
_EVAS_TRITON_PROBED = False


def _evas_conv_ops():
    global _EVAS_TRITON_CONV_FN, _EVAS_TRITON_CONV_UPDATE
    if not _EVAS_TRITON_PROBED:
        globals()["_EVAS_TRITON_PROBED"] = True
        _EVAS_TRITON_CONV_FN = get_gems_op("causal_conv1d_fn", required=False)
        _EVAS_TRITON_CONV_UPDATE = get_gems_op("causal_conv1d_update", required=False)
    return _EVAS_TRITON_CONV_FN, _EVAS_TRITON_CONV_UPDATE


def _wrap():
    from vllm.model_executor.layers.mamba.ops import causal_conv1d as upstream

    pad_slot_id = getattr(upstream, "PAD_SLOT_ID", -1)
    null_block_id = getattr(upstream, "NULL_BLOCK_ID", 0)
    orig_fn = upstream.causal_conv1d_fn
    orig_update = upstream.causal_conv1d_update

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
            # The LPU provider path has no APC block-alignment semantics;
            # fail fast instead of silently computing with unrotated state.
            raise NotImplementedError(
                "Causal convolution block-aligned prefill rotation is unsupported"
            )
        dtype = x.dtype
        if x.device.type == "lpu":
            evas_fn, _ = _evas_conv_ops()
            if evas_fn is None:
                raise RuntimeError(
                    "EVAS causal_conv1d_fn provider is required on LPU; install "
                    "flaggems_vllm with causal_conv1d_fn"
                )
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
            x_in = dense_lpu_tensor(x_in)
            w_in = dense_lpu_tensor(weight)
            qsl = dense_lpu_tensor(query_start_loc)
            reqs = int(qsl.numel()) - 1
            slots = cache_indices
            if slots is not None:
                slots = slots.reshape(-1)
                if slots.numel() > reqs:
                    slots = slots[:reqs]
                slots = dense_lpu_tensor(slots)
            init_mask = has_initial_state
            if init_mask is not None:
                init_mask = init_mask.reshape(-1)
                if init_mask.numel() > reqs:
                    init_mask = init_mask[:reqs]
                init_mask = dense_lpu_tensor(init_mask)
            out = evas_fn(
                x_in,
                w_in,
                dense_lpu_tensor(bias),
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

        return orig_fn(
            x,
            weight,
            bias,
            conv_states,
            query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            pad_slot_id=pad_slot_id,
            null_block_id=null_block_id,
            metadata=metadata,
            validate_data=validate_data,
        )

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
            # The LPU provider path ignores block-aligned state rotation;
            # fail fast instead of silently writing an unrotated state.
            raise NotImplementedError(
                "Causal convolution block-aligned state rotation is unsupported"
            )
        dtype = x.dtype
        if x.device.type == "lpu":
            _, evas_update = _evas_conv_ops()
            if evas_update is None:
                raise RuntimeError(
                    "EVAS causal_conv1d_update provider is required on LPU; install "
                    "flaggems_vllm with causal_conv1d_update"
                )
            x_in = x if dtype == conv_state.dtype else x.to(conv_state.dtype)
            x_in = dense_lpu_tensor(x_in)
            w_in = dense_lpu_tensor(weight)
            qsl = dense_lpu_tensor(query_start_loc)
            slots = conv_state_indices
            if slots is not None:
                slots = slots.reshape(-1)
                expected_reqs = (
                    int(qsl.numel()) - 1 if qsl is not None else int(x_in.shape[0])
                )
                if slots.numel() > expected_reqs:
                    slots = slots[:expected_reqs]
                slots = dense_lpu_tensor(slots)
            result = evas_update(
                x_in,
                conv_state,
                w_in,
                bias=dense_lpu_tensor(bias),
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

        return orig_update(
            x,
            conv_state,
            weight,
            bias=bias,
            activation=activation,
            conv_state_indices=conv_state_indices,
            num_accepted_tokens=None,
            query_start_loc=query_start_loc,
            max_query_len=max_query_len,
            null_block_id=null_block_id,
            validate_data=validate_data,
            out=out,
        )

    return causal_conv1d_fn, causal_conv1d_update


def patch_causal_conv1d() -> None:
    """Swap the GDN causal-convolution entry points for the EVAS contract."""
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
