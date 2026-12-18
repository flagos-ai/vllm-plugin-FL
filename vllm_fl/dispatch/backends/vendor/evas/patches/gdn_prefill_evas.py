# Copyright (c) 2026 BAAI. All rights reserved.
"""Route Qwen3.5/3.6 GDN prefill to the flaggems-vllm EVAS chunk chain.

The vendored FLA chunk kernels (``chunk_local_cumsum``,
``chunk_scaled_dot_kkt``, ``solve_tril``, ``recompute_w_u``,
``chunk_delta_h``, ``chunk_fwd_o``) cannot all be built by EVAS fc-opt --
they share a boolean-masked store that lowers to an i8-conditioned
``arith.select`` -- and shimming them one by one would keep a second copy of
the whole algorithm.  flaggems-vllm already ships the same un-fused chain
under its EVAS backend (int32 index math, double-die head split, fp32
intermediates); this patch calls it at the model's FLA boundary instead.

Dependency tier: the public ``flaggems_vllm.chunk_gated_delta_rule`` operator
(EVAS backend override) is the provider's operator surface.  It already owns
q/k L2 normalization, head-first layout conversion, ``core_attn_out`` writes,
and the full chunk algorithm; this module keeps only the FLA-boundary adapter.
On EVAS the public wrapper also accepts optional ``chunk_indices`` /
``chunk_offsets`` beyond the generic public signature; the adapter passes those
only when the resolved callable accepts them.

What this adapter owns (everything else is delegated):

* FLA argument marshalling: scale default, ``output_final_state``, ``kwargs``.
* state layout, transposed on the way in and out (see below).
* dense zero-offset ``cu_seqlens`` on LPU before calling the public op.

Consumers still awaiting a stable-API replacement: ``chunk_local_cumsum``,
``chunk_scaled_dot_kkt``, ``solve_tril``, ``recompute_w_u``, ``chunk_delta_h``
(exposed as ``chunk_gated_delta_rule_fwd_h``), ``chunk_fwd_o``, plus the
provider's chunk index preparation and non-finite recovery helpers.  Replacing
them needs the provider to publish an official op plus numeric cases; the
differences a replacement must preserve are:

* **Layout/stride**: the provider state is ``[N, H, K, V]`` (dim 1 = head) and
  ``initial_state``/``final_state`` are transposed here because FLA and the
  model's ``ssm_state`` use ``[N, H, V, K]``.  With ``K == V == 128`` in this
  model the shapes alone do not catch a missed transpose.
* **Dtype**: the chain keeps an fp32 triangular inverse and fp32
  intermediates until the public return; ``beta``/``g`` must be floating
  point, and ``initial_state`` may be the q dtype or fp32.
* **Mutation**: the provider forward returns fresh tensors and writes nothing
  into caller buffers; the ``core_attn_out`` in-place contract is fulfilled
  here.  ``cu_seqlens`` is read-only and must be dense with zero storage
  offset on LPU.
* **Dual die**: the chain splits heads across dies and requires
  ``ceil(H / 2) % (H // Hg) == 0`` for GQA; with fewer than two value heads it
  falls back to the generic provider implementation, which this patch does not
  model.

The official stable API and the numeric cases that pin these differences are a
cross-team dependency: this repository cannot self-prove them, and no change
here should be read as such proof.  Only the boundary contract (arguments out,
``o``/``final_state`` back) is testable from this tree.

Restore condition: hand ``fla_chunk_gated_delta_rule`` back to FLA once EVAS
can build the FLA chunk kernel family, and re-run the contract probe
(``deploy_logs/t43-27b/probe_evas_chain.py``).
"""

from __future__ import annotations

import functools
import inspect

import torch

from ._patch_utils import is_patched, mark_patched, rebind, record_binding

_PATCHED = False


def _dense_zero_offset(tensor: torch.Tensor) -> torch.Tensor:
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


def _evas_chunk_gated_delta_rule(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    chunk_indices=None,
    chunk_offsets=None,
    use_qk_l2norm_in_kernel=False,
    core_attn_out=None,
    **_kwargs,
):
    """FLA ``chunk_gated_delta_rule`` contract on top of the public EVAS op."""
    # Resolve the public provider operator lazily so the dependency is only
    # imported when the GDN prefill path actually runs.
    from ..local.gems_ops import get_gems_op

    chunk_rule = get_gems_op("chunk_gated_delta_rule")
    if scale is None:
        scale = k.shape[-1] ** -0.5
    state = None
    if initial_state is not None:
        # [N, H, V, K] (FLA) -> [N, H, K, V] (public op).
        state = initial_state.transpose(-1, -2).contiguous()
    if cu_seqlens is not None and cu_seqlens.device.type == "lpu":
        cu_seqlens = _dense_zero_offset(cu_seqlens)
    # The generic public signature has no chunk metadata arguments; the EVAS
    # backend implementation adds them.  Resolve the supported set instead of
    # assuming one signature.
    chunk_kwargs = {}
    if chunk_indices is not None or chunk_offsets is not None:
        parameters = inspect.signature(chunk_rule).parameters
        if "chunk_indices" in parameters:
            chunk_kwargs["chunk_indices"] = chunk_indices
        if "chunk_offsets" in parameters:
            chunk_kwargs["chunk_offsets"] = chunk_offsets
    # FLA passes seq-first [B, T, H, *] tensors while the public wrapper takes
    # beta/g by keyword; head_first=False keeps the FLA layout without a
    # transpose pair.  The wrapper also applies optional q/k L2 normalization
    # and writes core_attn_out in place.
    o, final_state = chunk_rule(
        q=q,
        k=k,
        v=v,
        beta=beta,
        g=g,
        BT=64,
        initial_state=state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        head_first=False,
        scale=float(scale),
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        core_attn_out=core_attn_out,
        **chunk_kwargs,
    )
    if final_state is not None:
        # [N, H, K, V] -> [N, H, V, K] so the caller stores the FLA layout.
        final_state = final_state.transpose(-1, -2).contiguous()
    return o, final_state


def patch_gdn_prefill_evas() -> None:
    """Swap the model's FLA chunk entry for the EVAS chain adapter."""
    if _PATCHED:
        return
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn
    from vllm.third_party.flash_linear_attention.ops.chunk import (
        chunk_gated_delta_rule as fla_entry,
    )

    if gdn.fla_chunk_gated_delta_rule is _evas_chunk_gated_delta_rule:
        globals()["_PATCHED"] = True
        return
    if gdn.fla_chunk_gated_delta_rule is not fla_entry:
        raise RuntimeError(
            "qwen_gdn_linear_attn.fla_chunk_gated_delta_rule already rebound"
        )
    record_binding(gdn, "fla_chunk_gated_delta_rule")
    gdn.fla_chunk_gated_delta_rule = _evas_chunk_gated_delta_rule

    # Ensure mixed prefill+decode tail slices (conv_output_prefill, a_prefill,
    # b_prefill with non-zero storage_offset) are dense zero-offset before
    # launching upstream's Triton fused_post_conv_prep kernel on LPU.
    try:
        from vllm.third_party.flash_linear_attention.ops import (
            fused_gdn_prefill_post_conv as post_conv_mod,
        )
    except ImportError:
        post_conv_mod = None
    if post_conv_mod is not None:
        orig_prep = getattr(post_conv_mod, "fused_post_conv_prep", None)
        if orig_prep is not None and not is_patched(orig_prep, "_evas_dense_guard"):

            @functools.wraps(orig_prep)
            def _evas_fused_post_conv_prep(
                conv_output, a, b, A_log, dt_bias, *args, **kwargs
            ):
                if conv_output.device.type == "lpu":
                    conv_output = _dense_zero_offset(conv_output)
                    a = _dense_zero_offset(a)
                    b = _dense_zero_offset(b)
                    A_log = _dense_zero_offset(A_log)
                    dt_bias = _dense_zero_offset(dt_bias)
                return orig_prep(conv_output, a, b, A_log, dt_bias, *args, **kwargs)

            mark_patched(_evas_fused_post_conv_prep, "_evas_dense_guard")
            record_binding(post_conv_mod, "fused_post_conv_prep")
            post_conv_mod.fused_post_conv_prep = _evas_fused_post_conv_prep
            rebind({"fused_post_conv_prep": (orig_prep, _evas_fused_post_conv_prep)})

    globals()["_PATCHED"] = True
