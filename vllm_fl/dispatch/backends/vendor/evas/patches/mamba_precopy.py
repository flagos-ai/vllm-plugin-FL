# Copyright (c) 2026 BAAI. All rights reserved.
"""Torch mamba align pre-copy for LPU.

``precopy_mamba_align_fused_kernel`` resolves its state base addresses and
block-table pointers through int64 scalars (and the state block stride can
exceed 2**31 bytes), which the EVAS compiler rejects.  The per-step work is a
handful of block-sized copies, so it runs through the state tensors and block
tables directly: the same copy specs as the fused kernel's shared body
(``_copy_mamba_state_block``) -- a conv window shifted by the accepted-token
bias, and the temporal state of the accepted block column.

Restore condition: hand ``run_fused_precopy`` back to the kernel once the EVAS
Triton backend lowers its int64 scalar loads, and re-run the contract probe.
"""

from __future__ import annotations

from ._torch_shim import install_shim

_PATCHED = False


def _mamba_spec_for_layer(kv_cache_group, layer_name):
    from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs

    spec = kv_cache_group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = spec.kv_cache_specs[layer_name]
    assert isinstance(spec, MambaSpec)
    return spec


def _build_plan(self, kv_cache_config, forward_context, copy_funcs, block_tables):
    """Collect (block table, [(state, kind, conv_dim_first, width)]) per group."""
    from vllm.model_executor.layers.mamba.mamba_utils import (
        get_conv_copy_spec,
        get_temporal_copy_spec,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import (
        is_conv_state_dim_first as conv_dim_first,
    )

    plan = []
    for group_id, table in zip(self.mamba_group_ids, block_tables):
        group = kv_cache_config.kv_cache_groups[group_id]
        entries = []
        for layer_name in group.layer_names:
            spec = _mamba_spec_for_layer(group, layer_name)
            states = forward_context[layer_name].kv_cache
            funcs = copy_funcs[spec.mamba_type]
            if len(states) < len(funcs):
                raise ValueError(
                    f"{layer_name}: expected at least {len(funcs)} mamba state "
                    f"tensors, got {len(states)}"
                )
            for state, func in zip(states, funcs):
                if func is get_conv_copy_spec:
                    if state.dim() != 3:
                        raise ValueError(
                            f"{layer_name}: expected a 3D conv state, got "
                            f"{tuple(state.shape)}"
                        )
                    width = state.size(2) if conv_dim_first() else state.size(1)
                    entries.append((state, "conv", conv_dim_first(), width))
                elif func is get_temporal_copy_spec:
                    entries.append((state, "temporal", False, 0))
                else:
                    raise ValueError(f"{layer_name}: unexpected copy func {func}")
        plan.append((table, entries))
    return plan


def _init_with_plan(self, kv_cache_config, forward_context, copy_funcs,
                    block_tables, aligned_index_block_tables=None):
    original = self._evas_original_init
    original(
        kv_cache_config,
        forward_context,
        copy_funcs,
        block_tables,
        aligned_index_block_tables,
    )
    self._evas_precopy_plan = _build_plan(
        self, kv_cache_config, forward_context, copy_funcs, block_tables
    )
    # Upstream keeps only raw pointers to the aligned index tables; the LPU
    # replacement needs the tensors themselves, so retain the same list the
    # initializer resolved (``None`` means "the block tables").
    self._evas_aligned_index_tables = list(
        aligned_index_block_tables
        if aligned_index_block_tables is not None
        else block_tables
    )


def _compute_aligned_indices_torch(seq_lens, num_reqs, tables, block_size, out):
    """LPU replacement for the aligned-state-index Triton kernel.

    Same schema as ``get_aligned_state_indices_multi_group_kernel``: for each
    request row, copy the state slots starting at the request's first cached
    block (``max((seq_len - 1) // block_size, 0)``) from that group's aligned
    index block table into ``out[group, row, :]``.  The kernel asserts
    ``seq_lens.is_cuda``; this path keeps the arithmetic in torch so LPU
    tensors are accepted.
    """
    import torch

    if num_reqs == 0:
        return out[:, :0]
    if out.ndim != 3:
        raise ValueError(f"aligned_state_indices must be 3D, got {out.ndim}D")
    if num_reqs > out.shape[1]:
        raise ValueError(
            f"num_reqs={num_reqs} exceeds the aligned index capacity {out.shape[1]}"
        )
    if num_reqs > seq_lens.shape[0]:
        raise ValueError(
            f"num_reqs={num_reqs} exceeds the {seq_lens.shape[0]} sequence rows"
        )
    if len(tables) != out.shape[0]:
        raise ValueError(
            f"{len(tables)} aligned tables for {out.shape[0]} mamba groups"
        )
    slots = out.shape[2]
    lens = seq_lens[:num_reqs].to(torch.int64)
    first = torch.clamp((lens - 1) // int(block_size), min=0)
    offsets = torch.arange(slots, device=lens.device, dtype=torch.int64)
    index = first.unsqueeze(1) + offsets.unsqueeze(0)
    for group, table in enumerate(tables):
        rows = table[:num_reqs]
        if rows.dim() != 2:
            raise ValueError(
                f"aligned index table for group {group} must be 2D, got {rows.dim()}D"
            )
        if index.numel() and int(index.max()) >= rows.shape[1]:
            raise ValueError(
                f"aligned index for group {group} reaches slot "
                f"{int(index.max())} but the table has {rows.shape[1]} columns"
            )
        out[group, :num_reqs].copy_(torch.gather(rows, 1, index.to(rows.device)))
    return out[:, :num_reqs]


def _compute_aligned_state_indices(self, seq_lens, num_reqs):
    """Route CUDA tensors to the upstream kernel, LPU tensors to torch."""
    if seq_lens.device.type != "lpu":
        # The saved original is a plain function on the class, so it binds
        # ``self`` the same way the live method did.
        return self._evas_original_compute_aligned(seq_lens, num_reqs)
    tables = getattr(self, "_evas_aligned_index_tables", None)
    if tables is None:
        raise RuntimeError(
            "LPU aligned state indices need the aligned index tables; "
            "initialize_from_forward_context did not run or mamba_cache_mode="
            "'align' is unsupported in this configuration"
        )
    return _compute_aligned_indices_torch(
        seq_lens, int(num_reqs), tables, self.block_size, self.aligned_state_indices
    )


def _copy_entry(state, kind, conv_dim_first, width, src_id, dst_id, bias):
    if kind == "conv":
        if bias >= width:
            return
        if conv_dim_first:
            state[dst_id, :, : width - bias].copy_(
                state[src_id, :, bias:].clone()
            )
        else:
            state[dst_id, : width - bias].copy_(state[src_id, bias:].clone())
    else:
        state[dst_id].copy_(state[src_id])


def _slot_gather(buffer, idx_host, what):
    """Read a per-request-slot buffer at each batch row's slot.

    V2's align preprocess writes ``state_idx``/``src_col``/``token_bias`` at
    ``idx_mapping[batch]`` (request slots), so slicing them by batch position
    reads a different request's values whenever the mapping is not the
    identity.  Skipped batches (-1) read slot 0 and are dropped by the caller's
    ``req >= 0`` filter; an out-of-range slot is a corrupt mapping and must not
    be guessed at.  ``idx_host`` is the single host copy shared by all three
    buffers in one pre-copy call.
    """
    host = buffer.cpu()
    if idx_host.numel():
        lo = int(idx_host.min())
        hi = int(idx_host.max())
        if lo < -1 or hi >= host.numel():
            raise RuntimeError(
                f"mamba pre-copy {what} slot out of range: idx in "
                f"[{lo}, {hi}] but the buffer has {host.numel()} slots"
            )
    return host.index_select(0, idx_host.clamp_min(0)).tolist()


def run_fused_precopy(self, num_reqs, state_idx_gpu, src_col_gpu,
                      token_bias_gpu, idx_mapping):
    """Copy each request's previous running block into its new block.

    The three column/bias buffers are per-request-slot: read them at
    ``idx_mapping[batch]``, not at the batch position.  ``idx_mapping is None``
    is the V1 contract, where the staged arrays are already in batch order.
    """
    if num_reqs == 0 or not self.is_initialized:
        return
    plan = getattr(self, "_evas_precopy_plan", None)
    if plan is None:
        raise RuntimeError(
            "mamba pre-copy plan missing: initialize_from_forward_context "
            "did not run before run_fused_precopy"
        )
    if idx_mapping is not None:
        import torch

        idx_host = idx_mapping[:num_reqs].to(dtype=torch.long).cpu()
        reqs = idx_host.tolist()
        srcs = _slot_gather(src_col_gpu, idx_host, "src_col")
        dsts = _slot_gather(state_idx_gpu, idx_host, "state_idx")
        biases = _slot_gather(token_bias_gpu, idx_host, "token_bias")
    else:
        reqs = list(range(num_reqs))
        srcs = src_col_gpu[:num_reqs].cpu().tolist()
        dsts = state_idx_gpu[:num_reqs].cpu().tolist()
        biases = token_bias_gpu[:num_reqs].cpu().tolist()
    todo = [
        (req, src, dst, bias)
        for req, src, dst, bias in zip(reqs, srcs, dsts, biases)
        if req >= 0 and src >= 0 and src != dst
    ]
    if not todo:
        return
    for table, entries in plan:
        rows = {req: table[req].cpu().tolist() for req, *_ in todo}
        for req, src_col, dst_col, bias in todo:
            row = rows[req]
            dst_id = row[dst_col]
            for state, kind, conv_first, width in entries:
                src_id = row[src_col + bias] if kind == "temporal" else row[src_col]
                _copy_entry(state, kind, conv_first, width, src_id, dst_id, bias)


def patch_mamba_precopy() -> None:
    """Replace the align pre-copy kernel with the torch contract."""
    if _PATCHED:
        return
    from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext

    if MambaSpecDecodeGPUContext.run_fused_precopy is run_fused_precopy:
        globals()["_PATCHED"] = True
        return
    bindings = [
        (
            MambaSpecDecodeGPUContext,
            "_evas_original_init",
            MambaSpecDecodeGPUContext.initialize_from_forward_context,
        ),
        (
            MambaSpecDecodeGPUContext,
            "initialize_from_forward_context",
            _init_with_plan,
        ),
        (MambaSpecDecodeGPUContext, "run_fused_precopy", run_fused_precopy),
    ]
    original_aligned = getattr(
        MambaSpecDecodeGPUContext, "compute_aligned_state_indices", None
    )
    if original_aligned is not None and (
        original_aligned is not _compute_aligned_state_indices
    ):
        bindings.extend(
            [
                (
                    MambaSpecDecodeGPUContext,
                    "_evas_original_compute_aligned",
                    original_aligned,
                ),
                (
                    MambaSpecDecodeGPUContext,
                    "compute_aligned_state_indices",
                    _compute_aligned_state_indices,
                ),
            ]
        )
    install_shim(globals(), bindings=bindings)
