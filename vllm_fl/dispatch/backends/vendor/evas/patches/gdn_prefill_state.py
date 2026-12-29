# Copyright (c) 2026 BAAI. All rights reserved.
"""Zero GDN prefill initial states without an empty bool-mask assignment.

Upstream vLLM 0.32 ``QwenGatedDeltaNetAttention._forward_core`` prepares the
prefill recurrent state with

    initial_state = ssm_state[prefill_state_indices]
    initial_state[~prefill_has_initial_state, ...] = 0

When every sequence in the prefill batch already carries an initial state (the
second and later prefill chunks of one request), the complement is an empty
bool mask.  EVAS ``index_put`` does not treat an empty selection as a no-op: it
writes element 0 of the indexed axis, which zeroes the gathered state of the
first sequence.  Chunked prefill then runs its remaining tokens from a zero
recurrence state and diverges from the single-chunk result
(``deploy_logs/t20261210-16/result.md``).

The statement is replaced by ``_evas_zero_initial_state_rows``, which walks the
request axis with row views: rows that keep their state are never written
(bitwise retention, NaN/Inf/-0 included) and rows without an initial state are
filled with +0 by ``zero_`` (no multiplication; dtype, layout and storage of
the gathered tensor are unchanged).  Only this one statement differs from the
upstream method; the rest of ``_forward_core`` is re-bound verbatim from
``inspect.getsource`` and the rewrite fails loudly if the statement is not
found exactly once.

Restore condition: drop this patch once EVAS ``index_put`` treats an empty
selection as a no-op, and re-run the masked-zeroing contract probe plus the
chunked-prefill A/B in ``deploy_logs/t20261210-19``.
"""

from __future__ import annotations

import inspect
import logging
import textwrap

from ._patch_utils import is_patched, mark_patched, record_binding

logger = logging.getLogger(__name__)

_PATCHED = False

_ZERO_STATEMENT = "initial_state[~prefill_has_initial_state, ...] = 0"
_ZERO_CALL = "_evas_zero_initial_state_rows(initial_state, prefill_has_initial_state)"
_GATHER_STATEMENT = "initial_state = ssm_state[prefill_state_indices]"
_GATHER_CALL = "initial_state = _evas_gather_ssm_rows(ssm_state, prefill_state_indices)"
_SCATTER_STATEMENT = (
    "ssm_state[prefill_state_indices] = last_recurrent_state.to(ssm_state.dtype)"
)
_SCATTER_CALL = (
    "_evas_scatter_ssm_rows(ssm_state, prefill_state_indices, last_recurrent_state)"
)


def _slot_list(indices) -> list[int]:
    if hasattr(indices, "detach"):
        return [int(v) for v in indices.detach().reshape(-1).cpu().tolist()]
    return [int(v) for v in indices]


def _evas_gather_ssm_rows(ssm_state, prefill_state_indices):
    """Gather prefill initial-state rows via row-wise ``copy_``.

    Avoids ``torch_lpu`` fancy-indexing corruption on single-die / padded-stride
    state views (``die_affinity=1`` or shared hybrid slot buffers).
    """
    import torch

    slots = _slot_list(prefill_state_indices)
    out = torch.empty(
        (len(slots), *ssm_state.shape[1:]),
        dtype=ssm_state.dtype,
        device=ssm_state.device,
    )
    pool = int(ssm_state.shape[0])
    for i, slot in enumerate(slots):
        if 0 <= slot < pool:
            out[i].copy_(ssm_state[slot])
        else:
            out[i].zero_()
    return out


def _evas_scatter_ssm_rows(
    ssm_state, prefill_state_indices, last_recurrent_state
) -> None:
    """Scatter prefill final states back to the state pool via row-wise ``copy_``.

    Deliberate divergence from upstream ``ssm_state[prefill_state_indices] =
    ...``: index ``0`` is ``BlockPool``'s ``null_block`` (``block_id=0``
    placeholder, never allocated to a request — ``block_pool.py`` pops it
    first from the free queue) and ``-1`` is padding, so both are skipped
    instead of having request state written into rows that other paths may
    read as "no state". In-range real slots (``0 < slot < pool``) stay at
    parity with upstream. Pinned by
    ``test_evas_gdn_prefill_state_gather_and_scatter`` (slot 0 and -1 must
    stay untouched, slot 3 updated).
    """
    slots = _slot_list(prefill_state_indices)
    src = (
        last_recurrent_state
        if last_recurrent_state.dtype == ssm_state.dtype
        else last_recurrent_state.to(ssm_state.dtype)
    )
    pool = int(ssm_state.shape[0])
    for i, slot in enumerate(slots):
        if 0 < slot < pool:
            ssm_state[slot].copy_(src[i])


def _evas_zero_initial_state_rows(initial_state, keep_mask) -> None:
    """Clear rows whose request has no initial state, in place.

    ``keep_mask[i]`` true keeps row ``i`` byte for byte (NaN/Inf/-0 included);
    false fills the whole row with +0.  Row views only: no tensor-valued index
    and no multiply, so the mask complement being empty is a no-op instead of
    the EVAS element-0 write, and the rows share the gathered tensor's storage.
    """
    rows = int(initial_state.shape[0])
    if hasattr(keep_mask, "detach"):
        flags = keep_mask.detach().reshape(-1).cpu().tolist()
    else:
        flags = list(keep_mask)
    for i in range(min(rows, len(flags))):
        if not flags[i]:
            initial_state[i].zero_()


def _rewrite_forward_core(source: str) -> str:
    """Replace the upstream zeroing and state gather/scatter with row-wise helpers."""
    for statement in (_ZERO_STATEMENT, _GATHER_STATEMENT, _SCATTER_STATEMENT):
        count = source.count(statement)
        if count != 1:
            raise RuntimeError(
                "unexpected vLLM GDN prefill initial-state rewrite anchor: "
                f"expected exactly one {statement!r} site, found {count}"
            )
    patched = source.replace(_ZERO_STATEMENT, _ZERO_CALL)
    patched = patched.replace(_GATHER_STATEMENT, _GATHER_CALL)
    patched = patched.replace(_SCATTER_STATEMENT, _SCATTER_CALL)
    return patched


def patch_gdn_prefill_state() -> None:
    """Rebind ``QwenGatedDeltaNetAttention._forward_core`` with the rewrite."""
    if _PATCHED:
        return
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn

    cls = gdn.QwenGatedDeltaNetAttention
    if is_patched(cls._forward_core, "_evas_zero_rows"):
        globals()["_PATCHED"] = True
        return
    source = textwrap.dedent(inspect.getsource(cls._forward_core))
    patched = _rewrite_forward_core(source)
    # Exec against the live module globals so later rebinds (e.g. the FLA
    # chunk entry) stay visible to the restored method.
    namespace = vars(gdn)
    for name, helper in (
        ("_evas_zero_initial_state_rows", _evas_zero_initial_state_rows),
        ("_evas_gather_ssm_rows", _evas_gather_ssm_rows),
        ("_evas_scatter_ssm_rows", _evas_scatter_ssm_rows),
    ):
        record_binding(gdn, name)
        namespace[name] = helper
    exec(compile(patched, "<evas-gdn-forward-core>", "exec"), namespace)
    forward_core = namespace.pop("_forward_core")
    mark_patched(forward_core, "_evas_zero_rows")
    record_binding(cls, "_forward_core")
    cls._forward_core = forward_core
    globals()["_PATCHED"] = True
    logger.info(
        "EVAS GDN prefill state gather/zero/scatter uses row-wise copy_/zero_ "
        "(avoids LPU index_put bugs on empty masks and padded single-die views)"
    )
