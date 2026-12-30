# SPDX-License-Identifier: Apache-2.0
"""Called only inside a private WorkerFL overlay. Importing this module is CPU-safe."""
import functools
import itertools
import re
import weakref
from .policy64 import Batch, FULL, LIMIT, MBT, PROMPT, decide, layout_reason

MODE = "VF"
_TAG = "_mimo64_checked_v1"
_serial = itertools.count()
_ready = False
_split = {}
_rank = -1
_latest = None


def cpu_batch(cm, m):
    # Never access the seq_lens_cpu property: it may issue a device copy.
    arrays = (getattr(cm, "query_start_loc_cpu", None), getattr(cm, "_seq_lens_cpu", None),
              getattr(cm, "is_prefilling", None))
    for a, ty in zip(arrays, ("torch.int32", "torch.int32", "torch.bool")):
        if (a is None or a.device.type != "cpu" or a.ndim != 1 or str(a.dtype) != ty):
            return None
    if not (type(cm.num_reqs) is int and 1 <= cm.num_reqs <= 64
            and [len(a) for a in arrays] == [cm.num_reqs + 1, cm.num_reqs, cm.num_reqs]):
        return None
    return Batch(*(tuple(a.tolist()) for a in arrays), cm.num_actual_tokens, m.max_query_len, cm.num_reqs)


def inspect_metadata(builder, cm, m, invariant, capture):
    cfg = builder.vllm_config
    model, parallel = cfg.model_config, cfg.parallel_config
    if (model.hf_config.model_type != "mimo_v2" or parallel.tensor_parallel_size != 8
            or parallel.pipeline_parallel_size != 1 or parallel.decode_context_parallel_size != 1
            or model.max_model_len != LIMIT or cfg.scheduler_config.max_num_batched_tokens not in (12288, MBT)
            or builder.block_size != 64 or cfg.cache_config.enable_prefix_caching
            or cfg.speculative_config is not None):
        return None, "model_config"
    if (m.query_start_loc is not cm.query_start_loc or m.seq_lens is not cm.seq_lens
            or m.block_table is not cm.block_table_tensor or m.num_actual_tokens != cm.num_actual_tokens):
        return None, "identity"
    b = cpu_batch(cm, m)
    if b is None:
        return None, "cpu_metadata"
    bt = m.block_table
    why = decide(b, enabled=True, prompt_len=PROMPT, max_model_len=model.max_model_len,
                 mbt=cfg.scheduler_config.max_num_batched_tokens, columns=bt.shape[1],
                 table_stride=bt.stride(0), causal=m.causal, cascade=m.use_cascade,
                 invariant=invariant, capture=capture,
                 mm=bool(getattr(cm, "mm_req_doc_ranges", None)))
    return b, why


def annotate(builder, cm, m, invariant=False, capture=False):
    global _latest
    # Only full-attention group owns this ticket. SWA tables are independent.
    if getattr(builder.kv_cache_spec, "sliding_window", None) is not None:
        from . import slide
        slide.annotate(builder,cm,m,invariant,capture,inspect_metadata)
        return
    _latest = None
    setattr(m.block_table, _TAG, None)
    if m.max_query_len < 8192:
        return
    step = next(_serial)
    try:
        b, why = inspect_metadata(builder, cm, m, invariant, capture)
        ids = [int(x) for name in builder.layer_names
               for x in re.findall(r"(?:^|\.)layers\.(\d+)\.", name)]
        if sorted(ids) != list(FULL):
            why = "layer_group"
        mode = MODE
        if b is not None and b.phase != "decode":
            ticket = dict(mode=mode, batch=b, step=step, reason=why, meta=weakref.ref(m), uses=0)
            # Avoid reference cycles, and reject stale metadata even on buffer reuse.
            setattr(m.block_table, _TAG, ticket)
            _latest = ticket
    except (TypeError, ValueError, AttributeError, IndexError):
        # No launch occurred. Missing metadata leaves the caller on its native path.
        return


def install(rank, bindings):
    global _ready, _split, _rank
    if _ready:
        raise RuntimeError("A different MiMo Worker is already bound")
    try:
        _install(rank, bindings)
    except BaseException:
        bindings.close()
        raise


def _install(rank, bindings):
    global _ready, _split, _rank
    import torch
    from vllm.v1.attention.backends.triton_attn_diffkv import TritonAttentionDiffKVMetadataBuilder as Builder
    from vllm.v1.attention.ops import triton_unified_attention_diffkv as upstream
    from . import dispatch3D
    tile = upstream.kernel_unified_attention_diffkv._kernel
    original_tile = tile._kernel
    dispatch3D.install(upstream, rank)
    current = tile._kernel

    def undo():
        global _ready, _rank, _latest
        if tile._kernel is current:
            tile._kernel = original_tile
        _ready = False
        _rank = -1
        _latest = None
        _split.clear()
        from . import slide
        slide._by_builder.clear()

    bindings.exit.callback(undo)
    _rank = int(rank)
    from .vtguard import VTile
    _split[MODE] = VTile(rank)
    original = Builder.build

    @functools.wraps(original)
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        m = original(self, common_prefix_len, common_attn_metadata, fast_build)
        annotate(self, common_attn_metadata, m, upstream.is_batch_invariant,
                 torch.cuda.is_current_stream_capturing())
        return m

    def restore():
        if Builder.build is build:
            Builder.build = original
    bindings.exit.callback(restore)
    Builder.build = build
    _ready = True



def check(kw, grid, args=(), capture=False):
    if capture or args:
        return None, "capture_or_args"
    try:
        ticket = getattr(kw["block_tables_ptr"], _TAG, None)
        if ticket is None or ticket is not _latest:
            return None, "untagged"
        m = ticket["meta"]()
        if (m is None or kw["seq_lens_ptr"] is not m.seq_lens
                or kw["query_start_len_ptr"] is not m.query_start_loc
                or kw["block_tables_ptr"] is not m.block_table or ticket["uses"] >= len(FULL)):
            return ticket, "expired"
        ticket["uses"] += 1
        if ticket["reason"] != "split":
            return ticket, ticket["reason"]
        return ticket, layout_reason(ticket["batch"], kw, grid)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, RuntimeError):
        return None, "invalid_layout"


def issue(original, grid, args, kw):
    if not _ready:
        return original(*args, **kw)
    import torch
    if torch.cuda.is_current_stream_capturing():
        return original(*args, **kw)
    ticket, why = check(kw, grid, args)
    mode = ticket["mode"] if ticket else "A"
    use = why == "split" and mode in _split
    # Launch failures must surface, never retry a partially written device operation.
    result = _split[mode].forward(grid,kw,ticket) if use else original(*args, **kw)
    return result
