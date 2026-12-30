# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
# FP8 page layout and dot products adapted from vllm_fl/patches/fixed_paged_mqa.py.
"""GLM-5.2 TP16 Decode only. Import after initializing FlagGems."""

import functools
import importlib
import inspect
import json
import os
import types

import torch
import triton
import triton.language as tl

_HIER = "vllm_fl.dispatch.backends.vendor.metax.patches.pynccl_wrapper"
_IDX = "vllm.v1.attention.backends.mla.indexer"
_SPARSE = "vllm.model_executor.layers.sparse_attn_indexer"
_INSTALLED = None
_PAGE = 64
_SPLIT = 4 * _PAGE


def _check(condition, message):
    if not condition:
        raise RuntimeError("GLM52 decode takeover: " + message)


class _LocalTorch:
    """Only a cloned function sees this proxy. No mutation of torch or its dispatcher."""

    def __init__(self, **overrides):
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(torch, name)


def _clone(fn, **bindings):
    local = dict(fn.__globals__, **bindings)
    replica = types.FunctionType(
        fn.__code__, local, fn.__name__, fn.__defaults__, fn.__closure__
    )
    replica.__kwdefaults__ = fn.__kwdefaults__
    return functools.update_wrapper(replica, fn)


def _pointwise():
    from flag_gems.ops.add import add_func
    from flag_gems.ops.sub import sub_func

    def pair_add(lhs, rhs, *, out):
        # received[0:2] is a distinct cross-node gather workspace.
        _check(
            lhs.shape == rhs.shape == out.shape
            and lhs.dtype == rhs.dtype == out.dtype == torch.bfloat16,
            "unexpected hierarchical sum buffers",
        )
        add_func(lhs, rhs, 1, out0=out)
        return out

    def lens_diff(values, *args, **kwargs):
        # Keep CPU-only preprocessing and all non-out diff variants intact.
        out = kwargs.get("out")
        if out is None or values.device.type == "cpu":
            return torch.diff(values, *args, **kwargs)
        _check(
            not args
            and set(kwargs) == {"out"}
            and values.ndim == out.ndim == 1
            and values.numel() == out.numel() + 1
            and values.dtype == out.dtype == torch.int32,
            "unexpected decode query_start_loc",
        )
        if out.numel():
            sub_func(values[1:], values[:-1], 1, out0=out)
        return out

    return pair_add, lens_diff


class _Schedule:
    """A stable allocation shared by builder and Graph replay for this metadata instance."""

    def __init__(self, device, rows, max_len):
        from flag_gems.ops.add import add
        from flag_gems.ops.clamp import clamp
        from flag_gems.ops.cumsum import cumsum_out
        from flag_gems.ops.div import floor_divide
        from flag_gems.ops.searchsorted import searchsorted_out

        self._add, self._clamp, self._floor = add, clamp, floor_divide
        self._cumsum, self._search = cumsum_out, searchsorted_out
        self.splits_per_row = (max_len + _SPLIT - 1) // _SPLIT
        self.capacity = rows
        slots = rows * self.splits_per_row
        self.ids = torch.arange(slots, dtype=torch.int32, device=device)
        # A constant owner offset even when the captured and active batches differ.
        # Layout: [live split count, prefix[capacity], owners[capacity * splits_per_row]].
        self.buffer = torch.empty(1 + rows + slots, dtype=torch.int32, device=device)

    def update(self, seq_lens):
        x = seq_lens[:, -1] if seq_lens.ndim == 2 else seq_lens
        b = x.numel()
        _check(0 < b <= self.capacity and x.ndim == 1, "bad schedule dimensions")
        n = b * self.splits_per_row
        prefix = self.buffer[1 : 1 + b]
        owners = self.buffer[1 + self.capacity : 1 + self.capacity + n]
        lengths = self._clamp(x.to(torch.int64), 0)
        counts = self._floor(self._add(lengths, _SPLIT - 1), _SPLIT).to(torch.int32)
        self._cumsum(counts, dim=0, dtype=torch.int32, out=prefix)
        self._search(prefix, self.ids[:n], right=True, out_int32=True, out=owners)
        # Publish the valid limit after updating both arrays. No .item() or host sync.
        self.buffer[:1].copy_(prefix[-1:])
        return self.buffer


@triton.jit
def glm52_scheduled_fp8_mqa_kernel(
    q_ptr,
    kv_ptr,
    weights_ptr,
    logits_ptr,
    block_tables_ptr,
    context_lens_ptr,
    schedule_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kvblk,
    stride_kvbyte,
    stride_wrow,
    stride_wh,
    stride_btb,
    stride_bts,
    stride_ctx,
    max_model_len,
    B: tl.constexpr,
    CAP: tl.constexpr,
    PAGE: tl.constexpr,
    SPLIT: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # Fixed grid for graph capture, compact live work at the beginning of the grid.
    pid = tl.program_id(0)
    split = pid // (SPLIT // BLOCK_KV)
    live = tl.load(schedule_ptr)
    if split >= live:
        return
    row = tl.load(schedule_ptr + 1 + CAP + split)
    if row >= B:
        return
    prev = tl.load(schedule_ptr + row, mask=row > 0, other=0)
    kv_start = (split - prev) * SPLIT + (pid % (SPLIT // BLOCK_KV)) * BLOCK_KV
    length = tl.load(context_lens_ptr + row * stride_ctx)
    if kv_start >= length:
        return

    pos = kv_start + tl.arange(0, BLOCK_KV)
    valid = (pos < length) & (pos < max_model_len)
    pages = tl.load(
        block_tables_ptr + row * stride_btb + (pos // PAGE) * stride_bts,
        mask=valid,
        other=0,
    )
    # Per page: 64 contiguous FP8 rows, followed by the 64 FP32 scales.
    intra = pos % PAGE
    kv_base = pages * stride_kvblk + intra * 128
    scale_addr = pages * stride_kvblk + PAGE * 128 + intra * 4
    scale_ptr = (kv_ptr + scale_addr).to(tl.pointer_type(tl.uint32, 1), bitcast=True)
    scales = tl.load(scale_ptr, mask=valid, other=0).to(tl.float32, bitcast=True)
    accum = tl.zeros([BLOCK_KV], dtype=tl.float32)
    for first in tl.static_range(0, 32, BLOCK_H):
        h = first + tl.arange(0, BLOCK_H)
        weights = tl.load(weights_ptr + row * stride_wrow + h * stride_wh)
        partial = tl.zeros((BLOCK_KV, BLOCK_H), dtype=tl.float32)
        for base in tl.static_range(0, 128, BLOCK_D):
            d = base + tl.arange(0, BLOCK_D)
            kptr = kv_ptr + kv_base[:, None] + d[None, :] * stride_kvbyte
            raw = tl.load(kptr, mask=valid[:, None], other=0)
            k = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            qptr = (
                q_ptr
                + row * stride_qb
                + h[:, None] * stride_qh
                + d[None, :] * stride_qd
            )
            q = tl.load(qptr).to(tl.float32)
            partial = tl.dot(k, tl.trans(q), acc=partial, out_dtype=tl.float32)
        partial = tl.maximum(partial * scales[:, None], 0.0)
        accum += tl.sum(partial * weights[None, :], axis=1)
    tl.store(logits_ptr + row * max_model_len + pos, accum, mask=valid)


def _logits(q, kv, weights, lengths, block_tables, schedule, max_model_len):
    from flag_gems.ops.fill import fill_scalar_

    b = q.size(0)
    slots = (max_model_len + _SPLIT - 1) // _SPLIT
    cap = (schedule.numel() - 1) // (1 + slots)
    if not (
        tuple(q.shape[1:]) == (1, 32, 128)
        and tuple(kv.shape[1:]) == (_PAGE, 1, 132)
        and kv.dtype == torch.uint8
        and kv.stride(-1) == 1
        and tuple(weights.shape) == (b, 32)
        and lengths.numel() == b
        and block_tables.size(0) >= b
        and block_tables.size(1) * _PAGE >= max_model_len
        and cap >= b
        and tuple(schedule.shape) == (1 + cap * (1 + slots),)
        and schedule.dtype == torch.int32
        and schedule.is_contiguous()
    ):
        tensors = dict(
            q=q,
            kv=kv,
            weights=weights,
            lengths=lengths,
            block_tables=block_tables,
            schedule=schedule,
        )
        stats = {
            k: (tuple(t.shape), tuple(t.stride()), str(t.dtype), str(t.device))
            for k, t in tensors.items()
        }
        raise RuntimeError(
            f"incompatible sparse FP8 cache or schedule {stats} "
            f"b={b}, cap={cap}, slots={slots}, max_model_len={max_model_len}"
        )
    out = torch.empty((b, max_model_len), dtype=torch.float32, device=q.device)
    # This covers wholly inactive rows, partial final pages and unused output columns.
    fill_scalar_(out, float("-inf"))
    # The selected TP16 profile used KV=128, D=64x2, H=16 for B=1/14/32.
    glm52_scheduled_fp8_mqa_kernel[(b * slots * (_SPLIT // 128),)](
        q,
        kv,
        weights,
        out,
        block_tables,
        lengths,
        schedule,
        q.stride(0),
        q.stride(2),
        q.stride(3),
        kv.stride(0),
        kv.stride(-1),
        weights.stride(0),
        weights.stride(1),
        block_tables.stride(0),
        block_tables.stride(1),
        lengths.stride(0),
        max_model_len,
        B=b,
        CAP=cap,
        PAGE=_PAGE,
        SPLIT=_SPLIT,
        BLOCK_KV=128,
        BLOCK_D=64,
        BLOCK_H=16,
    )
    return out


def _paged(
    q,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    schedule_metadata,
    max_model_len,
    clean_logits=False,
):
    # GLM-5.2 TP16 supplies (FP8 Q, optional scales), matching glm_moe_dsa_v024.
    return _logits(
        q[0],
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
    )


def install(schedule=True):
    """Call once on each Decode worker after load_model, before cache setup or Graph capture."""
    global _INSTALLED
    if _INSTALLED is not None:
        _check(schedule == _INSTALLED, "cannot change schedule after installation")
        return
    hier = importlib.import_module(_HIER)
    idx = importlib.import_module(_IDX)
    cls = idx.DeepseekV32IndexerMetadataBuilder
    old_build = cls.build
    sparse = importlib.import_module(_SPARSE)
    _check(
        "torch.add(received[0], received[1], out=shard)"
        in inspect.getsource(hier._hier_sum),
        "unknown hierarchical reduction implementation",
    )
    src = inspect.getsource(old_build)
    _check(
        "torch.diff(" in src and "out=self.decode_lens_buffer[:num_decodes]" in src,
        "unknown indexer builder",
    )
    add, diff = _pointwise()
    new_hier = _clone(hier._hier_sum, torch=_LocalTorch(add=add))
    bindings = {"torch": _LocalTorch(diff=diff)}
    if schedule:
        _check(
            "get_paged_mqa_logits_metadata(" in src
            and src.count("has_deep_gemm()") == 1,
            "unknown metadata generation path",
        )
        _check(
            "fp8_paged_mqa_logits("
            in inspect.getsource(sparse.fp8_fp4_paged_mqa_logits),
            "expected GLM-5.2 plugin FP8 attention",
        )
        bindings["has_deep_gemm"] = lambda: False
    local_build = _clone(old_build, **bindings)

    @functools.wraps(old_build)
    def build(self, *args, **kwargs):
        meta = local_build(self, *args, **kwargs)
        if schedule and meta.decode is not None:
            _check(
                self.num_speculative_tokens == 0
                and self.kv_cache_spec.storage_block_size == _PAGE,
                "expected non-MTP and 64-token pages",
            )
            work = getattr(self, "_glm52_gems_schedule", None)
            if work is None:
                work = self._glm52_gems_schedule = _Schedule(
                    self.device,
                    self.decode_lens_buffer.numel(),
                    self.vllm_config.model_config.max_model_len,
                )
            meta.decode.schedule_metadata = work.update(meta.decode.seq_lens)
        return meta

    hier._hier_sum = new_hier
    cls.build = build
    if schedule:
        sparse.fp8_fp4_paged_mqa_logits = _paged
    _INSTALLED = schedule
    print(
        f"GLM52_GPU_TAKEOVER pid={os.getpid()} pair_add=Gems diff_out=Gems schedule={schedule}",
        flush=True,
    )


def selftest(device="cuda", schedule=True, graph=True):
    """Run separately from the measured workload in the same deployment image."""
    add, diff = _pointwise()
    cpu = torch.Generator(device="cpu").manual_seed(111)
    for n in (14, 32):
        source = torch.randn((2, n * 6144 // 8), generator=cpu).to(torch.bfloat16)
        pair = source.to(device)
        out = torch.empty_like(pair[0])
        add(pair[0], pair[1], out=out)
        assert torch.equal(out.cpu(), source[0] + source[1]), "pair_add"
    lens = torch.tensor([0, 1, 2, 3, 3, 3], dtype=torch.int32)
    out = torch.empty(5, device=device, dtype=torch.int32)
    diff(lens.to(device), out=out)
    assert torch.equal(out.cpu(), torch.diff(lens)), "decode lens"
    if not schedule:
        return {"pair_add": True, "diff": True}
    # The reference uses the untouched installed plugin, including its cache-byte layout.
    old = importlib.import_module(
        "vllm_fl.patches.fixed_paged_mqa"
    ).fp8_paged_mqa_logits
    work = _Schedule(device, 32, 577)
    q = (
        torch.randint(-2, 3, (32, 1, 32, 128), generator=cpu)
        .float()
        .to(torch.float8_e4m3fn)
    )
    k = (
        torch.randint(-2, 3, (10, 64, 128), generator=cpu)
        .float()
        .to(torch.float8_e4m3fn)
    )
    scales = torch.randint(1, 5, (10, 64), generator=cpu).float() * 0.25
    packed = torch.cat(
        (k.view(torch.uint8).flatten(1), scales.view(torch.uint8)), dim=1
    )
    # Transfer byte rows before exposing the 4D cache view. On MetaX a 4D
    # host-to-device conversion may select channels-last physical storage.
    kv = packed.to(device).contiguous().view(10, 64, 1, 132)
    weights = torch.randint(-4, 5, (32, 32), generator=cpu).float().to(device) * 0.25
    tables = (
        torch.stack([torch.randperm(10, generator=cpu) for _ in range(32)])
        .int()
        .to(device)
    )
    q = q.view(32, -1).to(device).view(32, 1, 32, 128)
    cases = [577, 0, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 0]
    for b in (1, 14, 32):
        cx = torch.tensor((cases * 2)[:b], dtype=torch.int32, device=device).view(-1, 1)

        def run(b=b, cx=cx):
            return _logits(q[:b], kv, weights[:b], cx, tables[:b], work.buffer, 577)

        def verify(out, phase, b=b, cx=cx):
            expected = old(q[:b], kv, weights[:b], cx, tables[:b], 577)
            result = out.cpu()
            reference = expected.cpu()
            if not torch.equal(result, reference):
                unequal = (result != reference).nonzero()
                a, j = unequal[0].tolist()
                raise AssertionError(
                    f"logits mismatch {phase} B={b}, total={len(unequal)}, first=({a},{j}), "
                    f"actual={result[a, j]}, expected={reference[a, j]}, "
                    f"lens={cx.flatten().cpu().tolist()}, metadata={work.buffer.cpu().tolist()}"
                )
            invalid = torch.arange(577)[None, :] >= cx.cpu()
            assert torch.isneginf(result[invalid]).all(), "invalid tail must be -inf"

        # The vLLM builder updates persistent metadata before replay, outside the model graph.
        work.update(cx)
        verify(run(), "eager")
        if graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                out = run()
            for values in ([577] * b, [0] * b, (cases[1:] + cases[:1]) * 2):
                cx.copy_(
                    torch.tensor(values[:b], dtype=torch.int32, device=device).view(
                        -1, 1
                    )
                )
                work.update(cx)
                g.replay()
                verify(out, "graph")
    return {
        "pair_add": True,
        "diff": True,
        "schedule": [1, 14, 32],
        "logits": "exact",
        "graph": graph,
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--no-schedule", action="store_true")
    p.add_argument("--no-graph", action="store_true")
    args = p.parse_args()
    with torch.inference_mode():
        print(
            json.dumps(selftest(schedule=not args.no_schedule, graph=not args.no_graph))
        )
