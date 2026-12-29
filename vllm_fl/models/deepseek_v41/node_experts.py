# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Node-local execution of the V4.1 routed experts in two TP8 domains."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch import nn

from vllm.distributed import get_ep_group, get_tp_group
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)

from vllm_fl.dispatch import resolve_op

LOCAL_DECODE_ROWS = (32, 40, 48, 56, 64)
_capture = ContextVar("v41_local_decode", default=None)
_TENSORS = (
    "w13_weight_packed",
    "w2_weight_packed",
    "w13_weight_scale",
    "w2_weight_scale",
)


@contextmanager
def local_decode_capture():
    """Track the layers reached by each native target graph capture."""
    coverage = {}
    token = _capture.set(coverage)
    try:
        yield coverage
    finally:
        _capture.reset(token)


def use_local_decode(runner, rows):
    return (
        _capture.get() is not None
        and rows in LOCAL_DECODE_ROWS
        and getattr(runner.routed_experts, "node_experts", None) is not None
    )


def _validate_pairing(pairing):
    if (
        not isinstance(pairing, list)
        or any(type(i) is not int for i in pairing)
        or sorted(pairing) != list(range(8))
    ):
        raise ValueError("expert pairing must be a permutation of TP ranks 0..7")


def _placement(pairing, rank):
    """Return the two original EP groups and the decode peer within TP."""
    _validate_pairing(pairing)
    if not 0 <= rank < 16:
        raise ValueError("expected an EP16 rank")
    idx = rank % 8
    inverse = pairing.index(idx)
    if rank < 8:
        return rank, 8 + pairing[idx], inverse
    return inverse, rank, pairing[idx]


def _decode_map(a, b):
    # The first bank always represents node 0, including on node 1.
    lookup = [-1] * 384
    for offset, group in enumerate((a, b)):
        lookup[group * 24 : (group + 1) * 24] = range(24 * offset, 24 * (offset + 1))
    return lookup


@triton.jit
def _compact_owner_routes(ids, local_ids, histogram, A, B, N, BLOCK: tl.constexpr):
    # The router has already chosen the experts. Only remap IDs and count
    # local routes, without changing router weights or touching activations.
    tile = tl.program_id(0)
    item = tile * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(ids + item, item < N, other=-1)
    group = val // 24
    mapped = tl.where(
        (val >= 0) & (group == A),
        val % 24,
        tl.where((val >= 0) & (group == B), 24 + val % 24, -1),
    )
    tl.store(local_ids + item, mapped, item < N)
    hist = tl.histogram(tl.where(mapped >= 0, mapped, 63).to(tl.int32), 64)
    tl.store(histogram + tile * 64 + tl.arange(0, 64), hist)


def _local_routes(ids, a, b):
    n = ids.numel()
    tiles = triton.cdiv(n, 512)
    local = torch.empty_like(ids)
    scratch = torch.empty((tiles, 64), device=ids.device, dtype=torch.int32)
    _compact_owner_routes[(tiles,)](ids, local, scratch, a, b, n, 512)
    # Grouped GEMM requires host counts. Decode uses the prebuilt map instead.
    counts = scratch[:, :48].sum(0, dtype=torch.int32).cpu().tolist()
    if sum(counts) > n:
        raise ValueError("local expert counts exceed available route slots")
    return local, counts


def _exchange_shard(group, peer, src, dest):
    # Transfer the processed bytes in bounded host chunks. FP32 channel
    # scales and packed INT4 values must follow exactly the same permutation.
    for start in range(0, 24, 4):
        buf = src[start : start + 4].detach().view(torch.uint8).cpu().contiguous()
        recv = torch.empty_like(buf)
        pending = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, buf, peer, group),
                dist.P2POp(dist.irecv, recv, peer, group),
            ]
        )
        for work in pending:
            work.wait()
        dest[start : start + 4].view(torch.uint8).copy_(recv)


class Mirror(nn.Module):
    """Own one native and one peer shard for each routed weight and scale."""

    def __init__(self, pairing, layer_index, ep_rank):
        super().__init__()
        self.layer_index = layer_index
        self.a, self.b, self.decode_source = _placement(pairing, ep_rank)
        self.first_node = ep_rank < 8
        self.identical_owners = pairing == list(range(8))
        self._warm = set()
        self.quantize = resolve_op("scaled_int8_quant")
        self.grouped = resolve_op("fused_experts_w4a8_grouped")
        self.dense = resolve_op("w4a8_moe_experts")
        self.register_buffer("decode_map", None, persistent=False)
        for name in _TENSORS:
            self.register_buffer("full_" + name, None, persistent=False)

    def bind_processed(self, layer):
        """Build both halves once, after scale transpose and before graph capture."""
        if self.decode_map is not None:
            return
        ep = get_ep_group()
        peer = ep.ranks[self.b if self.first_node else self.a]
        local_start = 0 if self.first_node else 24
        remote_start = 24 - local_start
        for name in _TENSORS:
            param = getattr(layer, name)
            if param.shape[0] != 24 or not param.is_contiguous():
                raise ValueError("expected contiguous processed 24-expert parameters")
        torch.cuda.synchronize()
        ep.barrier()
        for name in _TENSORS:
            param = getattr(layer, name)
            full = param.new_empty((48, *param.shape[1:]))
            native = full.narrow(0, local_start, 24)
            native.copy_(param.data)
            param.data = native
            setattr(self, "full_" + name, full)
            _exchange_shard(
                ep.cpu_group, peer, native, full.narrow(0, remote_start, 24)
            )
        self.decode_map = torch.tensor(
            _decode_map(self.a, self.b),
            dtype=torch.int32,
            device=layer.w13_weight_packed.device,
        )
        torch.cuda.synchronize()
        ep.barrier()

    def _ready(self, tp, stage, rows):
        # First use can synchronously load a device image. Only warmed full
        # batches use the producer and collective on the same ordered stream.
        if rows == 8192 and stage in self._warm:
            return
        torch.cuda.current_stream().synchronize()
        tp.barrier()
        if rows == 8192:
            self._warm.add(stage)

    def _gather(self, tp, q, scale, ids, weights):
        rows = 8 * q.shape[0]
        meta = (scale, ids.to(torch.int32), weights)
        packet = torch.cat([x.contiguous().view(torch.uint8).reshape(-1) for x in meta])
        self._ready(tp, "input", rows)
        q = tp.all_gather(q, dim=0)
        received = tp.all_gather(packet, dim=0).view(8, -1)
        fields = []
        offset = 0
        for x in meta:
            width = x.numel() * x.element_size()
            raw = received[:, offset : offset + width].contiguous()
            fields.append(raw.view(x.dtype).view(rows, *x.shape[1:]))
            offset += width
        return (q, *fields)

    def prefill(self, layer, q, scale, ids, weights, shard):
        tp = get_tp_group()
        if shard is not None:
            q, scale, ids, weights = self._gather(tp, q, scale, ids, weights)
        else:
            ids = ids.to(torch.int32).contiguous()
        rows, hidden = q.shape
        if not rows:
            return q.new_empty((0, hidden), dtype=torch.bfloat16)
        local_ids, counts = _local_routes(ids, self.a, self.b)
        partial = self.grouped(
            q,
            self.full_w13_weight_packed,
            self.full_w2_weight_packed,
            weights,
            local_ids,
            self.full_w13_weight_scale,
            self.full_w2_weight_scale,
            counts,
            clamp_limit=layer.swiglu_limit,
            input_scale=scale,
            fp32_output=True,
        )
        capacity = triton.cdiv(rows, 8)
        if rows != capacity * 8:
            padded = partial.new_zeros((capacity * 8, hidden))
            padded[:rows].copy_(partial)
            partial = padded
        self._ready(tp, "output", rows)
        result = partial.new_empty((capacity, hidden))
        tp.device_communicator.pynccl_comm.reduce_scatter(result, partial)
        local = result.to(torch.bfloat16)
        return local if shard is not None else tp.all_gather(local, dim=0)[:rows]

    def decode(self, layer, q, scale, ids, weights):
        # Compute the same two BF16 partials as the ordinary EP graph.
        partials = self.dense(
            q,
            self.full_w13_weight_packed,
            self.full_w2_weight_packed,
            weights,
            ids,
            self.full_w13_weight_scale,
            self.full_w2_weight_scale,
            clamp_limit=layer.swiglu_limit,
            global_num_experts=384,
            expert_map=self.decode_map,
            input_scale=scale,
            return_group_partials=True,
        )
        first, second = partials.unbind(1)
        local, replica = (first, second) if self.first_node else (second, first)
        if not self.identical_owners:
            gathered = get_tp_group().all_gather(replica.contiguous(), dim=0)
            replica = gathered.view(8, *replica.shape)[self.decode_source]
        # The outer MoE runner still performs the shared + routed TP8 sum.
        return local + replica


def attach(model, path):
    """Validate the plan on all EP ranks before any peer-to-peer transfers."""
    ep, tp = get_ep_group(), get_tp_group()
    if (
        ep.world_size != 16
        or tp.world_size != 8
        or tp.rank_in_group != ep.rank_in_group % 8
    ):
        raise ValueError("node-local experts require two contiguous TP8 domains")
    pairs = json.loads(Path(path).read_text())["pairs"]
    if len(pairs) != 40 or len(model.layers) != 40:
        raise ValueError("expected exactly 40 target-layer pairings")
    for pairing in pairs:
        _validate_pairing(pairing)
    plans = [None] * ep.world_size
    dist.all_gather_object(plans, pairs, group=ep.cpu_group)
    if any(plan != pairs for plan in plans):
        raise ValueError("expert pairings differ across EP ranks")
    for i, pairing in enumerate(pairs):
        owners = [
            m
            for m in model.layers[i].ffn.modules()
            if hasattr(m, "w13_weight_packed") and hasattr(m, "w2_weight_packed")
        ]
        if len(owners) != 1:
            raise ValueError("expected a single target routed expert owner")
        owner = owners[0]
        start = 24 * ep.rank_in_group
        if owner.global_num_experts != 384 or any(
            owner._map_global_expert_id_to_local_expert_id(start + j) != j
            for j in range(24)
        ):
            raise ValueError(
                "node-local experts require contiguous 24-expert ownership"
            )
        owner.node_experts = Mirror(pairing, i, ep.rank_in_group)


def forward(
    runner, hidden, logits, shared_input, input_ids, overlapping, replica, shard, scope
):
    """Eager local experts already return a TP-reduced result."""
    state = scope.get()
    if state is None or state[0] is not runner:
        raise RuntimeError("invalid node-local forward scope")
    if shard is not None and replica is None:
        raise ValueError("node-local residual shards require a shared expert replica")
    layer = runner.routed_experts
    bank = layer.node_experts
    weights, ids = runner.router.select_experts(
        hidden_states=hidden,
        router_logits=logits,
        topk_indices_dtype=torch.int64,
        input_ids=input_ids,
    )
    if shard is not None and shard.valid_rows < hidden.shape[0]:
        ids[shard.valid_rows :].fill_(-1)
        weights[shard.valid_rows :].zero_()
    q, scale, _ = bank.quantize(hidden, None, None, True)
    if replica is not None:
        shared = replica(hidden, runner._shared_experts._layer.act_fn)
    else:
        runner._maybe_apply_shared_experts(shared_input, SharedExpertsOrder.NO_OVERLAP)
        if overlapping:
            runner._shared_experts.wait()
        shared = (
            runner._shared_experts.output
            if runner._shared_experts is not None
            else None
        )
    routed = bank.prefill(layer, q, scale, ids, weights, shard)
    state[1] = True
    return (shared, routed) if runner.shared_experts is not None else routed


def decode(runner, hidden, logits, shared_input, input_ids, overlapping):
    layer = runner.routed_experts
    bank = layer.node_experts
    if torch.cuda.is_current_stream_capturing():
        _capture.get().setdefault(hidden.shape[0], set()).add(bank.layer_index)
    weights, ids = runner.router.select_experts(
        hidden_states=hidden,
        router_logits=logits,
        topk_indices_dtype=runner._quant_method.topk_indices_dtype,
        input_ids=input_ids,
    )
    q, scale, _ = bank.quantize(hidden, None, None, True)
    runner._maybe_apply_shared_experts(shared_input, SharedExpertsOrder.NO_OVERLAP)
    routed = bank.decode(layer, q, scale, ids, weights)
    if overlapping:
        runner._shared_experts.wait()
    shared = (
        runner._shared_experts.output if runner._shared_experts is not None else None
    )
    return (shared, routed) if runner.shared_experts is not None else routed
