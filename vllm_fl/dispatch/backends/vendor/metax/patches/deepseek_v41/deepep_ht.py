# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Opt-in eager HT dispatch; decode retains the existing native Graph path."""

import gc
import os
import socket
from contextvars import ContextVar
from functools import wraps

import torch
import torch.distributed as dist

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_ep_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)

from vllm_fl.models.deepseek_v41.residual_sp import active_token_shard

logger = init_logger(__name__)
ENABLED = os.environ.get("VLLM_FL_METAX_V41_DEEPEP_HT", "0") == "1"
GROUPED = os.environ.get("VLLM_FL_METAX_V41_DEEPEP_GROUPED", "0") == "1"
_scope = ContextVar("metax_v41_deepep_forward", default=None)
_buffers = {}


def partition(rows, size, rank):
    cap = (rows + size - 1) // size
    start = min(rows, rank * cap)
    return cap, start, min(rows, start + cap)


def eligible(runner):
    if not ENABLED or _scope.get() is None or runner.moe_config.skip_final_all_reduce:
        return False
    ctx = get_forward_context()
    if ctx.cudagraph_runtime_mode != CUDAGraphMode.NONE or ctx.dp_metadata is None:
        return False
    sizes = ctx.dp_metadata.get_chunk_sizes_across_dp_rank()
    return sizes is not None and max(sizes) >= 3072


def _get_buffer(runner, hidden):
    ep = get_ep_group()
    key = (id(ep.cpu_group), hidden)
    if key in _buffers:
        return _buffers[key]
    import deep_ep
    import deep_ep_cpp

    layer = runner.routed_experts
    local_e = layer.w13_weight_packed.shape[0]
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    mapping = layer.expert_map.cpu().tolist() if layer.expert_map is not None else []
    owned = [j for j, v in enumerate(mapping) if v >= 0]
    hcas = os.environ.get("MCCL_IB_HCA", "").lstrip("=").split(",")
    meta = dict(
        host=socket.gethostname(),
        bus=int(props.pci_bus_id),
        uuid=str(props.uuid),
        name=props.name,
        visible=torch.cuda.device_count(),
        device=torch.cuda.current_device(),
        linear=owned
        == list(range(ep.rank_in_group * local_e, (ep.rank_in_group + 1) * local_e))
        and [mapping[j] for j in owned] == list(range(local_e)),
    )
    peers = [None] * ep.world_size
    dist.all_gather_object(peers, meta, group=ep.cpu_group)
    if (
        ep.world_size != 16
        or local_e * ep.world_size != layer.global_num_experts
        or not all(x["linear"] and "C550" in x["name"] for x in peers)
    ):
        raise NotImplementedError(
            "DeepEP HT requires EP16 with linear expert placement"
        )
    nodes = {x["host"] for x in peers}
    if len(nodes) != 2 or any(
        sum(x["host"] == node for x in peers) != 8 for node in nodes
    ):
        raise NotImplementedError("DeepEP HT requires two eight-GPU node domains")
    if any(len({x["host"] for x in peers[j : j + 8]}) != 1 for j in (0, 8)):
        raise NotImplementedError("DeepEP HT requires contiguous node EP rank blocks")
    local_peers = [x for x in peers if x["host"] == meta["host"]]
    if (
        len({x["uuid"] for x in local_peers}) != 8
        or len(hcas) != 4
        or not all(x.startswith("bnxt_re_bond") for x in hcas)
    ):
        raise NotImplementedError(
            "DeepEP HT requires eight distinct GPUs and four explicit bonded HCA entries"
        )
    slot = sorted(x["bus"] for x in local_peers).index(meta["bus"])
    explicit = os.environ.get("VLLM_FL_METAX_V41_DEEPEP_HCA_BY_GPU", "")
    choices = explicit.split(",") if explicit else []
    if choices and (
        len(choices) != len(local_peers)
        or any(choice not in hcas for choice in choices)
    ):
        raise ValueError(
            "DeepEP HCA binding requires one allowed HCA per PCI-bus-ordered GPU"
        )
    # MXSHMEM is initialized once per worker. Keep all MCCL HCAs visible:
    # its multi-rank topology builder requires the complete local NIC domain.
    os.environ["MXSHMEM_HCA_LIST"] = choices[slot] if choices else hcas[slot // 2]
    os.environ["MXSHMEM_IB_GID_INDEX"] = os.environ.get("MCCL_IB_GID_INDEX", "3")
    os.environ["MXSHMEM_BOOTSTRAP_UID_SOCK_IFNAME"] = os.environ.get(
        "MCCL_SOCKET_IFNAME", os.environ.get("GLOO_SOCKET_IFNAME", "inbond1")
    ).lstrip("=")
    os.environ["MXSHMEM_IB_ENABLE_IBGDA"] = "0"
    os.environ["MXSHMEM_IB_DISABLE_DMABUF"] = "1"
    os.environ["MXSHMEM_DISABLE_CUDA_VMM"] = "1"
    os.environ.setdefault("MXSHMEM_SYMMETRIC_SIZE", "1g")
    # Initialize C550's NVL8 topology before the static Config hint methods.
    geometry = deep_ep_cpp.Buffer(ep.rank_in_group, ep.world_size, 0, 0, False)
    torch.cuda.synchronize()
    del geometry
    configs = [
        deep_ep.Buffer.get_dispatch_config(ep.world_size),
        deep_ep.Buffer.get_combine_config(ep.world_size),
    ]
    nvl = max(x.get_nvl_buffer_size_hint(hidden * 2, ep.world_size) for x in configs)
    rdma = max(x.get_rdma_buffer_size_hint(hidden * 2, ep.world_size) for x in configs)
    if rdma <= 0:
        raise RuntimeError("HT topology produced an empty RDMA buffer")
    buffer = deep_ep.Buffer(
        ep.cpu_group,
        num_nvl_bytes=nvl,
        num_rdma_bytes=rdma,
        low_latency_mode=False,
        num_qps_per_rank=10,
    )
    _buffers[key] = buffer
    logger.info(
        "V4.1 DeepEP HT initialized ep_rank=%d device=%d visible=%d hca=%s grouped=%s",
        ep.rank_in_group,
        meta["device"],
        meta["visible"],
        os.environ["MXSHMEM_HCA_LIST"],
        GROUPED,
    )
    return buffer


def forward(
    runner,
    hidden,
    logits,
    shared_input,
    input_ids,
    overlapping,
    *,
    shared_input_is_full=False,
    replica=None,
):
    ep = get_ep_group()
    tp = get_tp_group()
    rows, h = hidden.shape
    token_shard = active_token_shard()
    if token_shard is None:
        cap, start, end = partition(rows, tp.world_size, tp.rank_in_group)
    else:
        if rows != token_shard.capacity:
            raise ValueError("HT residual-SP input is not the existing token shard")
        rows = token_shard.rows
        cap, start, end = token_shard.capacity, 0, token_shard.valid_rows
    if shared_input_is_full and (
        token_shard is None or shared_input is None or shared_input.shape != (rows, h)
    ):
        raise ValueError("HT full shared input requires the existing residual-SP batch")
    buffer = _get_buffer(runner, h)
    local = hidden[start:end].contiguous()
    weights, ids = runner.router.select_experts(
        hidden_states=local,
        router_logits=logits[start:end].contiguous(),
        topk_indices_dtype=torch.int64,
        input_ids=input_ids[start:end].contiguous(),
    )
    # A mixed TP8 batch can leave the final source shards empty. Keep a
    # nonempty transport tensor with no expert destinations for those rows;
    # the existing TP restoration discards the trailing padding.
    cap = max(cap, 1)
    if local.shape[0] < cap:
        padded = torch.zeros((cap, h), device=local.device, dtype=local.dtype)
        padded_ids = torch.full(
            (cap, ids.shape[1]), -1, device=ids.device, dtype=ids.dtype
        )
        padded_weights = torch.zeros(
            (cap, weights.shape[1]), device=weights.device, dtype=weights.dtype
        )
        padded[: local.shape[0]].copy_(local)
        padded_ids[: ids.shape[0]].copy_(ids)
        padded_weights[: weights.shape[0]].copy_(weights)
        local, ids, weights = padded, padded_ids, padded_weights
    from vllm_fl.dispatch import resolve_op

    quantized, scale, _ = resolve_op("scaled_int8_quant")(local, None, None, True)
    layout = buffer.get_dispatch_layout(ids, runner.routed_experts.global_num_experts)
    # The CPU receive-count wait starts inside dispatch. All router/layout
    # producers and any lazy device-image loading must finish on every peer
    # before the next HT collective is queued.
    torch.cuda.synchronize()
    ep.barrier()
    (recv, recv_scale), rids, rtw, counts, handle, _ = buffer.dispatch(
        (quantized, scale),
        topk_idx=ids,
        topk_weights=weights,
        num_tokens_per_rank=layout[0],
        num_tokens_per_rdma_rank=layout[1],
        num_tokens_per_expert=layout[2],
        is_token_in_rank=layout[3],
        expert_alignment=1,
        async_finish=False,
    )
    torch.cuda.synchronize()
    ep.barrier()
    if (
        replica is None
        and token_shard is not None
        and runner._shared_experts is not None
    ):
        if runner._shared_experts._layer.down_proj.reduce_results:
            raise NotImplementedError("residual SP requires shared-expert TP partials")
        if not shared_input_is_full:
            shared_input = token_shard.gather(shared_input)
    if replica is None:
        runner._maybe_apply_shared_experts(shared_input, SharedExpertsOrder.NO_OVERLAP)
    else:
        shared = replica(hidden, runner._shared_experts._layer.act_fn)
    if GROUPED and 0 < sum(counts) < recv.shape[0] * rids.shape[1]:
        logger.info_once("V4.1 DeepEP compact grouped W4A8 computation active")
    output = runner._quant_method.apply(
        layer=runner.routed_experts,
        x=recv,
        topk_weights=rtw,
        topk_ids=rids,
        shared_experts=runner._shared_experts,
        shared_experts_input=shared_input,
        local_expert_ids=True,
        input_scale=recv_scale,
        tokens_per_expert=counts if GROUPED else None,
    )
    if overlapping:
        runner._shared_experts.wait()
    if replica is None:
        shared = (
            runner._shared_experts.output
            if runner._shared_experts is not None
            else None
        )
        if token_shard is not None and shared is not None:
            shared = token_shard.sum_scatter(shared)
    torch.cuda.synchronize()
    ep.barrier()
    shard, _, _ = buffer.combine(output, handle, async_finish=False)
    torch.cuda.synchronize()
    if cap:
        if shard.shape[0] != cap:
            padded = torch.zeros((cap, h), device=shard.device, dtype=shard.dtype)
            padded[: shard.shape[0]].copy_(shard)
            shard = padded
        if token_shard is not None:
            complete = shard
        else:
            complete = (
                tp.all_gather(shard, dim=0)[:rows]
                if tp.world_size > 1
                else shard[:rows]
            )
    else:
        complete = torch.empty_like(hidden)
    state = _scope.get()
    if state is None or state[0] is not runner:
        raise RuntimeError("HT result lost its forward reduction scope")
    state[1] = True
    return (shared, complete) if runner.shared_experts is not None else complete


def prepare(runner_cls, group_cls):
    if not ENABLED:
        return []
    original = runner_cls.forward
    reduced = runner_cls._fused_output_is_reduced
    reduce_shared = runner_cls._maybe_reduce_shared_expert_output
    destroy = group_cls.destroy
    if not isinstance(reduced, property):
        raise RuntimeError("unsupported MoERunner reduction contract")

    @wraps(original)
    def scoped(self, *args, **kwargs):
        token = _scope.set([self, False])
        try:
            return original(self, *args, **kwargs)
        finally:
            _scope.reset(token)

    def is_reduced(self):
        state = _scope.get()
        return (
            True
            if state is not None and state[0] is self and state[1]
            else reduced.fget(self)
        )

    @wraps(reduce_shared)
    def shared_reduction(self, shared_output, fused_output_is_reduced=None):
        state = _scope.get()
        if (
            active_token_shard() is not None
            and state is not None
            and state[0] is self
            and state[1]
        ):
            # HT already returned an RS-reduced local shared result. Summing
            # different token owners here would corrupt their row identities.
            return shared_output
        return reduce_shared(self, shared_output, fused_output_is_reduced)

    @wraps(destroy)
    def close(self):
        keys = [
            key for key in _buffers if key[0] == id(getattr(self, "cpu_group", None))
        ]
        for key in sorted(keys):
            torch.cuda.synchronize()
            self.barrier()
            buffer = _buffers.pop(key)
            del buffer
            gc.collect()
        return destroy(self)

    return [
        (runner_cls, "forward", scoped),
        (runner_cls, "_fused_output_is_reduced", property(is_reduced)),
        (runner_cls, "_maybe_reduce_shared_expert_output", shared_reduction),
        (group_cls, "destroy", close),
    ]
