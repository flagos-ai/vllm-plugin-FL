# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Keep image routing IDs aligned with native naive DP/EP token dispatch."""

import os
from functools import wraps
from inspect import signature

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_ep_group
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExpertsOrder,
)
from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

from . import packed_router_inputs
from vllm_fl.dispatch import CachedOp
from vllm_fl.models.deepseek_v41.metax_tuning import USE_C550_DP8_1K_TUNING

if os.environ.get("VLLM_FL_METAX_V41_DEEPEP_HT", "0") == "1":
    from . import deepep_ht
else:
    deepep_ht = None

logger = init_logger(__name__)
_sender_quant = CachedOp("scaled_int8_quant")


def _eager_ep_fence():
    # MACA lazy device-image loading performs a synchronous SDMA copy. Peers
    # must not queue the next EP collective until local modules are prepared.
    # Native DP execution synchronizes eager/graph mode across ranks. During
    # capture FULL skips this host barrier; replay contains no Python barrier.
    if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE:
        logger.info_once(
            "V4.1 eager EP preparation fences enabled; FULL graph capture skips host fences"
        )
        get_ep_group().barrier()


def _use_sender_quantization(image_route):
    if not image_route or not USE_C550_DP8_1K_TUNING:
        return False
    metadata = get_forward_context().dp_metadata
    sizes = None if metadata is None else metadata.get_chunk_sizes_across_dp_rank()
    # Every DP rank uses the same shared sizes. A local row-count branch
    # would send mismatched dtypes in a mixed prefill/decode step.
    return sizes is not None and max(sizes) >= 3072


def _wrap_forward_impl(original):
    @wraps(original)
    def forward(
        self, hidden_states, router_logits, shared_experts_input, input_ids=None
    ):
        if (
            type(self._quant_method).__name__ != "MetaXCompressedTensorsW4A8Method"
            or not self.do_naive_dispatch_combine
        ):
            return original(
                self, hidden_states, router_logits, shared_experts_input, input_ids
            )
        image_route = self.router.image_sentinel_lo == IMAGE_SENTINEL_BASE_ID
        draft_route = (
            self.router.image_sentinel_lo == 0
            and self.router.global_num_experts == 128
            and self.moe_config.hidden_dim == 5120
        )
        scoped = self.router.bias_vl is not None and (image_route or draft_route)
        if not scoped:
            return original(
                self, hidden_states, router_logits, shared_experts_input, input_ids
            )
        # These combinations already fail the model's initial-adaptation contract;
        # reject before a gate, staging write or collective starts.
        if (
            self.moe_config.pcp_size != 1
            or self.moe_config.is_sequence_parallel
            or self._fse_fuse_gate
        ):
            raise NotImplementedError(
                "V4.1 image-ID EP dispatch requires PCP1, no SP or fused shared gate"
            )
        if image_route and (
            input_ids is None
            or input_ids.ndim != 1
            or input_ids.shape[0] != hidden_states.shape[0]
        ):
            raise ValueError(
                "V4.1 EP routing requires one local raw token ID per hidden row"
            )
        if image_route:
            logger.info_once(
                "V4.1 W4A8 EP dispatch transports raw routing IDs with hidden states and logits"
            )
        self.routed_experts._ensure_moe_quant_config_init()
        from vllm_fl.models.deepseek_v41.residual_sp import active_token_shard

        token_shard = active_token_shard()
        if token_shard is not None and (not image_route or deepep_ht is None):
            raise NotImplementedError("residual SP requires the eager HT target path")
        overlapping = False
        if self._shared_experts is not None and token_shard is None:
            overlapping = self._shared_experts.maybe_forward_async(shared_experts_input)
        from vllm_fl.models.deepseek_v41.local_shared_expert import (
            local_replica,
            owner_logits,
        )

        replica = local_replica(self) if token_shard is not None else None
        shared_input_is_full = False
        if self.gate is not None and token_shard is None:
            router_logits, _ = self.gate(hidden_states)
        with self._sequence_parallel_context():
            from vllm_fl.models.deepseek_v41 import node_experts

            if (
                image_route
                and token_shard is None
                and node_experts.use_local_decode(self, hidden_states.shape[0])
            ):
                return node_experts.decode(
                    self,
                    hidden_states,
                    router_logits,
                    shared_experts_input,
                    input_ids,
                    overlapping,
                )
            use_ht = image_route and deepep_ht is not None and deepep_ht.eligible(self)
            use_node = (
                use_ht
                and getattr(self.routed_experts, "node_experts", None) is not None
            )
            if not use_node:
                _eager_ep_fence()
            if token_shard is not None and not use_ht:
                raise NotImplementedError(
                    "residual SP requires the common eager HT step"
                )
            if replica is not None and self.gate is not None:
                router_logits, _ = owner_logits(self.gate, hidden_states)
            elif self.gate is not None and token_shard is not None:
                # Preserve the reference GEMM's full-M reduction order. Only
                # the resulting owner rows enter HT; residuals remain local.
                full_gate_input = token_shard.gather(hidden_states)
                router_logits, _ = self.gate(full_gate_input)
                router_logits = token_shard.partition(router_logits)
                if shared_experts_input is hidden_states:
                    # Shared experts already require this same full input.
                    shared_experts_input = full_gate_input
                    shared_input_is_full = True
            if use_node:
                return node_experts.forward(
                    self,
                    hidden_states,
                    router_logits,
                    shared_experts_input,
                    input_ids,
                    overlapping,
                    replica,
                    token_shard,
                    deepep_ht._scope,
                )
            if use_ht:
                return deepep_ht.forward(
                    self,
                    hidden_states,
                    router_logits,
                    shared_experts_input,
                    input_ids,
                    overlapping,
                    **({"replica": replica} if replica is not None else {}),
                    **({"shared_input_is_full": True} if shared_input_is_full else {}),
                )
            from vllm.distributed import get_dp_group

            use_packet = image_route and packed_router_inputs.eligible(
                hidden_states, router_logits, input_ids
            )
            quantized_packet = (
                use_packet
                and get_dp_group().world_size == 2
                and hidden_states.shape[0] == 64
            )
            if quantized_packet or _use_sender_quantization(image_route):
                quantized, scale, _ = _sender_quant(hidden_states, None, None, True)
                if quantized_packet:
                    hidden_states, router_logits, extra = packed_router_inputs.dispatch(
                        quantized,
                        router_logits,
                        input_ids,
                        get_dp_group(),
                        scale=scale,
                    )
                else:
                    hidden_states, router_logits, extra = (
                        get_ep_group().dispatch_router_logits(
                            quantized,
                            router_logits,
                            False,
                            extra_tensors=[scale, input_ids],
                        )
                    )
                scale, input_ids = extra
                # The modular routed-experts wrapper delegates directly to apply.
                # Carry the new transport scale explicitly through this scoped API.
                self._maybe_apply_shared_experts(
                    shared_experts_input, SharedExpertsOrder.NO_OVERLAP
                )
                topk_weights, topk_ids = self.router.select_experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    topk_indices_dtype=self._quant_method.topk_indices_dtype,
                    input_ids=input_ids,
                )
                output = self._quant_method.apply(
                    layer=self.routed_experts,
                    x=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=self._shared_experts,
                    shared_experts_input=shared_experts_input,
                    input_scale=scale,
                )
                if overlapping:
                    self._shared_experts.wait()
                shared_output = (
                    self._shared_experts.output
                    if self._shared_experts is not None
                    else None
                )
                _eager_ep_fence()
                return self._maybe_combine(shared_output, output)
            if image_route:
                if use_packet:
                    logger.info_once(
                        "V4.1 C550 decode packs hidden/logits/raw IDs into one "
                        "byte-preserving AllGather"
                    )
                    hidden_states, router_logits, extra = packed_router_inputs.dispatch(
                        hidden_states, router_logits, input_ids, get_dp_group()
                    )
                else:
                    (
                        hidden_states,
                        router_logits,
                        extra,
                    ) = get_ep_group().dispatch_router_logits(
                        hidden_states, router_logits, False, extra_tensors=[input_ids]
                    )
                input_ids = extra[0]
            else:
                hidden_states, router_logits = self._maybe_dispatch(
                    hidden_states, router_logits
                )
            shared_output, output = self._apply_quant_method(
                hidden_states=hidden_states,
                router_logits=router_logits,
                shared_experts_input=shared_experts_input,
                input_ids=input_ids,
                shared_experts_overlapping=overlapping,
            )
            _eager_ep_fence()
            return self._maybe_combine(shared_output, output)

    return forward


def prepare():
    original = MoERunner._forward_impl
    if getattr(original, "_fl_v41_ep_ids", False):
        return []
    if list(signature(original).parameters) != [
        "self",
        "hidden_states",
        "router_logits",
        "shared_experts_input",
        "input_ids",
    ]:
        raise RuntimeError("unsupported native MoERunner forward contract")
    if (
        "extra_tensors"
        not in signature(GroupCoordinator.dispatch_router_logits).parameters
    ):
        raise RuntimeError("native EP dispatcher lacks extra tensor transport")
    if not {
        "hidden_states",
        "router_logits",
        "shared_experts_input",
        "input_ids",
        "shared_experts_overlapping",
    }.issubset(signature(MoERunner._apply_quant_method).parameters):
        raise RuntimeError("unsupported native MoE apply contract")
    replacement = _wrap_forward_impl(original)
    replacement._fl_v41_ep_ids = True
    return [
        (MoERunner, "_forward_impl", replacement),
        *(
            deepep_ht.prepare(MoERunner, GroupCoordinator)
            if deepep_ht is not None
            else []
        ),
    ]
