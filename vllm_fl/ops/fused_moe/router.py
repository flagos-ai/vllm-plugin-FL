# Copyright (c) 2025 BAAI. All rights reserved.
# FL router subclasses that route ops through call_op dispatch.

from functools import partial

import torch
import torch.nn.functional as F

from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    rocm_aiter_grouped_topk,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
    fused_topk_bias,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    FusedTopKRouter,
    _get_padding_mask,
    fused_topk as upstream_fused_topk,
)
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)

from vllm_fl.dispatch import CachedOp

_topk_softmax = CachedOp("topk_softmax")
_grouped_topk = CachedOp("grouped_topk")


def _is_ascend_npu_tensor(value: torch.Tensor) -> bool:
    return value.device.type == "npu"


def _is_sunrise_ptpu_tensor(value: torch.Tensor) -> bool:
    return value.device.type == "ptpu"


def _sqrtsoftplus_topk(
    gating_output: torch.Tensor,
    e_score_correction_bias: torch.Tensor | None,
    topk: int,
    renormalize: bool,
    indices_type: torch.dtype | None,
    input_tokens: torch.Tensor | None,
    hash_indices_table: torch.Tensor | None,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Native fallback for vLLM's CUDA-only DSV4 routing operator."""
    scores = torch.sqrt(F.softplus(gating_output.float()))
    scores_for_choice = scores
    if e_score_correction_bias is not None:
        scores_for_choice = scores_for_choice + e_score_correction_bias.float()
    scores_for_choice = torch.nan_to_num(scores_for_choice, nan=-1e30)

    if hash_indices_table is not None:
        assert input_tokens is not None
        if input_tokens.dtype != hash_indices_table.dtype:
            input_tokens = input_tokens.to(hash_indices_table.dtype)
        topk_ids = hash_indices_table[input_tokens]
    else:
        topk_ids = torch.topk(scores_for_choice, k=topk, dim=-1, sorted=False).indices

    topk_weights = scores.gather(1, topk_ids.long())
    if renormalize:
        denominator = topk_weights.sum(dim=-1, keepdim=True)
        topk_weights = topk_weights / torch.where(
            denominator > 0, denominator, torch.ones_like(denominator)
        )
    topk_weights = topk_weights * routed_scaling_factor
    output_dtype = torch.int32 if indices_type is None else indices_type
    return topk_weights.float(), topk_ids.to(output_dtype)


def _has_native_moe_topk() -> bool:
    """Whether this vLLM build ships the CUDA-only ``_moe_C`` routing kernel."""
    moe_c = getattr(torch.ops, "_moe_C", None)
    return moe_c is not None and hasattr(moe_c, "topk_softmax")


def fused_topk(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    indices_type: torch.dtype | None = None,
    scoring_func: str = "softmax",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert hidden_states.size(0) == gating_output.size(0), "Number of tokens mismatch"

    padding_mask = _get_padding_mask(hidden_states.shape[0])
    sunrise_padding = padding_mask is not None and _is_sunrise_ptpu_tensor(
        gating_output
    )
    if _is_ascend_npu_tensor(gating_output):
        from vllm_fl.dispatch.backends.vendor.ascend.impl.fused_moe import (
            fused_topk as ascend_fused_topk,
        )

        # vLLM 0.32 supplies is_padding even for eager batches without padding.
        # Ascend needs its own implementation of the padded CUDA-only router.
        return ascend_fused_topk(
            gating_output, topk, renormalize, indices_type, scoring_func, padding_mask
        )

    # The FL kernel implements unpadded softmax. MetaX's extended routes need
    # a stable bridge callable: vLLM can overwrite an early _custom_ops patch
    # while its module body finishes importing, leaving schema-only ops live.
    metax_topk = None
    if scoring_func != "softmax" or padding_mask is not None:
        from vllm.platforms import current_platform

        if (
            getattr(current_platform, "vendor_name", None) == "metax"
            and gating_output.is_cuda
            and scoring_func in ("softmax", "sigmoid")
        ):
            from vllm_fl.dispatch.backends.vendor.metax.patches.moe_topk_compat import (
                get_topk_operator,
            )

            metax_topk = get_topk_operator(scoring_func)
        elif scoring_func != "softmax" or (
            not sunrise_padding and _has_native_moe_topk()
        ):
            return upstream_fused_topk(
                hidden_states=hidden_states,
                gating_output=gating_output,
                topk=topk,
                renormalize=renormalize,
                indices_type=indices_type,
                scoring_func=scoring_func,
            )

    M, _ = hidden_states.size()

    topk_weights = torch.empty(
        M, topk, dtype=torch.float32, device=hidden_states.device
    )
    topk_ids = torch.empty(
        M,
        topk,
        dtype=torch.int32 if indices_type is None else indices_type,
        device=hidden_states.device,
    )
    token_expert_indices = torch.empty(
        M, topk, dtype=torch.int32, device=hidden_states.device
    )
    if metax_topk is not None:
        metax_topk(
            topk_weights,
            topk_ids,
            token_expert_indices,
            gating_output,
            renormalize,
            is_padding=padding_mask,
        )
        return topk_weights, topk_ids, token_expert_indices

    # topk_weights, topk_ids = vllm_topk_softmax(
    topk_weights, topk_ids = _topk_softmax(
        topk_weights,
        topk_ids,
        token_expert_indices,
        gating_output,
        renormalize,
    )

    if sunrise_padding:
        # Preserve weights and source rows while marking padded experts invalid.
        topk_ids.masked_fill_(padding_mask.unsqueeze(-1), -1)
    elif padding_mask is not None:
        # Empty builds without the native kernel suppress padded expert weights.
        topk_weights = topk_weights.masked_fill(padding_mask.unsqueeze(1), 0.0)

    return topk_weights, topk_ids, token_expert_indices


class FusedTopKRouterFL(FusedTopKRouter):
    """FL router that routes topk_softmax through call_op."""

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        topk_weights, topk_ids, _ = fused_topk(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
            indices_type=indices_type,
            scoring_func=self.scoring_func,
        )
        return topk_weights, topk_ids


def _fl_grouped_topk(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: int = 0,
    topk_group: int = 0,
    scoring_func: str = "softmax",
    routed_scaling_factor: float = 1.0,
    e_score_correction_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """grouped_topk that routes ops.grouped_topk through call_op."""
    assert hidden_states.size(0) == gating_output.size(0), "Number of tokens mismatch"

    if e_score_correction_bias is not None:
        if gating_output.device.type == "npu":
            from vllm_fl.dispatch import get_default_manager

            # An ATen-only whitelist can exclude the fused router entirely.
            # Preserve the original logits for the upstream PyTorch route.
            if not get_default_manager().registry.get_implementations("grouped_topk"):
                from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
                    grouped_topk,
                )

                return grouped_topk(
                    hidden_states=hidden_states,
                    gating_output=gating_output,
                    topk=topk,
                    renormalize=renormalize,
                    num_expert_group=num_expert_group,
                    topk_group=topk_group,
                    scoring_func=scoring_func,
                    routed_scaling_factor=routed_scaling_factor,
                    e_score_correction_bias=e_score_correction_bias,
                )

        if scoring_func == "sigmoid":
            topk_values, topk_indices = _grouped_topk(
                gating_output,
                num_expert_group,
                topk_group,
                topk,
                renormalize,
                routed_scaling_factor,
                e_score_correction_bias,
                1,  # scoring_func=1 for sigmoid
            )
        elif scoring_func == "softmax":
            scores = torch.softmax(gating_output, dim=-1)
            topk_values, topk_indices = _grouped_topk(
                scores,
                num_expert_group,
                topk_group,
                topk,
                renormalize,
                routed_scaling_factor,
                e_score_correction_bias,
                0,  # scoring_func=0
            )
        else:
            raise ValueError(f"Unsupported scoring function: {scoring_func}")
        return topk_values, topk_indices

    # Fallback: no e_score_correction_bias, use pure-torch path
    if scoring_func == "softmax":
        scores = torch.softmax(gating_output, dim=-1)
    elif scoring_func == "sigmoid":
        scores = torch.sigmoid(gating_output)
    else:
        raise ValueError(f"Unsupported scoring function: {scoring_func}")

    num_experts = scores.size(-1)
    group_size = num_experts // num_expert_group

    scores_grouped = scores.view(-1, num_expert_group, group_size)
    group_scores = scores_grouped.amax(dim=-1)
    _, selected_groups = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)
    mask = torch.zeros_like(scores)
    for i in range(topk_group):
        group_idx = selected_groups[:, i]
        start = group_idx * group_size
        for j in range(group_size):
            mask.scatter_(1, (start + j).unsqueeze(1), 1.0)

    scores = scores * mask
    topk_weights, topk_ids = torch.topk(scores, k=topk, dim=-1, sorted=False)
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * routed_scaling_factor

    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


class GroupedTopKRouterFL(GroupedTopKRouter):
    """FL router that routes grouped_topk through call_op."""

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Mirror upstream GroupedTopKRouter._compute_routing, which checks
        # expert/grouping validity via an inner `valid_grouping()` closure
        # rather than a `_valid_grouping` method. The earlier port called a
        # non-existent `self._valid_grouping`, raising AttributeError.
        def valid_grouping() -> bool:
            num_experts = router_logits.shape[-1]
            if num_experts <= self.num_expert_group:
                return False
            return num_experts % self.num_expert_group == 0

        if not valid_grouping():
            if self.e_score_correction_bias is not None:
                topk_weights, topk_ids = fused_topk_bias(
                    hidden_states=hidden_states,
                    gating_output=router_logits,
                    e_score_correction_bias=self.e_score_correction_bias.data,
                    topk=self.top_k,
                    renormalize=self.renormalize,
                    scoring_func=self.scoring_func,
                    indices_type=indices_type,
                )
                if self.routed_scaling_factor != 1.0:
                    topk_weights *= self.routed_scaling_factor
            else:
                topk_weights, topk_ids, _ = fused_topk(
                    hidden_states=hidden_states,
                    gating_output=router_logits,
                    topk=self.top_k,
                    renormalize=self.renormalize,
                    indices_type=indices_type,
                )
            return topk_weights, topk_ids

        if rocm_aiter_ops.is_fused_moe_enabled():
            if not rocm_aiter_ops.is_fusion_moe_shared_experts_enabled():
                assert self.num_fused_shared_experts == 0
            grouped_topk_impl = partial(
                rocm_aiter_grouped_topk,
                num_fused_shared_experts=self.num_fused_shared_experts,
            )
        else:
            grouped_topk_impl = _fl_grouped_topk

        topk_weights, topk_ids = grouped_topk_impl(
            hidden_states=hidden_states,
            gating_output=router_logits,
            topk=self.top_k,
            renormalize=self.renormalize,
            num_expert_group=self.num_expert_group,
            topk_group=self.topk_group,
            scoring_func=self.scoring_func,
            routed_scaling_factor=self.routed_scaling_factor,
            e_score_correction_bias=self.e_score_correction_bias,
        )

        return topk_weights, topk_ids


class FusedTopKBiasRouterFL(FusedTopKBiasRouter):
    """FL router that routes topk_softmax (with bias) through call_op."""

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        correction_bias = (
            self.e_score_correction_bias.data
            if self.e_score_correction_bias is not None
            else None
        )
        if self.scoring_func == "sqrtsoftplus" and _is_ascend_npu_tensor(router_logits):
            topk_weights, topk_ids = _sqrtsoftplus_topk(
                gating_output=router_logits,
                e_score_correction_bias=correction_bias,
                topk=self.top_k,
                renormalize=self.renormalize,
                indices_type=indices_type,
                input_tokens=input_ids,
                hash_indices_table=self._hash_indices_table,
                routed_scaling_factor=self.routed_scaling_factor,
            )
        else:
            topk_weights, topk_ids = fused_topk_bias(
                hidden_states=hidden_states,
                gating_output=router_logits,
                e_score_correction_bias=correction_bias,
                topk=self.top_k,
                renormalize=self.renormalize,
                scoring_func=self.scoring_func,
                indices_type=indices_type,
                input_tokens=input_ids,
                hash_indices_table=self._hash_indices_table,
                routed_scaling_factor=self.routed_scaling_factor,
                bias_vl=self.bias_vl.data if self.bias_vl is not None else None,
                image_sentinel_lo=self.image_sentinel_lo,
            )

        if self.num_fused_shared_experts > 0:
            m = topk_ids.shape[0]
            n = self.num_fused_shared_experts
            base = self.global_num_experts
            shared_ids = torch.arange(
                base,
                base + n,
                dtype=topk_ids.dtype,
                device=topk_ids.device,
            ).expand(m, n)
            shared_weights = torch.full(
                (m, n),
                self.shared_expert_weight,
                dtype=topk_weights.dtype,
                device=topk_weights.device,
            )
            topk_ids = torch.cat([topk_ids, shared_ids], dim=-1)
            topk_weights = torch.cat([topk_weights, shared_weights], dim=-1)

        return topk_weights, topk_ids


def replace_router_with_fl() -> None:
    """Monkey-patch upstream router classes to their FL subclasses (in-place)."""
    FusedTopKRouter._compute_routing = FusedTopKRouterFL._compute_routing
    GroupedTopKRouter._compute_routing = GroupedTopKRouterFL._compute_routing
    FusedTopKBiasRouter._compute_routing = FusedTopKBiasRouterFL._compute_routing
