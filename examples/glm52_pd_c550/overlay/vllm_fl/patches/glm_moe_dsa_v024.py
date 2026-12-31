# SPDX-License-Identifier: Apache-2.0
"""GLM-5.2 W8A8 integration for vLLM 0.24 on MetaX."""

import logging

import torch

logger = logging.getLogger(__name__)


def _patch_model_loader() -> None:
    from vllm.model_executor.models import deepseek_v2

    try_load_fp8_wk = deepseek_v2._try_load_fp8_indexer_wk

    def try_load_indexer_wk(
        name, tensor, buf, params_dict, loaded_params, pp_missing_layer_names
    ):
        """Dequantize the INT8 per-channel WK to BF16 for the fused
        wk_weights_proj, as upstream does for FP8 WK."""
        is_weight = name.endswith(".wk.weight") and tensor.dtype == torch.int8
        is_scale = name.endswith(".wk.weight_scale")
        if not is_weight and not is_scale:
            return try_load_fp8_wk(
                name, tensor, buf, params_dict, loaded_params, pp_missing_layer_names
            )
        layer_prefix = name.rsplit(".wk.", 1)[0]
        if any(name.startswith(prefix) for prefix in pp_missing_layer_names):
            return True
        entry = buf.setdefault(layer_prefix, {})
        entry["weight" if is_weight else "scale"] = tensor
        if len(entry) != 2:
            return True
        del buf[layer_prefix]
        weight = (entry["weight"].float() * entry["scale"].float()).to(torch.bfloat16)
        fused_name = f"{layer_prefix}.wk_weights_proj.weight"
        param = params_dict[fused_name]
        param.weight_loader(param, weight, 0)
        loaded_params.add(fused_name)
        return True

    deepseek_v2._try_load_fp8_indexer_wk = try_load_indexer_wk


def _patch_sparse_indexer() -> None:
    from flag_gems.fused import (
        cp_gather_indexer_k_quant_cache,
        indexer_k_quant_and_cache,
    )

    from vllm import _custom_ops as ops
    from vllm.model_executor.layers import sparse_attn_indexer

    from .fixed_paged_mqa import fp8_paged_mqa_logits
    from .glm52_v15_exact_topk import (
        top_k_per_row_prefill,
    )
    from .glm52_v15_fp8_mqa_logits import fp8_mqa_logits

    ops.indexer_k_quant_and_cache = indexer_k_quant_and_cache
    ops.cp_gather_indexer_k_quant_cache = cp_gather_indexer_k_quant_cache

    # Prefill: each TP rank scores only its share of the query rows; the
    # disjoint top-k rows are assembled with a SUM all-reduce.
    def mqa_logits(q, kv, weights, starts, ends, clean_logits=False):
        from vllm.distributed import get_tp_group

        values = q[0]
        tp_group = get_tp_group()
        rank, world_size = tp_group.rank_in_group, tp_group.world_size
        num_rows = values.shape[0]
        row_start = num_rows * rank // world_size
        row_end = num_rows * (rank + 1) // world_size
        if row_end > row_start:
            logits = fp8_mqa_logits(
                values[row_start:row_end],
                kv,
                weights[row_start:row_end],
                starts[row_start:row_end],
                ends[row_start:row_end],
                clean_logits,
            )
        else:
            logits = values.new_empty((0, kv[0].shape[0]), dtype=torch.float32)
        logits._glm52_rows = (row_start, row_end)
        return logits

    def sharded_top_k_per_row_prefill(
        logits, starts, ends, indices, num_rows, stride0, stride1, top_k
    ):
        from vllm.distributed import get_tp_group

        row_start, row_end = logits._glm52_rows
        # Every row has exactly one writer, so zero is the SUM identity.
        indices.zero_()
        if row_end > row_start:
            top_k_per_row_prefill(
                logits,
                starts[row_start:row_end],
                ends[row_start:row_end],
                indices[row_start:row_end],
                row_end - row_start,
                stride0,
                stride1,
                top_k,
            )
        indices.copy_(get_tp_group().all_reduce(indices))

    ops.top_k_per_row_prefill = sharded_top_k_per_row_prefill

    def paged_mqa_logits(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits=False,
    ):
        return fp8_paged_mqa_logits(
            q[0], kv_cache, weights, context_lens, block_tables, max_model_len
        )

    def top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        num_rows,
        stride0,
        stride1,
        top_k,
    ):
        row_ends = seq_lens[:num_rows]
        return top_k_per_row_prefill(
            logits,
            torch.zeros_like(row_ends),
            row_ends,
            indices,
            num_rows,
            stride0,
            stride1,
            top_k,
        )

    sparse_attn_indexer.fp8_fp4_mqa_logits = mqa_logits
    sparse_attn_indexer.fp8_fp4_paged_mqa_logits = paged_mqa_logits
    ops.top_k_per_row_decode = top_k_per_row_decode
    sparse_attn_indexer.SparseAttnIndexer.forward_oot = (
        sparse_attn_indexer.SparseAttnIndexer.forward_cuda
    )


def _patch_moe() -> None:
    from vllm.model_executor.layers.fused_moe.config import (
        int8_w8a8_moe_quant_config,
        int8_w8a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.oracle import int8

    from vllm_fl.ops.fused_moe.fused_moe_utils import TritonExpertsFL

    def backend_to_kernel_cls(backend):
        if backend is int8.Int8MoeBackend.TRITON:
            return [TritonExpertsFL]
        raise ValueError(f"Unknown Int8 MoE backend: {backend.value}")

    def make_quant_config(
        w1_scale,
        w2_scale,
        a1_scale=None,
        a2_scale=None,
        w1_bias=None,
        w2_bias=None,
        per_act_token_quant=False,
    ):
        if (a1_scale is None or a2_scale is None) and not per_act_token_quant:
            return int8_w8a16_moe_quant_config(
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                w1_zp=None,
                w2_zp=None,
                w1_bias=w1_bias,
                w2_bias=w2_bias,
            )
        return int8_w8a8_moe_quant_config(
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            a1_scale=a1_scale,
            a2_scale=a2_scale,
            w1_bias=w1_bias,
            w2_bias=w2_bias,
            per_act_token_quant=per_act_token_quant,
        )

    int8.backend_to_kernel_cls = backend_to_kernel_cls
    int8.make_int8_moe_quant_config = make_quant_config


def _patch_fa_utils() -> None:
    from flash_attn import flash_attn_varlen_func

    from vllm import _custom_ops as ops
    from vllm.v1.attention.backends import fa_utils

    fa_utils.flash_attn_varlen_func = flash_attn_varlen_func
    fa_utils.get_scheduler_metadata = lambda *args, **kwargs: None
    fa_utils.reshape_and_cache_flash = ops.reshape_and_cache_flash
    fa_utils.is_flash_attn_varlen_func_available = lambda: True


def _use_interleaved_w13() -> bool:
    """Decode instances that run M14/M25/M64 steps use the mctlass SwiGLU
    epilogue, which needs W13 gate/up columns interleaved at load time."""
    from vllm.config import get_current_vllm_config

    config = get_current_vllm_config()
    kv_transfer_config = config.kv_transfer_config
    if (
        kv_transfer_config is None
        or kv_transfer_config.kv_role != "kv_consumer"
        or config.scheduler_config.max_num_seqs < 14
    ):
        return False
    try:
        import glm52_mctlass_swiglu_epilogue  # noqa: F401
    except ImportError:
        return False
    return True


def _patch_interleaved_w13() -> None:
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w8a8_int8 as int8_moe,
    )

    from vllm_fl.ops.fused_moe import fused_moe_utils

    method_cls = int8_moe.CompressedTensorsW8A8Int8MoEMethod
    process_weights_after_loading = method_cls.process_weights_after_loading

    def interleave(param: torch.Tensor) -> torch.nn.Parameter:
        num_experts, _, cols = param.shape
        data = (
            param.data.view(num_experts, 2, 128, cols)
            .transpose(1, 2)
            .reshape_as(param)
            .contiguous()
        )
        return torch.nn.Parameter(data, requires_grad=False)

    def patched(self, layer) -> None:
        if tuple(layer.w13_weight.shape[1:]) == (256, 6144) and _use_interleaved_w13():
            layer.w13_weight = interleave(layer.w13_weight)
            layer.w13_weight_scale = interleave(layer.w13_weight_scale)
            fused_moe_utils.INTERLEAVED_W13 = True
        process_weights_after_loading(self, layer)

    method_cls.process_weights_after_loading = patched


def _patch_shared_experts_stream() -> None:
    """vLLM only overlaps shared experts on an aux stream when is_cuda();
    allow it on MetaX (cuda-alike) as well, under the same conditions."""
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.runner import shared_experts
    from vllm.platforms import current_platform

    cls = shared_experts.SharedExperts
    determine_order = cls._determine_shared_experts_order

    def patched(self, hidden_states):
        order = determine_order(self, hidden_states)
        if (
            order == shared_experts.SharedExpertsOrder.NO_OVERLAP
            and not self._disable_shared_experts_overlap
            and current_platform.is_cuda_alike()
            and self._stream is not None
            and hidden_states.shape[0]
            <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        ):
            return shared_experts.SharedExpertsOrder.MULTI_STREAM_OVERLAPPED
        return order

    cls._determine_shared_experts_order = patched


def _use_tuned_moe_configs() -> None:
    """Point vLLM's fused-MoE config lookup at the GLM-5.2 C550 tuned table
    (E=256,N=128) shipped with the plugin, unless the user set a folder."""
    import os

    folder = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs",
        "moe",
        "metax",
    )
    os.environ.setdefault("VLLM_TUNED_CONFIG_FOLDER", folder)


def apply_model_patches() -> None:
    from vllm_fl.pd_gems_takeover import install as install_pd_gems_takeover

    install_pd_gems_takeover()
    _use_tuned_moe_configs()
    _patch_shared_experts_stream()
    _patch_fa_utils()
    _patch_model_loader()
    _patch_sparse_indexer()
    _patch_moe()
    _patch_interleaved_w13()
    logger.info("Registered GLM-5.2 W8A8 MetaX integration for vLLM 0.24")
