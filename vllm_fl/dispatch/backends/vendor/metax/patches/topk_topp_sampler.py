# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.

# vLLM's Triton topk_topp kernel fails to compile on MetaX
# (PassManager::run failed in ttgir stage), so vLLM falls back to a sort-based PyTorch
# path. With a 130k-token vocabulary that full sort (+ scatter back) dominates a decode
# step, especially when FlagGems takes over aten::sort. On CUDA fp32 logits we instead use
# a sort-free Triton kernel written for MetaX (threshold search, see
# impl/sampling/topk_topp.py); everything else keeps the PyTorch fallback.
# Set VLLM_FL_METAX_SORTFREE_TOPKTOPP=0 to restore the plain fallback.

import os

import torch
import vllm.v1.sample.ops.topk_topp_sampler as topk_topp_sampler

_USE_SORTFREE = os.environ.get("VLLM_FL_METAX_SORTFREE_TOPKTOPP", "1").lower() not in (
    "0", "false")


def _apply_top_k_top_p_no_triton(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> torch.Tensor:
    if p is None and k is None:
        return logits
    if (_USE_SORTFREE and logits.is_cuda and logits.dim() == 2
            and logits.dtype == torch.float32):
        from vllm_fl.dispatch.backends.vendor.metax.impl.sampling.topk_topp import (
            apply_top_k_top_p_metax)
        if logits.stride(1) != 1:
            logits = logits.contiguous()
        return apply_top_k_top_p_metax(logits, k, p)
    return topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)


# Replace the dispatch function with one that skips vLLM's Triton kernel
topk_topp_sampler.apply_top_k_top_p = _apply_top_k_top_p_no_triton


# Fused top-p sampling. For top-p only batches without per-request generators, vLLM's
# forward_native masks the logits, then runs softmax, exponential noise, probs / noise and
# argmax: five full [B, V] passes after the threshold search. sample_top_p_triton samples
# inside the threshold kernel's last pass instead (exponential race over the nucleus,
# Philox noise), which has the same distribution. VLLM_FL_METAX_FUSED_SAMPLING=0 disables it.
_USE_FUSED_SAMPLING = _USE_SORTFREE and os.environ.get(
    "VLLM_FL_METAX_FUSED_SAMPLING", "1").lower() not in ("0", "false")
_orig_forward_native = topk_topp_sampler.TopKTopPSampler.forward_native
_logger = topk_topp_sampler.logger
_sample_step = 0


def _next_seed() -> int:
    # fresh Philox stream per step without touching device state (no sync); derived from
    # the process seed so runs with a fixed --seed are reproducible
    global _sample_step
    _sample_step += 1
    return (torch.initial_seed() * 0x9E3779B1 + _sample_step * 0x85EBCA77) & 0x7FFFFFFF


def _forward_native_fused(self, logits, generators, k, p):
    if (generators or k is not None or p is None or self.use_fp64_gumbel
            or self.logprobs_mode in ("processed_logits", "processed_logprobs")
            or not (logits.is_cuda and logits.dim() == 2 and logits.dtype == torch.float32)):
        return _orig_forward_native(self, logits, generators, k, p)
    from vllm_fl.dispatch.backends.vendor.metax.impl.sampling.topk_topp import (
        sample_top_p_triton)
    _logger.info_once("MetaX fused top-p sampling active")
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    return sample_top_p_triton(logits, p, _next_seed()), None


if _USE_FUSED_SAMPLING:
    topk_topp_sampler.TopKTopPSampler.forward_native = _forward_native_fused


# MX-S1 (C500): ported from the Iluvatar backend (astra S17 / S18); VLLM_FL_METAX_UNIT_TEMP=0 /
# VLLM_FL_METAX_BF16_LOGITS=0 disable them. Comments below are the originals.
# ASTRA-S17: on by default (VLLM_FL_METAX_UNIT_TEMP=0 disables) skip of the temperature division when every request
# of an all-random batch has temperature exactly 1.0. vLLM's apply_temperature always runs logits.div_(temp) over
# the [B, vocab] fp32 logits (FlagGems true_div, ~0.35 ms per 64-row decode step on BI-V150); x / 1.0 == x exactly,
# so returning the logits unchanged is bitwise identical. The check uses the CPU temperature copy InputBatch already
# keeps (no device sync) and is attached to the SamplingMetadata it builds; any other metadata keeps vLLM's path.
_USE_UNIT_TEMP = os.environ.get("VLLM_FL_METAX_UNIT_TEMP", "1").lower() not in ("0", "false")
_unit_temperature_step = False


def _install_unit_temperature():
    from vllm.v1.sample import sampler as sampler_mod
    from vllm.v1.worker import gpu_input_batch

    batch_cls = gpu_input_batch.InputBatch
    orig_make = batch_cls._make_sampling_metadata
    sampler_cls = sampler_mod.Sampler
    orig_sample = sampler_cls.sample
    orig_apply_temperature = sampler_cls.apply_temperature

    def _make_sampling_metadata(self):
        md = orig_make(self)
        n = self.num_reqs
        md._astra_unit_temperature = bool(
            md.temperature is not None and md.all_random and n > 0
            and bool((self.temperature_cpu_tensor[:n] == 1.0).all()))
        return md

    def sample(self, logits, sampling_metadata, *args, **kwargs):
        global _unit_temperature_step
        _unit_temperature_step = bool(getattr(sampling_metadata, "_astra_unit_temperature", False))
        try:
            return orig_sample(self, logits, sampling_metadata, *args, **kwargs)
        finally:
            _unit_temperature_step = False

    def apply_temperature(logits, temp, all_random):
        if _unit_temperature_step:
            return logits  # x / 1.0 == x exactly
        return orig_apply_temperature(logits, temp, all_random)

    batch_cls._make_sampling_metadata = _make_sampling_metadata
    sampler_cls.sample = sample
    sampler_cls.apply_temperature = staticmethod(apply_temperature)
    _logger.info("MetaX unit-temperature division skip active")



# ASTRA-S18: on by default (VLLM_FL_METAX_BF16_LOGITS=0 disables, needs VLLM_FL_METAX_UNIT_TEMP=1 and the
# VLLM_FL_METAX_TP1D_BF16 sampler) bf16 logits for plain top-p steps. Sampler.forward always runs
# logits.to(torch.float32) over the [B, vocab] bf16 logits (~0.1 ms per 64-row step on BI-V150) before the
# processors / temperature / top-p sampler. When the step provably does nothing else to the logits -- T = 1 for every
# request of an all-random batch, no logprobs, no penalties, bad words, allowed-token mask or thinking budget, every
# logits processor a builtin in its inactive state, top-p without top-k or generators -- the sampler reads the bf16
# logits directly (exact in-register upcast) with the same _next_seed() call, so the drawn ids are identical.
# Any other step keeps vLLM's path unchanged.
_USE_BF16_LOGITS = _USE_UNIT_TEMP and os.environ.get("VLLM_FL_METAX_BF16_LOGITS", "1").lower() not in (
    "0", "false")


def _processors_inactive(logitsprocs):
    from vllm.v1.sample.logits_processor import builtin
    for proc in (*logitsprocs.non_argmax_invariant, *logitsprocs.argmax_invariant):
        if type(proc) is builtin.MinPLogitsProcessor:
            if proc.min_p_count:
                return False
        elif type(proc) is builtin.LogitBiasLogitsProcessor:
            if proc.biases:
                return False
        elif type(proc) is builtin.MinTokensLogitsProcessor:
            if proc.min_toks:
                return False
        else:
            return False
    return True


def _install_bf16_logits():
    from vllm.v1.outputs import SamplerOutput
    from vllm.v1.sample import sampler as sampler_mod
    from vllm_fl.dispatch.backends.vendor.metax.impl.sampling import topk_topp

    assert topk_topp._TP1D_BF16_ON and topk_topp.sample_top_p_triton is topk_topp.sample_top_p_triton_1d_bf16
    sampler_cls = sampler_mod.Sampler
    orig_forward = sampler_cls.forward

    def forward(self, logits, sampling_metadata, predict_bonus_token=False, logprobs_mode_override=None):
        md = sampling_metadata
        holder = md.thinking_budget_state_holder
        if not (logprobs_mode_override is None and _USE_FUSED_SAMPLING
                and self.logprobs_mode not in ("processed_logits", "processed_logprobs")
                and logits.dtype == torch.bfloat16 and logits.is_cuda and logits.dim() == 2 and logits.stride(1) == 1
                and getattr(md, "_astra_unit_temperature", False) and md.all_random
                and md.max_num_logprobs is None and not md.logprob_token_ids
                and md.no_penalties and md.allowed_token_ids_mask is None and not md.bad_words_token_ids
                and (holder is None or not holder.has_tracked_requests())
                and md.top_k is None and md.top_p is not None and not md.generators
                and not self.use_fp64_gumbel and _processors_inactive(md.logitsprocs)):
            return orig_forward(self, logits, sampling_metadata, predict_bonus_token, logprobs_mode_override)
        _logger.info_once("MetaX bf16-logits top-p sampling active")
        sampled = topk_topp.sample_top_p_triton(logits, md.top_p, _next_seed())
        return SamplerOutput(sampled_token_ids=sampled.to(torch.int32).unsqueeze(-1), logprobs_tensors=None)

    sampler_cls.forward = forward
    _logger.info("MetaX bf16-logits sampler bypass active")


if _USE_UNIT_TEMP:
    _install_unit_temperature()
if _USE_BF16_LOGITS:
    _install_bf16_logits()
