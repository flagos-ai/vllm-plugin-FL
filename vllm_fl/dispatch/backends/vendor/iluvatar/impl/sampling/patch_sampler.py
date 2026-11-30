# SPDX-License-Identifier: Apache-2.0

# Sampling for Iluvatar. vLLM's Triton top-k/top-p kernel (_topk_topp_kernel) runs on
# BI-V150 but takes ~6.4 ms per decode step at batch 64 with a 130k vocabulary, plus
# softmax / exponential / div / argmax passes. On CUDA fp32 logits we use the sort-free
# threshold kernels (impl/sampling/topk_topp.py, shared design with the MetaX backend)
# and, for plain top-p batches, sample inside the threshold kernel's last pass.
# VLLM_FL_ILUVATAR_SORTFREE_TOPKTOPP=0 / VLLM_FL_ILUVATAR_FUSED_SAMPLING=0 disable them.

import os

import torch
import vllm.v1.sample.ops.topk_topp_sampler as topk_topp_sampler

_USE_SORTFREE = os.environ.get("VLLM_FL_ILUVATAR_SORTFREE_TOPKTOPP", "1").lower() not in (
    "0", "false")


def _apply_top_k_top_p_sortfree_dispatch(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> torch.Tensor:
    if p is None and k is None:
        return logits
    if (_USE_SORTFREE and logits.is_cuda and logits.dim() == 2
            and logits.dtype == torch.float32):
        from vllm_fl.dispatch.backends.vendor.iluvatar.impl.sampling.topk_topp import (
            apply_top_k_top_p_sortfree)
        if logits.stride(1) != 1:
            logits = logits.contiguous()
        return apply_top_k_top_p_sortfree(logits, k, p)
    return topk_topp_sampler.apply_top_k_top_p_pytorch(logits, k, p)




# Fused top-p sampling. For top-p only batches without per-request generators, vLLM's
# forward_native masks the logits, then runs softmax, exponential noise, probs / noise and
# argmax: five full [B, V] passes after the threshold search. sample_top_p_triton samples
# inside the threshold kernel's last pass instead (exponential race over the nucleus,
# Philox noise), which has the same distribution. VLLM_FL_ILUVATAR_FUSED_SAMPLING=0 disables it.
_USE_FUSED_SAMPLING = _USE_SORTFREE and os.environ.get(
    "VLLM_FL_ILUVATAR_FUSED_SAMPLING", "1").lower() not in ("0", "false")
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
    from vllm_fl.dispatch.backends.vendor.iluvatar.impl.sampling.topk_topp import (
        sample_top_p_triton)
    _logger.info_once("Iluvatar fused top-p sampling active")
    if logits.stride(1) != 1:
        logits = logits.contiguous()
    return sample_top_p_triton(logits, p, _next_seed()), None


# ASTRA-S17: on by default (VLLM_FL_ILUVATAR_UNIT_TEMP=0 disables) skip of the temperature division when every request
# of an all-random batch has temperature exactly 1.0. vLLM's apply_temperature always runs logits.div_(temp) over
# the [B, vocab] fp32 logits (FlagGems true_div, ~0.35 ms per 64-row decode step on BI-V150); x / 1.0 == x exactly,
# so returning the logits unchanged is bitwise identical. The check uses the CPU temperature copy InputBatch already
# keeps (no device sync) and is attached to the SamplingMetadata it builds; any other metadata keeps vLLM's path.
_USE_UNIT_TEMP = os.environ.get("VLLM_FL_ILUVATAR_UNIT_TEMP", "1").lower() not in ("0", "false")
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
    _logger.info("Iluvatar unit-temperature division skip active")


def apply():
    if _USE_SORTFREE:
        topk_topp_sampler.apply_top_k_top_p = _apply_top_k_top_p_sortfree_dispatch
    if _USE_FUSED_SAMPLING:
        topk_topp_sampler.TopKTopPSampler.forward_native = _forward_native_fused
    if _USE_UNIT_TEMP:
        _install_unit_temperature()
