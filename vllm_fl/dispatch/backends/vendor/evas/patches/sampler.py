# Copyright (c) 2026 BAAI. All rights reserved.
"""PyTorch replacements for the V2 model runner's sampling kernels.

``vllm/v1/worker/gpu/sample`` implements temperature scaling, min-p and
Gumbel-max sampling as Triton kernels.  The LPU compiler rejects them with
``PassManager::run failed``, so each one is replaced by a version that keeps
the upstream semantics on plain aten ops.
"""

from __future__ import annotations

import torch

from ._patch_utils import rebind, record_binding

_PATCHED = False
_FG_ARGMAX = None

# Same contract as upstream ``_DRAFT_NOISE_SALT``: a draft and the residual it
# is resampled from must not share a noise stream.
_DRAFT_NOISE_SALT = 1 << 30

_MASK64 = (1 << 64) - 1


def _per_token(
    tensor: torch.Tensor,
    mapping: torch.Tensor,
    mapping_host: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gather a per-request vector per token, on the host.

    ``tensor`` and ``mapping`` are both ``(num_tokens,)``-scale, so the copy is
    cheap.  The per-request value is only needed to pick a kernel argument, and
    reading it host-side avoids a native comparison kernel.  Callers that
    gather several per-token vectors pass one shared host copy of ``mapping``.
    """
    if mapping_host is None:
        mapping_host = mapping.cpu().long()
    return tensor.cpu().float()[mapping_host]


def _device_argmax(logits: torch.Tensor) -> torch.Tensor | None:
    """Run the greedy reduction on LPU when the FlagGems argmax op is usable."""
    global _FG_ARGMAX
    if _FG_ARGMAX is None:
        try:
            from flag_gems import argmax as _fg_argmax
        except Exception:  # noqa: BLE001 -- fall back to the host reduction
            _FG_ARGMAX = False
        else:
            _FG_ARGMAX = _fg_argmax
    if _FG_ARGMAX is False:
        return None
    try:
        return _FG_ARGMAX(logits, dim=-1)
    except Exception:  # noqa: BLE001 -- host copy remains the safe fallback
        return None


def _mix_seed(seed: int, pos: int, is_drafting: bool) -> int:
    """Fold (seed, position) into one 64-bit generator seed."""
    if is_drafting:
        pos += _DRAFT_NOISE_SALT
    h = (seed & _MASK64) * 0x9E3779B97F4A7C15
    h = (h ^ (pos & _MASK64)) * 0xBF58476D1CE4E5B9
    h ^= h >> 31
    return h & _MASK64


def _apply_temperature_lpu(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
) -> None:
    """Scale each row by its temperature; rows at 0.0 or 1.0 are left alone.

    Upstream skips those two values inside the kernel, and a row at 0.0 is
    greedy, so dividing by it would be wrong rather than merely wasteful.
    """
    temp = _per_token(temperature, expanded_idx_mapping)
    scale = torch.where((temp == 0.0) | (temp == 1.0), torch.ones_like(temp), temp)
    logits.div_(scale.to(device=logits.device, dtype=torch.float32).unsqueeze(1))


def _apply_min_p_lpu(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    min_p: torch.Tensor,
) -> None:
    """Mask every logit below ``max_logit + log(min_p)``."""
    p = _per_token(min_p, expanded_idx_mapping)
    if not bool((p > 0.0).any()):
        return
    max_logit = logits.max(dim=-1, keepdim=True).values.float()
    threshold = max_logit + torch.log(p).to(max_logit.device).unsqueeze(1)
    logits.masked_fill_(logits < threshold.to(logits.dtype), float("-inf"))


def _gumbel_sample_lpu(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool,
    is_drafting: bool,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
    logits_cache_source: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gumbel-max sampling, with a device argmax fast path for greedy rows.

    ``argmax(logits + Gumbel)`` is the same as ``argmax(logits - log(E))`` for
    ``E ~ Exp(1)``, so the noise is drawn as one exponential per logit instead
    of a nested log.  Rows at temperature 0.0 are greedy and use the FlagGems
    device argmax when it is available, skipping the full logits host copy;
    random rows still draw host noise and therefore copy logits to the host.
    The noise is seeded from (seed, position) so a request replays identically,
    and drafting noise is salted apart from the stream its verification uses.
    ``use_fp64`` is ignored: LPU aten has no float64.
    """
    num_tokens, vocab_size = logits.shape

    if logits_cache is not None:
        source = logits if logits_cache_source is None else logits_cache_source
        mapping = expanded_idx_mapping.to(torch.long)
        valid = mapping >= 0
        if logits_cache_col is not None and logits_cache_col.dim() == 0:
            col = int(logits_cache_col.item())
            cols = torch.full_like(mapping, col)
        elif logits_cache_col is not None:
            cols = logits_cache_col.to(torch.long)
        else:
            cols = torch.zeros_like(mapping)
        logits_cache[mapping[valid], cols[valid], :vocab_size] = source[
            valid, :vocab_size
        ].to(logits_cache.dtype)

    if num_tokens == 0:
        return logits.new_empty(0, dtype=torch.int64)

    mapping_host = expanded_idx_mapping.cpu().long()
    temp = _per_token(temperature, expanded_idx_mapping, mapping_host)
    if logits.device.type == "lpu" and not bool((temp != 0.0).any()):
        greedy = _device_argmax(logits)
        if greedy is not None:
            return greedy.to(device=logits.device, dtype=torch.int64)
    seeds = seed.cpu().long()[mapping_host]
    positions = pos.cpu().long()

    values = logits.float().cpu()
    if apply_temperature:
        scale = torch.where(
            (temp == 0.0) | (temp == 1.0), torch.ones_like(temp), temp
        )
        values = values / scale.unsqueeze(1)

    sampled = values.argmax(dim=-1)
    for i in torch.nonzero(temp != 0.0).flatten().tolist():
        generator = torch.Generator()
        generator.manual_seed(_mix_seed(int(seeds[i]), int(positions[i]), is_drafting))
        noise = torch.empty(vocab_size, dtype=torch.float32)
        noise.exponential_(generator=generator)
        noise.log_().neg_()
        sampled[i] = (values[i] + noise).argmax()

    return sampled.to(device=logits.device, dtype=torch.int64)


def patch_sampler() -> None:
    """Route the V2 sampling kernels to their PyTorch replacements."""
    if _PATCHED:
        return
    import vllm.v1.sample.ops.topk_topp_sampler as _topk_topp
    import vllm.v1.worker.gpu.sample.gumbel as _gumbel
    import vllm.v1.worker.gpu.sample.min_p as _min_p

    # ``apply_top_k_top_p`` is shared with the V1 sampler module and with the
    # V2 sampling states, which import it by value; the Triton branch cannot
    # run on LPU, so pin upstream's pure-PyTorch implementation.
    original_topk = _topk_topp.apply_top_k_top_p
    record_binding(_topk_topp, "apply_top_k_top_p")
    _topk_topp.apply_top_k_top_p = _topk_topp.apply_top_k_top_p_pytorch
    replacements = {
        "gumbel_sample": (_gumbel.gumbel_sample, _gumbel_sample_lpu),
        "apply_temperature": (_gumbel.apply_temperature, _apply_temperature_lpu),
        "apply_min_p": (_min_p.apply_min_p, _apply_min_p_lpu),
        "apply_top_k_top_p": (original_topk, _topk_topp.apply_top_k_top_p_pytorch),
    }
    record_binding(_gumbel, "gumbel_sample")
    _gumbel.gumbel_sample = _gumbel_sample_lpu
    record_binding(_gumbel, "apply_temperature")
    _gumbel.apply_temperature = _apply_temperature_lpu
    record_binding(_min_p, "apply_min_p")
    _min_p.apply_min_p = _apply_min_p_lpu
    rebind(replacements)
    globals()["_PATCHED"] = True
