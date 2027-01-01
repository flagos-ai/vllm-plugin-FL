# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""The X21-onset (R11) single-process, non-streaming profile for MetaX."""

from types import MethodType

_installed = False


def install(model, *, capture=None):
    """Run once in a dedicated process after the speech engine captures its graphs."""
    global _installed
    if _installed:
        raise RuntimeError("Start a fresh process for a second R11 engine")

    import torch
    from cosyvoice.flow.DiT import modules
    from cosyvoice.flow.DiT.dit import DiT
    from cosyvoice.transformer.activation import Snake

    from vllm.v1.sample.ops import topk_topp_sampler

    from ..onset import snapshot
    from . import (
        dispatch,
        fusions,
        inplace,
        linear,
        masks,
        projection,
        sampler,
        serving,
        tune,
    )
    from .audio import require

    m = model.model
    graph = m.llm.vllm.vllm_config
    require(
        graph.parallel_config.data_parallel_size == 1
        and graph.model_config.dtype == torch.bfloat16
        and not graph.model_config.enforce_eager
        and graph.compilation_config.cudagraph_mode.name == "FULL_AND_PIECEWISE",
        "Expected a single BF16 engine with full and piecewise graphs",
    )
    require(
        model.frontend.text_frontend == "wetext" and m.fp16,
        "R11 requires WeText and FP16 acoustic inference",
    )
    (dit,) = (layer for layer in m.flow.modules() if isinstance(layer, DiT))
    require(
        not dit.training and isinstance(dit.norm_out, modules.AdaLayerNormZero_Final),
        "Expected one frozen CosyVoice3 DiT",
    )
    require(
        modules.apply_rotary_pos_emb.__module__ == "x_transformers.x_transformers",
        "Unexpected CosyVoice rotary implementation",
    )
    snapshot()
    _installed = True
    tune.install()
    materialized = serving.install(model)
    sdpa = masks.ScopedSDPA()
    reuse = linear.SharedTimeEmbedding()
    dit.forward = reuse.wrapper(masks.scoped(sdpa.bind(dit.forward)))
    for layer in dit.transformer_blocks:
        require(
            isinstance(layer, modules.DiTBlock)
            and type(layer.attn.processor) is modules.AttnProcessor,
            "Expected the standard non-streaming DiT processor",
        )
        attn = layer.attn
        dense, dropout = attn.to_out
        require(
            type(dense) is torch.nn.Linear
            and type(dropout) is torch.nn.Dropout
            and not dropout.training,
            "Expected fresh linear output followed by dropout in evaluation mode",
        )
        attn.processor = projection.PackedAttention(
            attn, sdpa.scaled_dot_product_attention
        )
        layer.forward = MethodType(fusions.block, layer)
    dit.norm_out.forward = MethodType(fusions.final, dit.norm_out)
    for norm in [block.attn_norm for block in dit.transformer_blocks] + [dit.norm_out]:
        require(
            type(norm.silu) is torch.nn.SiLU and not norm.silu.inplace,
            "Expected a non-mutating DiT time activation",
        )
        norm.silu.forward = reuse.silu
    for name, layer in dit.named_modules():
        if type(layer) is torch.nn.Linear and not name.endswith(
            (".to_q", ".to_k", ".to_v")
        ):
            layer.forward, _ = linear.frozen_linear(layer)
    torch.cuda.synchronize()
    source = m.hift.m_source.l_linear
    require(
        type(source) is torch.nn.Linear
        and not source.training
        and source.weight.shape == (1, 9),
        "Expected the HiFT harmonic source projection",
    )
    source.forward = MethodType(inplace.project, source)
    for layer in m.hift.modules():
        if isinstance(layer, Snake):
            layer.forward = MethodType(fusions.snake, layer)

    families, schemas = dispatch.install(capture=capture)
    topk_topp_sampler.apply_top_k_top_p = sampler.filter_logits
    print(
        f"R11: {len(dit.transformer_blocks)} DiT blocks, {materialized} HiFT weights, "
        f"{families} FlagGems entries, {schemas} acoustic schemas",
        flush=True,
    )
