# SPDX-License-Identifier: Apache-2.0
"""Single-sequence eager Qwen4 MoE text inference on Ascend."""

import re
from collections.abc import Iterable

import torch
from compressed_tensors.quantization import QuantizationArgs
from torch import nn
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextModel,
    Qwen4ExpTextRotaryEmbedding,
)

from vllm_fl.quantization.w8a8.int8_mode import is_dynamic_token_int8
from vllm_fl.quantization.w8a8.moe_experts import _ascend_w8a8_grouped_experts


class _Linear(nn.Module):
    def __init__(self, weight, scale):
        super().__init__()
        self.register_buffer("weight", weight.T.contiguous())
        self.register_buffer("scale", scale.flatten().bfloat16())

    def forward(self, x):
        import torch_npu

        q, sx = torch_npu.npu_dynamic_quant(x.flatten(0, -2).contiguous())
        y = torch_npu.npu_quant_matmul(
            q, self.weight, self.scale, pertoken_scale=sx, output_dtype=torch.bfloat16
        )
        return y.view(*x.shape[:-1], -1)


class _Experts(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        n, h, d = config.num_experts, config.hidden_size, config.moe_intermediate_size
        for name, out_dim, in_dim in (("w13", 2 * d, h), ("w2", h, d)):
            self.register_buffer(
                name, torch.empty(n, out_dim, in_dim, dtype=torch.int8, device=device)
            )
            self.register_buffer(
                name + "_scale",
                torch.empty(n, out_dim, 1, dtype=torch.float32, device=device),
            )

    def target(self, expert, proj, scale):
        weight = getattr(self, ("w2" if proj == "down_proj" else "w13") + scale)[expert]
        if proj == "down_proj":
            return weight
        return weight.chunk(2)[int(proj == "up_proj")]

    def forward(self, x, indices, weights):
        return _ascend_w8a8_grouped_experts(
            x.contiguous(),
            self.w13,
            self.w2,
            weights.contiguous(),
            indices.int().contiguous(),
            self.w13_scale,
            self.w2_scale,
            None,
            None,
            None,
            False,
        )


_EXPERT = re.compile(
    r"(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight(_scale)?"
)
_PLE = re.compile(r"(.*\.ngram_embedding)\.shard_(\d+)\.weight")


def _validate_recipe(quant):
    groups = quant.get("config_groups", {})
    if quant.get("format") != "int-quantized" or len(groups) != 1:
        raise ValueError("Expected one int-quantized W8A8 group")
    group = next(iter(groups.values()))
    weights = QuantizationArgs.model_validate(group["weights"])
    activations = group.get("input_activations")
    if (
        weights.num_bits != 8
        or weights.type != "int"
        or not weights.symmetric
        or weights.dynamic
        or weights.strategy != "channel"
        or not activations
        or not is_dynamic_token_int8(QuantizationArgs.model_validate(activations))
    ):
        raise ValueError(
            "Expected symmetric per-channel INT8 weights and dynamic per-token INT8 activations"
        )


class Qwen4MoeForConditionalGeneration(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        if (
            vllm_config.scheduler_config.max_num_seqs != 1
            or vllm_config.parallel_config.world_size != 1
            or not vllm_config.model_config.enforce_eager
            or vllm_config.cache_config.enable_prefix_caching
            or vllm_config.speculative_config is not None
        ):
            raise ValueError(
                "Qwen4 Ascend requires eager single-sequence execution, TP=PP=1, no prefix cache or speculation"
            )
        if (
            vllm_config.model_config.dtype != torch.bfloat16
            or vllm_config.model_config.quantization != "compressed-tensors"
        ):
            raise ValueError(
                "Qwen4 Ascend requires the FlagOS W8A8 checkpoint and bfloat16 activations"
            )
        _validate_recipe(vllm_config.model_config.hf_config.quantization_config)
        cfg = vllm_config.model_config.hf_config.text_config
        cfg._attn_implementation = "eager"
        self.config = cfg
        self.next_position = 0
        with torch.device("meta"):
            self.model = Qwen4ExpTextModel(cfg)
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.model.rotary_emb = Qwen4ExpTextRotaryEmbedding(cfg).to("npu")
        for layer in self.model.layers:
            layer.mlp.experts = _Experts(cfg, "npu")
        self.cache = None

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        loaded = set()
        scales = {}
        # The 40 GB n-gram table is split over multiple files. Keep it
        # resident on CPU, where the HF PLE layer performs its lookup.
        shard_rows = {}
        expected_experts = 0
        for module in self.modules():
            if isinstance(module, _Experts):
                expected_experts += 6 * module.w13.size(0)
        expert_count = 0
        for original, value in weights:
            if original.startswith(("model.visual.", "mtp.")):
                continue
            key = original.replace("model.language_model.", "model.", 1)
            if key in loaded:
                raise ValueError(f"Duplicate tensor {key}")
            loaded.add(key)
            if match := _EXPERT.fullmatch(key):
                path, i, proj, scale = match.groups()
                if i != str(int(i)):
                    raise ValueError(f"Invalid expert id {key}")
                target = self.get_submodule(path).target(int(i), proj, scale or "")
                expert_count += 1
                if target.shape != value.shape or target.dtype != value.dtype:
                    raise ValueError(f"Invalid tensor {key}")
                target.copy_(value)
            elif match := _PLE.fullmatch(key):
                path, i = match.groups()
                emb = self.get_submodule(path)
                rows = shard_rows.setdefault(path, value.size(0))
                if (
                    i != str(int(i))
                    or rows <= 0
                    or value.shape != (rows, emb.embedding_dim)
                    or (int(i) + 1) * rows > emb.num_embeddings
                    or value.dtype != torch.bfloat16
                ):
                    raise ValueError(f"Invalid n-gram shard {key}")
                if emb.weight.is_meta:
                    emb.weight = nn.Parameter(
                        torch.empty_like(emb.weight, device="cpu", dtype=value.dtype),
                        requires_grad=False,
                    )
                start = int(i) * value.size(0)
                emb.weight[start : start + rows].copy_(value)
            elif key.endswith(".weight_scale"):
                scales[key.removesuffix(".weight_scale")] = value.to("npu")
            else:
                path, _, leaf = key.rpartition(".")
                mod = self.get_submodule(path)
                param = getattr(mod, leaf)
                if param.shape != value.shape:
                    raise ValueError(
                        f"Unexpected shape {key} {value.shape} {param.shape}"
                    )
                data = value.to("npu")
                setattr(
                    mod,
                    leaf,
                    nn.Parameter(data, requires_grad=False)
                    if isinstance(param, nn.Parameter)
                    else data,
                )
        if expert_count != expected_experts:
            raise ValueError(
                f"Expected {expected_experts} expert weights/scales, got {expert_count}"
            )
        for path, rows in shard_rows.items():
            emb = self.get_submodule(path)
            if emb.num_embeddings % rows or any(
                f"{path}.shard_{i}.weight" not in loaded
                for i in range(emb.num_embeddings // rows)
            ):
                raise ValueError(f"Incomplete n-gram embedding {path}")
        for path, scale in scales.items():
            mod = self.get_submodule(path)
            if (
                not isinstance(mod, nn.Linear)
                or mod.bias is not None
                or mod.weight.is_meta
                or mod.weight.dtype != torch.int8
                or scale.dtype != torch.float32
                or scale.shape != (mod.out_features, 1)
            ):
                raise ValueError(f"Invalid W8A8 linear {path}")
            self.set_submodule(path, _Linear(mod.weight, scale))
        missing = [k for k, v in self.state_dict().items() if v.is_meta]
        if missing:
            raise ValueError(f"Missing {missing[:5]}")
        if any(p.dtype == torch.int8 for p in self.parameters()):
            raise ValueError("INT8 weight without a matching scale")
        return set(dict(self.named_parameters()))

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        # With one active sequence and no prefix caching, every request
        # starts at zero. Refuse discontinuities instead of reusing stale KV.
        if inputs_embeds is not None or input_ids is None:
            raise ValueError("Qwen4 Ascend requires text token IDs")
        start = positions.flatten()[0].item()
        if start == 0:
            self.cache = None
        elif start != self.next_position:
            raise ValueError("Unexpected Qwen4 cache position")
        out = self.model(
            input_ids.long().view(1, -1), past_key_values=self.cache, use_cache=True
        )
        self.cache = out.past_key_values
        self.next_position = start + input_ids.numel()
        return out.last_hidden_state.squeeze(0)

    def embed_input_ids(self, input_ids):
        return self.model.embed_tokens(input_ids)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)
