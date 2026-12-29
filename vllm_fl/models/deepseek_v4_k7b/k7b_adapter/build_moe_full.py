# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Bundle transformer and isolated-container installer for both R1 MoE projections."""

from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("vllm_metax/model_executor/layers/fused_moe")
EXPERT = ROOT / "experts/triton_moe.py"
SOURCE_SHA = "56f992a578566afca786a55839c9ea99a9ae38943a7b6f73915498127a5e71b7"
PATCHED_SHA = "b699a4df4516e3919ad8f949e8c18ca3875e44cf5daf4c59178405dad9e6fa05"
ROUTING_SHA = "e7515792d4b36cf9b3382d4817f2cdaa813d51868c0749d97e9be26eb11186f0"


def verify(data, expected, name):
    actual = sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected {name} SHA256 {actual}, expected {expected}")


def guard(stage):
    # The modular path passes filter_expert=True even without a map. Check the
    # actual expert_map and preserve both native closures verbatim on a miss.
    arg, weight, output, scale, top, weighted, index = {
        "w13": (
            "hidden_states",
            "w1",
            "intermediate_cache1",
            "input_scale",
            "top_k_num",
            "False",
            0,
        ),
        "w2": (
            "qintermediate_cache2",
            "w2",
            "intermediate_cache3",
            "a2q_scale",
            "1",
            "not apply_router_weight_on_input",
            1,
        ),
    }[stage]
    return f"""            if (
                1 <= num_tokens <= 1024 and top_k_num == 6
                and global_num_experts == E == 384
                and self.quant_config.use_int8_w8a8
                and mx_envs.MACA_VLLM_ENABLE_MCTLASS_FUSED_MOE
                and self.block_shape is None and lora_context is None
                and expert_map is None and not apply_router_weight_on_input
                and sorted_token_ids is not None
            ):
                from dsv4_moe_full import try_moe
                if try_moe(
                    {arg}, {weight}, {output}, {scale},
                    self.{weight}_scale, self.{weight}_bias, topk_weights,
                    sorted_token_ids, expert_ids, num_tokens_post_padded,
                    sorted_token_ids.numel(), {top}, {weighted},
                    tile_m=staged_configs[{index}]["BLOCK_SIZE_M"],
                    has_expert_map=expert_map is not None,
                ):
                    return
"""


def overlay(source):
    verify(source, SOURCE_SHA, EXPERT)
    text = source.decode()
    for stage in ("w13", "w2"):
        anchor = f"        def _base_{stage}_fn():\n"
        if text.count(anchor + "            invoke_fused_moe_triton_kernel(\n") != 1:
            raise ValueError(f"Missing unique {stage} dispatch")
        text = text.replace(anchor, anchor + guard(stage), 1)
    patched = text.encode()
    verify(patched, PATCHED_SHA, "patched TritonExperts")
    compile(patched, str(EXPERT), "exec")
    return patched
