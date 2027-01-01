# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Local TP8 shared experts retain activation groups and BF16 reduction order."""

import re

import torch
from torch import nn

from vllm.distributed import get_tp_group

from vllm_fl.dispatch import resolve_op

_SHARED_WEIGHT = re.compile(
    r"(.+\.ffn\.shared_experts)\.(w1|w3|down_proj|w2)\.(weight|weight_scale)$"
)


class LocalSharedExpert(nn.Module):
    def __init__(self, hidden, intermediate, device):
        super().__init__()
        if (hidden, intermediate) != (5120, 2304):
            raise ValueError(
                "local shared expert requires hidden=5120, intermediate=2304"
            )
        self.intermediate = intermediate
        self.quantize = resolve_op("dynamic_per_token_quant_int8")
        self.project = resolve_op("w8a8_scaled_mm")
        self.reduce_partials = resolve_op("shared_expert_sum")
        self.register_buffer(
            "up_weight",
            torch.empty(
                (2 * intermediate, hidden), device=device, dtype=torch.int8
            ).t(),
            persistent=False,
        )
        self.register_buffer(
            "down_groups",
            torch.empty(
                (8, hidden, intermediate // 8), device=device, dtype=torch.int8
            ),
            persistent=False,
        )
        self.register_buffer(
            "up_scale",
            torch.empty(2 * intermediate, dtype=torch.float32, device=device),
            persistent=False,
        )
        self.register_buffer(
            "down_scale",
            torch.empty(hidden, dtype=torch.float32, device=device),
            persistent=False,
        )
        self.loaded = set()

    def load_part(self, projection, kind, source):
        if projection == "w2":
            projection = "down_proj"
        if (projection, kind) in self.loaded:
            raise ValueError("duplicate shared expert weight or scale")
        if projection == "down_proj" and kind == "weight":
            dest = self.down_groups
            value = source.reshape(source.shape[0], 8, self.intermediate // 8).permute(
                1, 0, 2
            )
        elif projection == "down_proj":
            dest = self.down_scale
            value = source.reshape(-1)
        else:
            weight = kind == "weight"
            buf = self.up_weight if weight else self.up_scale
            dest = buf.narrow(
                -1, self.intermediate if projection == "w3" else 0, self.intermediate
            )
            value = source.t() if weight else source.reshape(-1)
        if dest.shape != value.shape or dest.dtype != value.dtype:
            raise ValueError("invalid shared expert replica weight or scale")
        dest.copy_(value)
        self.loaded.add((projection, kind))

    def forward(self, hidden, activation):
        if hidden.shape != (1024, 5120) or hidden.dtype != torch.bfloat16:
            raise ValueError(
                "shared expert replica expects BF16 [1024,5120] local rows"
            )
        q, scale = self.quantize(hidden.contiguous())
        up = self.project(
            q, self.up_weight, scale, self.up_scale, out_dtype=torch.bfloat16
        )
        # Quantize the original TP partitions independently. A single 2304-wide
        # scale would change the down projection and subsequent expert choices.
        mid = activation(up)
        q, scale = self.quantize(mid.reshape(8192, 288).contiguous())
        q = q.view(1024, 8, 288).transpose(0, 1).contiguous()
        scale = scale.reshape(1024, 8).t().contiguous()
        parts = [
            self.project(
                q[j],
                self.down_groups[j].t(),
                scale[j],
                self.down_scale,
                out_dtype=torch.bfloat16,
            )
            for j in range(8)
        ]
        return self.reduce_partials(parts, get_tp_group().rank_in_group)


def load_local_shared_weight(model, name, source):
    match = _SHARED_WEIGHT.fullmatch(name)
    if match is None:
        return
    path, projection, kind = match.groups()
    layer = model.get_submodule(path)
    if not hasattr(layer, "local_replica"):
        layer.local_replica = LocalSharedExpert(
            model.config.hidden_size,
            model.config.moe_intermediate_size,
            layer.down_proj.weight.device,
        )
    layer.local_replica.load_part(projection, kind, source)


def local_replica(runner):
    if runner._shared_experts is None:
        return None
    return getattr(runner._shared_experts._layer, "local_replica", None)


def owner_logits(gate, hidden):
    """Use the full-sized router GEMM while retaining this rank's rows only."""
    rows, width = hidden.shape
    start = get_tp_group().rank_in_group * rows
    padded = hidden.new_zeros((rows * 8, width))
    padded.narrow(0, start, rows).copy_(hidden)
    logits, bias = gate(padded)
    return logits.narrow(0, start, rows), bias
