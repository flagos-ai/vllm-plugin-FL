# SPDX-License-Identifier: Apache-2.0
"""Opt-in MetaX MiMo W8A8 adapter for an offline TP8 expert weight bank."""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import init_logger

from .mimo_mxfp4 import MetaXMiMoMxfp4MoEMethod

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import RoutedExperts, SharedExperts
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

logger = init_logger("vllm.vllm_fl.quantization.mimo_int8")
_FORMAT = "mimo-symmetric-per-channel-int8-bf16-reference-v1"
_LAYOUT = {
    "w13": ((256, 512, 4096), "int8", "w13_weight"),
    "w2": ((256, 4096, 256), "int8", "w2_weight"),
    "s13": ((256, 512, 1), "float32", "w13_weight_scale"),
    "s2": ((256, 4096, 1), "float32", "w2_weight_scale"),
}


@lru_cache(maxsize=None)
def _validate_bank(bank: Path, model: Path) -> None:
    manifest = json.loads((bank / "manifest.json").read_text())
    index = model / "model.safetensors.index.json"
    expected_layout = {
        key: {"shape": list(shape), "dtype": dtype}
        for key, (shape, dtype, _) in _LAYOUT.items()
    }
    if (
        manifest.get("format") != _FORMAT
        or manifest.get("checkpoint_index_sha256") != hashlib.sha256(index.read_bytes()).hexdigest()
        or manifest.get("tensor_parallel_size") != 8
        or manifest.get("layers") != list(range(1, 48))
        or manifest.get("layout") != expected_layout
    ):
        raise ValueError(f"MiMo W8A8 expert bank {bank} does not match checkpoint {model}.")


def _accept_packed_source(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    weight_name: str,
    shard_id: str,
    expert_id: int,
    return_success: bool = False,
) -> bool | None:
    # Keep the checkpoint loader's parameter discovery intact. The actual data
    # comes from the validated offline bank during process_weights_after_loading.
    if (
        not param.is_meta
        or loaded_weight.dtype != torch.uint8
        or loaded_weight.ndim != 2
        or shard_id not in ("w1", "w2", "w3")
        or not 0 <= expert_id < 256
    ):
        raise ValueError(f"Unexpected packed source tensor for MiMo W8A8: {weight_name}")
    return True if return_success else None


class MetaXMiMoInt8MoEMethod(MetaXMiMoMxfp4MoEMethod):
    """Load only the INT8 expert allocation and delegate the GPU math to FGV."""

    def __init__(self, moe: FusedMoEConfig) -> None:
        super().__init__(moe)
        if moe.moe_parallel_config.tp_size != 8 or moe.in_dtype != torch.bfloat16:
            raise NotImplementedError("MetaX MiMo W8A8 requires TP=8 and BF16 activations.")
        self._handles = None

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        if (num_experts, hidden_size, intermediate_size_per_partition) != (256, 4096, 256):
            raise NotImplementedError("Unsupported MiMo W8A8 expert weight shape.")
        extra_weight_attrs["weight_loader"] = _accept_packed_source
        # Allocate shape-only placeholders so no GPU ever holds both weight formats.
        with torch.device("meta"):
            super().create_weights(
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        from vllm_fl.dispatch import resolve_op
        from vllm_fl.models.mimo_v2.prefill import create_prefill

        prepare_mimo_w8a8 = resolve_op("mimo_prepare_w8a8")
        mimo_w8a8_moe = resolve_op("mimo_w8a8_forward")
        self._prefill = create_prefill()

        bank = Path(os.environ["FLAGGEMS_VLLM_MOE_INT8_WEIGHTS"]).resolve()
        model = Path(get_current_vllm_config().model_config.model).resolve()
        _validate_bank(bank, model)
        match = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$", layer.layer_name)
        if not match or not 1 <= int(match[1]) <= 47:
            raise ValueError(f"Unexpected MiMo W8A8 layer name: {layer.layer_name}")
        rank = get_tensor_model_parallel_rank()
        shard = bank / f"l{int(match[1]):02d}" / f"r{rank}"
        device = torch.device("cuda", torch.cuda.current_device())
        for key, (shape, dtype, attr) in _LAYOUT.items():
            path = shard / f"{key}.npy"
            array = np.load(path, mmap_mode="c", allow_pickle=False)
            if array.shape != shape or array.dtype.name != dtype or not array.flags.c_contiguous:
                raise ValueError(f"Incompatible MiMo W8A8 tensor: {path}")
            value = torch.from_numpy(array).to(device)
            setattr(layer, attr, torch.nn.Parameter(value, requires_grad=False))

        from vllm_fl.models.mimo_v2.prefill import handles_for
        self._handles = handles_for(device, prepare_mimo_w8a8)
        self._kernel = mimo_w8a8_moe
        logger.info("Loaded MiMo W8A8 expert tensors for %s TP rank %d", layer.layer_name, rank)

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        if shared_experts is not None or layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "MetaX MiMo W8A8 supports routed experts with output-side routing weights."
            )
        if self._kernel is None or self._handles is None:
            raise RuntimeError("MetaX MiMo W8A8 weights have not completed loading.")
        return self._kernel(
            x.contiguous(),
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_weights.contiguous(),
            topk_ids.contiguous(),
            self._handles,
            prefill=self._prefill,
        )
