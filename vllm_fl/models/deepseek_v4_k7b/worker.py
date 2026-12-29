# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 FlagOS Contributors
"""Worker lifecycle for the four-stage MetaX model."""

import json
import logging
import os
from functools import wraps
from hashlib import sha256
from pathlib import Path

GROUPS = (
    "aten",
    "gather",
    "route",
    "align",
    "quant",
    "norm",
    "topk",
    "vocab",
    "swiglu",
    "dense",
    "metadata",
    "mhc_post",
    "indexer",
    "mhc_mix",
    "mhc_projection",
    "device_copy",
    "mixed_mm",
    "repeat_indices",
    "moe_sum",
    "serving_mm",
    "sub_out",
    "pointwise_fast",
    "serving_tuners",
    "cpp_dispatch",
)


def check_runtime() -> None:
    """A stock runner would silently skip the per-worker registration."""
    import vllm_metax

    import vllm

    root = Path(os.environ["FL_DSV4_K7B_ROOT"]).resolve()
    for module in (vllm, vllm_metax):
        if Path(module.__file__).resolve().parent != root / module.__name__:
            raise RuntimeError(f"Expected isolated {module.__name__} in {root}")


def register_components():
    """Register FL hooks while retaining the image's W8A8 linear/MoE providers."""
    from importlib import import_module

    from vllm.model_executor.kernels.linear import _POSSIBLE_INT8_KERNELS
    from vllm.platforms import PlatformEnum

    from vllm_fl import register_model

    oracle = import_module("vllm.model_executor.layers.fused_moe.oracle.int8")
    scheme = import_module(
        "vllm.model_executor.layers.quantization.compressed_tensors."
        "compressed_tensors_moe.compressed_tensors_moe_w8a8_int8"
    )
    selectors = oracle.select_int8_moe_backend, scheme.select_int8_moe_backend
    providers = _POSSIBLE_INT8_KERNELS.get(PlatformEnum.OOT)
    original = None if providers is None else list(providers)
    try:
        register_model()
    finally:
        if original is None:
            _POSSIBLE_INT8_KERNELS.pop(PlatformEnum.OOT, None)
        else:
            _POSSIBLE_INT8_KERNELS[PlatformEnum.OOT] = original
        oracle.select_int8_moe_backend, scheme.select_int8_moe_backend = selectors


def after_load(load_model):
    """Run once after native W8A8 weights and before any graph is captured."""

    @wraps(load_model)
    def initialize(self, *args, **kwargs):
        import torch.distributed as dist

        check_runtime()
        if not dist.is_initialized() or dist.get_world_size() != 32:
            raise RuntimeError("K7b requires a 32-rank process group")
        if self.model_config.hf_config.architectures != ["DeepseekV4ForCausalLM"]:
            raise ValueError("K7b requires the native DeepSeek-V4 architecture")
        result = load_model(self, *args, **kwargs)
        import dsv4_candidate
        from vllm_metax.models.deepseek_v4.metax import flashmla

        if dsv4_candidate._INSTALLED is not None:
            raise RuntimeError("K7b operator registration ran twice")
        dsv4_candidate.install(GROUPS)
        if dsv4_candidate._INSTALLED != GROUPS:
            raise RuntimeError("Incomplete K7b operator installation")
        if (
            flashmla.compute_global_topk_indices_and_lens.__module__
            != "guarded_global_indices"
        ):
            raise RuntimeError("Missing sparse-index compaction")
        registration = os.environ.get("FL_DSV4_RANKS")
        if registration:
            root = Path(os.environ["FL_DSV4_K7B_ROOT"])
            files = [
                root / "vllm/v1/core/sched/scheduler.py",
                root / "vllm/v1/worker/gpu_model_runner.py",
                root / "vllm_metax/model_executor/kernels/mhc/tilelang.py",
                root / "vllm_metax/models/deepseek_v4/metax/flashmla.py",
            ]
            record = {
                "rank": dist.get_rank(),
                "world_size": dist.get_world_size(),
                "pid": os.getpid(),
                "groups": list(GROUPS),
                "profile": os.environ["FL_DSV4_PROFILE"],
                "source_sha256": {
                    str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
                    for p in files
                },
            }
            path = Path(registration) / f"rank-{dist.get_rank():02d}.json"
            with path.open("x") as out:
                json.dump(record, out, sort_keys=True)
        logging.getLogger(__name__).info(
            "K7b rank %s installed %s operator groups", dist.get_rank(), len(GROUPS)
        )
        return result

    return initialize
