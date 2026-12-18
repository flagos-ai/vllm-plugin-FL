# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Install optional GLM5Next policies once the worker has its device."""

import torch

from vllm_fl.dispatch.config import get_effective_config


def configure_glm5next(vllm_config):
    text = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    if getattr(text, "model_type", None) not in (
        "glm5_next",
        "glm5_next_text",
        "glm5_next_mtp",
    ):
        return
    profile = get_effective_config()
    if "C550" not in torch.cuda.get_device_name():
        if profile.get("sparse_mla", {}).get("indexer_query_cp"):
            raise NotImplementedError("Indexer query CP requires C550")
        return
    parallel = vllm_config.parallel_config
    if parallel.tensor_parallel_size != 8 or parallel.pipeline_parallel_size != 1:
        if profile.get("sparse_mla", {}).get("indexer_query_cp"):
            raise NotImplementedError("Indexer query CP requires TP8/PP1")
        return
    if "paged_mqa_logits" in profile.get("op_backends", {}):
        from .indexer import install

        install()
    if profile.get("native_eager_all_reduce", False):
        from . import pynccl_wrapper

        pynccl_wrapper.enable_native_eager()

    from .. import kernel_tuning
    from .glm5next_gates import install_glm5next_gates
    from .indexer_query_partition import configure_indexer_query_partition
    from .kda_metadata import install_kda_metadata_reuse

    kernel_tuning.configure_kernel_tuning()
    kernel_tuning.configure_kda_intra(vllm_config)
    kernel_tuning.configure_indexer_mqa(vllm_config)
    kernel_tuning.configure_paged_indexer(vllm_config)
    kernel_tuning.configure_mhc_projection(vllm_config)
    kernel_tuning.configure_scaled_int8_quant(vllm_config)
    configure_indexer_query_partition(vllm_config)
    install_kda_metadata_reuse(vllm_config)
    install_glm5next_gates(vllm_config)
