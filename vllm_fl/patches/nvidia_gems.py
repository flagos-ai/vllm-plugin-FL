# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA inference registration for the vLLM 0.36 CUDA stack."""

from functools import wraps

import torch


def configure_pointwise_codegen() -> None:
    """Use strided stores when Triton represents block pointers as aggregates."""
    from triton.language import core

    # FlagGems-vllm #2161 reads bptr.type.element_ty. Aggregate block
    # pointers lack that attribute. Use strided stores when the pointer
    # API is missing or has the aggregate representation.
    block_ptr = getattr(core, "_block_ptr", None)
    if callable(getattr(core, "make_block_ptr", None)) and not getattr(
        block_ptr, "__triton_aggregate__", False
    ):
        return

    from flaggems_vllm.utils.codegen_config_utils import get_codegen_config

    config = get_codegen_config()
    if getattr(config, "prefer_block_pointer", False):
        config.prefer_block_pointer = False


def _clone_scale_bytes(clone):
    # Triton 3.8 cannot bind E8M0 pointers. Clone the storage through the
    # same FlagGems kernel, without converting scales or changing their layout.
    @wraps(clone)
    def clone_with_scales(tensor, *args, **kwargs):
        if tensor.dtype == torch.float8_e8m0fnu:
            result = clone(tensor.view(torch.uint8), *args, **kwargs)
            return result.view(tensor.dtype)
        return clone(tensor, *args, **kwargs)

    return clone_with_scales


def inference_registrar(base):
    """Preserve CUDA kernels while letting Torch handle Autograd dispatch."""

    class NvidiaInferenceRegistrar(base):
        def register_impl(self, key, fn, extra_dispatch_keys=()):
            # AutogradCUDA precedes the FakeTensor Python key in Torch 2.14.
            # Installing a device implementation there dereferences fake data
            # while tracing (e.g. rotary sin and DeepGEMM pow.Scalar).
            specs = extra_dispatch_keys
            if len(specs) == 2 and callable(specs[1]):
                # FlagGems may supply index_backward as a single pair (#13061).
                specs = (specs,)
            keep = tuple(
                spec
                for spec in specs
                if not (spec[0] if isinstance(spec, tuple) else spec).startswith(
                    "Autograd"
                )
            )
            if key == "clone":
                fn = _clone_scale_bytes(fn)
            return super().register_impl(key, fn, keep)

    return NvidiaInferenceRegistrar
