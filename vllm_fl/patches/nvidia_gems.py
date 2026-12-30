# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA inference registration for the vLLM 0.36 CUDA stack."""

from functools import wraps

import torch


def configure_pointwise_codegen() -> None:
    """Use strided stores when Triton represents block pointers as aggregates."""
    from triton.language import core

    # Use strided stores when bptr.type.element_ty is unavailable.
    # https://github.com/flagos-ai/FlagGems-vllm/issues/2161
    block_ptr = getattr(core, "_block_ptr", None)
    # A factory alone does not establish the legacy element type contract.
    if (
        callable(getattr(core, "make_block_ptr", None))
        and block_ptr is not None
        and not getattr(block_ptr, "__triton_aggregate__", False)
    ):
        return

    from flaggems_vllm.utils.codegen_config_utils import get_codegen_config

    config = get_codegen_config()
    if getattr(config, "prefer_block_pointer", False):
        config.prefer_block_pointer = False


def _clone_scale_bytes(clone):
    # Triton 3.8 cannot bind E8M0 pointers. Clone raw bytes with FlagGems
    # to preserve the scale bits and layout without a numeric conversion.
    # https://github.com/flagos-ai/FlagGems/issues/13062
    # https://github.com/flagos-ai/FlagTree/issues/2115
    @wraps(clone)
    def clone_with_scales(tensor, *args, **kwargs):
        if tensor.dtype == torch.float8_e8m0fnu:
            result = clone(tensor.view(torch.uint8), *args, **kwargs)
            return result.view(tensor.dtype)
        return clone(tensor, *args, **kwargs)

    return clone_with_scales


def inference_registrar(base, *, worker=None):
    """Preserve CUDA kernels while letting Torch handle Autograd dispatch."""

    from vllm_fl.patches.qwen4_vision_norm import vision_norm_patch

    patch_norm = vision_norm_patch(worker)

    class NvidiaInferenceRegistrar(base):
        def register_impl(self, key, fn, extra_dispatch_keys=()):
            specs = extra_dispatch_keys
            if len(specs) == 2 and callable(specs[1]):
                # Wrap a single index_backward pair so its callable is not a key.
                # https://github.com/flagos-ai/FlagGems/issues/13061
                specs = (specs,)
            # Keep AutogradCUDA with Torch so sin and pow.Scalar tracing
            # reaches FakeTensor dispatch before any device kernel runs.
            # https://github.com/flagos-ai/FlagGems/issues/13063
            keep = tuple(
                spec
                for spec in specs
                if not (spec[0] if isinstance(spec, tuple) else spec).startswith(
                    "Autograd"
                )
            )
            if key == "clone":
                fn = _clone_scale_bytes(fn)
            elif key == "native_layer_norm" and patch_norm is not None:
                fn = patch_norm(fn)
            return super().register_impl(key, fn, keep)

    return NvidiaInferenceRegistrar
