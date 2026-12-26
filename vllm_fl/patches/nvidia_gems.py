# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA inference registration for the vLLM 0.36 CUDA stack."""

from functools import wraps
from importlib.metadata import version

import torch
from packaging.version import Version


def configure_pointwise_codegen() -> None:
    """Select the provider's strided pointwise kernels on Triton 3.8."""
    import triton

    if Version(triton.__version__).release[:2] < (3, 8):
        return
    if version("flaggems-vllm") != "0.3.0.dev1":
        return

    # FlagGems-vllm ced601d's generated block-pointer store accesses
    # bptr.type.element_ty, removed when 3.8 introduced aggregate types.
    # The provider shares this configuration across its pointwise kernels.
    # This leaves FlagGems' own code generator and Triton untouched.
    from flaggems_vllm.utils.codegen_config_utils import get_codegen_config

    get_codegen_config().prefer_block_pointer = False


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
                # FlagGems bc97c4f supplies index_backward as a single pair.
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
