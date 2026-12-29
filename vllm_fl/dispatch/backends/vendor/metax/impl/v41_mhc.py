# SPDX-License-Identifier: Apache-2.0
"""C550 mHC provider with the public delayed-pre contract.

The native FP32-weight projection uses TF32 arithmetic. Its coefficient error
was explicitly accepted for this model; it does not change stored weights.
Unsupported layouts select FlagGems before launching any native computation.
"""

import inspect

import torch

from vllm_fl.models.deepseek_v41.metax_tuning import (
    use_native_mhc_post,
    use_native_mhc_pre,
    use_tf32_mhc_projection,
)


def is_available(hardware_available):
    if not hardware_available():
        return False
    try:
        import deep_gemm
        from mcoplib import mhc, op

        parameters = inspect.signature(mhc.mhc_pre).parameters
        return (
            callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None))
            and callable(getattr(op, "mhc_pre_big_fuse_out", None))
            and callable(getattr(op, "mhc_post_cuda", None))
            and callable(getattr(mhc, "mhc_post", None))
            and {"pre_mix_in", "pre_mix_out", "norm_weight", "norm_eps"}
            <= parameters.keys()
        )
    except Exception:
        # Optional wheels may be present with an incompatible extension ABI.
        return False


def _tensor(tensor, shape, dtype, device):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.shape == shape
        and tensor.dtype == dtype
        and tensor.device == device
        and tensor.is_contiguous()
    )


def _residual_supported(residual):
    return (
        residual.is_cuda
        and residual.ndim == 3
        and residual.shape[1:] == (4, 5120)
        and residual.dtype == torch.bfloat16
        and residual.is_contiguous()
        and torch.cuda.get_device_name(residual.device).replace(" ", "_")
        == "MetaX_C550"
    )


def mhc_pre_delayed(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    pre_mix=None,
    x=None,
    norm_weight=None,
    norm_eps=1e-6,
):
    n, device = residual.shape[0], residual.device
    compatible = (
        _residual_supported(residual)
        and x is None
        and sinkhorn_repeat == 20
        and _tensor(fn, (24, 20480), torch.float32, device)
        and _tensor(hc_scale, (3,), torch.float32, device)
        and _tensor(hc_base, (24,), torch.float32, device)
        and _tensor(pre_mix, (n, 4), torch.float32, device)
        and _tensor(norm_weight, (5120,), torch.bfloat16, device)
        and norm_eps is not None
    )
    if compatible and use_native_mhc_pre(n):
        from mcoplib.mhc import mhc_pre

        next_pre = torch.empty_like(pre_mix)
        post, comb, value = mhc_pre(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix_in=pre_mix,
            pre_mix_out=next_pre,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )
        return post, comb, value, next_pre

    # Native None-pre uses [1,0,0,0]; the public API uses the current pre-mix.
    # Retain the public first-layer and custom-projection semantics exactly.
    from flaggems_vllm import mhc_pre_delayed as fallback

    projection = (
        {"projection_precision": "tf32"}
        if compatible and use_tf32_mhc_projection(n)
        else {}
    )
    return fallback(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix=pre_mix,
        x=x,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        **projection,
    )


def mhc_post(x, residual, post_layer_mix, comb_res_mix):
    n, device = residual.shape[0], residual.device
    if (
        _residual_supported(residual)
        and use_native_mhc_post(n)
        and _tensor(x, (n, 5120), torch.bfloat16, device)
        and (
            _tensor(post_layer_mix, (n, 4, 1), torch.float32, device)
            or _tensor(post_layer_mix, (n, 4), torch.float32, device)
        )
        and _tensor(comb_res_mix, (n, 4, 4), torch.float32, device)
    ):
        from mcoplib.mhc import mhc_post as native

        return native(x, residual, post_layer_mix, comb_res_mix)

    from flaggems_vllm import mhc_post as fallback

    return fallback(x, residual, post_layer_mix, comb_res_mix)
