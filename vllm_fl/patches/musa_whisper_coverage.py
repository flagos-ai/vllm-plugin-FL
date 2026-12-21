# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Route selected Whisper call sites through dispatch to FlagGems on MUSA.

The global ATen whitelist is intentionally not used for ``add``,
``native_layer_norm`` and encoder SDPA. Registering those operators globally
adds a Python dispatch wrapper to every hot-path call (including Inductor's
fused decoder graph), which can cost more than the kernels themselves.

Instead this patch keeps the vendored vLLM control flow and installs only
model- and platform-scoped routes for Whisper on MUSA:

* the encoder positional-embedding add (one broadcast add per request);
* the encoder layer-0 ``out_proj`` projection (fixed M=1500, N=1280, K=1280);
* the final encoder LayerNorm (one call per encoder batch);
* encoder attention for batch size 1 (a small, rare encoder batch).
* ``FlashAttnVarlenFunc`` calls, including paged decode attention, through the
  MUSA FA2 varlen override. This override is installed only for a Whisper
  worker and returns ``_UNHANDLED`` for unsupported shapes.

The original ATen operator is still issued, so profiler traces retain the
``aten::`` parent event while the child device kernel is the real FlagGems or
FlagGems-vllm implementation. Each call-site route uses ``CachedOp`` over the
unified dispatch layer, participating in policy refresh, manager warmup and
IO-dump hooks while invoking the selected backend directly on the hot path.
"""

from __future__ import annotations

import contextlib
import functools
from collections.abc import Callable
from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.logger import init_logger

from vllm_fl.dispatch import CachedOp

logger = init_logger(__name__)

_PATCH_MARK = "_vllm_fl_whisper_coverage_patch"
_MISSING = object()
_varlen_routes_logged: set[tuple[bool, bool]] = set()
_varlen_fallback_logged: set[str] = set()

# Positional order of flash_attn_interface.flash_attn_varlen_func after the
# MUSA wrapper removes FA3-only arguments. The vendor signature has no
# dropout_p argument; Whisper always runs with dropout disabled.
_VENDOR_VARLEN_ARGS = (
    "q",
    "k",
    "v",
    "cu_seqlens_q",
    "cu_seqlens_k",
    "max_seqlen_q",
    "max_seqlen_k",
    "seqused_q",
    "seqused_k",
    "page_table",
    "block_table",
    "softmax_scale",
    "causal",
    "qv",
    "q_descale",
    "k_descale",
    "v_descale",
    "window_size",
    "attention_chunk",
    "softcap",
    "scheduler_metadata",
    "num_splits",
    "pack_gqa",
    "deterministic",
    "sm_margin",
    "return_attn_probs",
    "return_softmax_lse",
    "sinks",
    "s_aux",
    "cp_world_size",
    "cp_rank",
    "cp_tot_seqused_k",
    "out",
)


def _torch_op(name: str) -> Any:
    op = torch.ops.aten
    for part in name.split("."):
        op = getattr(op, part)
    return op


_WHISPER_DISPATCH_OPS: dict[str, CachedOp] = {
    name: CachedOp(name, retry_on_error=False)
    for name in (
        "whisper_encoder_add",
        "whisper_encoder_addmm",
        "whisper_encoder_layer_norm",
        "whisper_encoder_sdpa",
        "whisper_flash_attn_varlen",
    )
}


def _dispatch_call(op_name: str, *args, **kwargs):
    """Invoke one dispatch-selected Whisper specialization.

    ``CachedOp`` resolves through unified dispatch, refreshes on manager or
    policy epoch changes, participates in ``warmup_cached_ops()`` and honors
    IO-dump hooks. ``retry_on_error=False`` preserves direct error propagation
    after execution starts (B4).
    """
    return _WHISPER_DISPATCH_OPS[op_name](*args, **kwargs)


def _musa_sdpa_op_available() -> bool:
    try:
        op = _torch_op("_scaled_dot_product_attention_flash_musa.default")
    except (AttributeError, RuntimeError):
        return False
    return callable(op)


class _SingleOpDispatchMode(TorchDispatchMode):
    """Intercept one ATen overload and execute a FlagGems implementation."""

    def __init__(
        self,
        target: Any,
        predicate: Callable[[tuple[Any, ...], dict[str, Any]], bool],
        impl: Callable[[tuple[Any, ...], dict[str, Any]], Any],
    ) -> None:
        super().__init__()
        self._target = target
        self._predicate = predicate
        self._impl = impl

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs if kwargs is not None else {}
        if func is self._target and self._predicate(args, kwargs):
            return self._impl(args, kwargs)
        return func(*args, **kwargs)


def _is_musa_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "musa"


def _is_musa_half_tensor(value: Any) -> bool:
    return _is_musa_tensor(value) and value.dtype == torch.float16


class _PositionWeightSlice(torch.Tensor):
    """View of the position-embedding weight used only for the encoder add."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, data.requires_grad)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs if kwargs is not None else {}
        if (func is torch.Tensor.add or func is torch.add) and len(args) >= 2:
            alpha = kwargs.get("alpha", 1)
            left, right = args[:2]
            if (
                alpha == 1
                and _is_musa_half_tensor(left)
                and _is_musa_half_tensor(right)
                and left.device == right.device
            ):
                left = (
                    left.as_subclass(torch.Tensor)
                    if isinstance(left, _PositionWeightSlice)
                    else left
                )
                right = (
                    right.as_subclass(torch.Tensor)
                    if isinstance(right, _PositionWeightSlice)
                    else right
                )
                return _gems_add_via_dispatch(left, right)
        plain_args = tuple(
            arg.as_subclass(torch.Tensor)
            if isinstance(arg, _PositionWeightSlice)
            else arg
            for arg in args
        )
        return func(*plain_args, **kwargs)


class _PositionWeight(torch.Tensor):
    """Parameter-like tensor that returns scoped slices for the position add."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        tensor = torch.Tensor._make_subclass(cls, data, data.requires_grad)
        tensor._is_param = True
        return tensor

    def __getitem__(self, item):
        return _PositionWeightSlice(torch.Tensor.__getitem__(self, item))


def _install_encoder_position_weight_site(encoder) -> bool:
    embed_positions = getattr(encoder, "embed_positions", None)
    weight = getattr(embed_positions, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return False
    if isinstance(weight, _PositionWeight):
        return True

    position_weight = _PositionWeight(weight.detach())
    position_weight.requires_grad_(weight.requires_grad)
    embed_positions.weight = position_weight
    return True


def _gems_add_via_dispatch(
    self_tensor: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    """Issue aten.add once while routing the kernel through dispatch."""
    target = torch.ops.aten.add.Tensor

    def predicate(args, kwargs):
        if len(args) < 2:
            return False
        alpha = kwargs.get("alpha", args[2] if len(args) > 2 else 1)
        return (
            alpha == 1
            and _is_musa_half_tensor(args[0])
            and _is_musa_half_tensor(args[1])
            and args[0].device == args[1].device
        )

    with _SingleOpDispatchMode(target, predicate, _gems_add_impl):
        return target(self_tensor, other)


def _gems_add_impl(args, kwargs):
    """Dispatch the scoped positional add through FlagGems."""
    self_tensor, other = args[:2]
    alpha = kwargs.get("alpha", args[2] if len(args) > 2 else 1)
    # The encoder transposes conv output before the positional add. Materialize
    # that view once so the FlagGems elementwise kernel stays coalesced.
    if not self_tensor.is_contiguous():
        self_tensor = self_tensor.contiguous()
    return _dispatch_call(
        "whisper_encoder_add", self_tensor, other, alpha=alpha
    )


def _is_eligible_linear_addmm(input_tensor: Any, weight: Any, bias: Any) -> bool:
    input_shape = (
        tuple(input_tensor.shape) if isinstance(input_tensor, torch.Tensor) else None
    )
    return (
        _is_musa_half_tensor(input_tensor)
        and _is_musa_half_tensor(weight)
        and _is_musa_half_tensor(bias)
        and isinstance(input_tensor, torch.Tensor)
        and isinstance(weight, torch.Tensor)
        and isinstance(bias, torch.Tensor)
        and input_tensor.device == weight.device == bias.device
        and input_shape in ((1500, 1280), (1, 1500, 1280))
        and input_tensor.is_contiguous()
        and weight.shape == (1280, 1280)
        and weight.stride(1) == 1
        and bias.shape == (1280,)
    )


def _is_eligible_addmm_ops(args, kwargs) -> bool:
    if len(args) < 3 or len(args) > 5:
        return False
    if any(key not in ("beta", "alpha") for key in kwargs):
        return False
    bias, mat1, mat2 = args[:3]
    beta = kwargs.get("beta", args[3] if len(args) > 3 else 1)
    alpha = kwargs.get("alpha", args[4] if len(args) > 4 else 1)
    return (
        beta == 1
        and alpha == 1
        and _is_musa_half_tensor(bias)
        and _is_musa_half_tensor(mat1)
        and _is_musa_half_tensor(mat2)
        and isinstance(mat1, torch.Tensor)
        and isinstance(mat2, torch.Tensor)
        and isinstance(bias, torch.Tensor)
        and bias.device == mat1.device == mat2.device
        and mat1.shape == (1500, 1280)
        and mat1.is_contiguous()
        and mat2.shape == (1280, 1280)
        and (mat2.is_contiguous() or mat2.stride(0) == 1)
        and bias.shape == (1280,)
    )


def _gems_addmm_impl(args, kwargs):
    bias, mat1, mat2 = args[:3]
    beta = kwargs.get("beta", args[3] if len(args) > 3 else 1)
    alpha = kwargs.get("alpha", args[4] if len(args) > 4 else 1)
    return _dispatch_call(
        "whisper_encoder_addmm", bias, mat1, mat2, beta=beta, alpha=alpha
    )


class _LinearAddmmMode(TorchDispatchMode):
    """Route one fixed-shape encoder projection through FlagGems addmm."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs if kwargs is not None else {}
        if func is torch.ops.aten.linear.default:
            input_tensor = args[0] if args else kwargs.get("input")
            weight = args[1] if len(args) > 1 else kwargs.get("weight")
            bias = args[2] if len(args) > 2 else kwargs.get("bias")
            if _is_eligible_linear_addmm(input_tensor, weight, bias):
                output_shape = input_tensor.shape
                flat_input = input_tensor.reshape(-1, input_tensor.shape[-1])
                target = torch.ops.aten.addmm.default
                with _SingleOpDispatchMode(
                    target, _is_eligible_addmm_ops, _gems_addmm_impl
                ):
                    output = target(bias, flat_input, weight.t())
                if tuple(output.shape) != tuple(output_shape):
                    output = output.reshape(output_shape)
                return output
            return func(*args, **kwargs)
        if func is torch.ops.aten.addmm.default and _is_eligible_addmm_ops(
            args, kwargs
        ):
            return _gems_addmm_impl(args, kwargs)
        return func(*args, **kwargs)


def _install_encoder_addmm_site(encoder) -> bool:
    try:
        layers = encoder.layers
        if layers is None or len(layers) == 0:
            return False
        layer = layers[0]
        out_proj = layer.self_attn.out_proj
        original_forward = out_proj.forward
        if getattr(original_forward, _PATCH_MARK, False):
            return True

        @functools.wraps(original_forward)
        def wrapped_forward(input_):
            with _LinearAddmmMode():
                return original_forward(input_)

        setattr(wrapped_forward, _PATCH_MARK, True)
        out_proj.forward = wrapped_forward
        logger.info_once(
            "Enabled MUSA Whisper addmm call-site: encoder layer 0 out_proj "
            "(M=1500, N=1280, K=1280)"
        )
        return True
    except (AttributeError, IndexError, TypeError):
        return False


def _gems_layer_norm_forward(
    layer_norm: torch.nn.LayerNorm, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Run one nn.LayerNorm forward through the dispatch-backed native norm."""

    native_target = torch.ops.aten.native_layer_norm.default

    def predicate(args, kwargs):
        if not args or not _is_musa_half_tensor(args[0]):
            return False
        weight = args[2] if len(args) > 2 else kwargs.get("weight")
        bias = args[3] if len(args) > 3 else kwargs.get("bias")
        return (weight is None or weight.device == args[0].device) and (
            bias is None or bias.device == args[0].device
        )

    def impl(args, kwargs):
        input_tensor = args[0] if args else kwargs.get("input")
        normalized_shape = (
            args[1] if len(args) > 1 else kwargs.get("normalized_shape")
        )
        weight = args[2] if len(args) > 2 else kwargs.get("weight")
        bias = args[3] if len(args) > 3 else kwargs.get("bias")
        eps = args[4] if len(args) > 4 else kwargs.get("eps", 1e-5)
        return _dispatch_call(
            "whisper_encoder_layer_norm",
            input_tensor,
            tuple(normalized_shape),
            weight,
            bias,
            eps,
        )

    class LayerNormMode(TorchDispatchMode):
        """Handle both inference_mode's composite and eager native calls."""

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs if kwargs is not None else {}
            if func is torch.ops.aten.layer_norm.default:
                input_tensor = args[0] if args else kwargs.get("input")
                normalized_shape = (
                    args[1] if len(args) > 1 else kwargs.get("normalized_shape")
                )
                weight = args[2] if len(args) > 2 else kwargs.get("weight")
                bias = args[3] if len(args) > 3 else kwargs.get("bias")
                eps = args[4] if len(args) > 4 else kwargs.get("eps", 1e-5)
                if not _is_musa_half_tensor(input_tensor):
                    return func(*args, **kwargs)
                # Re-issue the native op under a fresh scoped mode so the
                # profiler keeps the aten::native_layer_norm parent event.
                with _SingleOpDispatchMode(native_target, predicate, impl):
                    output, _, _ = torch.ops.aten.native_layer_norm.default(
                        input_tensor,
                        normalized_shape,
                        weight,
                        bias,
                        eps,
                    )
                return output
            if func is native_target and predicate(args, kwargs):
                return impl(args, kwargs)
            return func(*args, **kwargs)

    with LayerNormMode():
        return torch.nn.functional.layer_norm(
            hidden_states,
            layer_norm.normalized_shape,
            layer_norm.weight,
            layer_norm.bias,
            layer_norm.eps,
        )


def _install_encoder_layer_norm_site(encoder) -> bool:
    """Route only this encoder instance's final LayerNorm through dispatch."""
    layer_norm = getattr(encoder, "layer_norm", None)
    if not isinstance(layer_norm, torch.nn.LayerNorm):
        return False
    original_forward = layer_norm.forward
    if getattr(original_forward, _PATCH_MARK, False):
        return True

    def wrapped_forward(hidden_states):
        return _gems_layer_norm_forward(layer_norm, hidden_states)

    setattr(wrapped_forward, _PATCH_MARK, True)
    layer_norm.forward = wrapped_forward
    return True


def _make_encoder_forward(original_forward):
    """Keep upstream WhisperEncoder.forward and scope only its position add."""

    @functools.wraps(original_forward)
    def forward(self, input_features):
        _install_encoder_position_weight_site(self)
        return original_forward(self, input_features)

    return forward


def _gems_sdpa_impl(args, kwargs):
    """Execute one encoder SDPA through the dispatch-backed attention route."""
    query, key, value = args[:3]
    attn_mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
    dropout_p = args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0)
    is_causal = args[5] if len(args) > 5 else kwargs.get("is_causal", False)
    return_debug_mask = (
        args[6] if len(args) > 6 else kwargs.get("return_debug_mask", False)
    )
    if return_debug_mask:
        raise ValueError("FlagGems SDPA path does not support return_debug_mask")
    scale = kwargs.get("scale", args[7] if len(args) > 7 else None)
    enable_gqa = kwargs.get("enable_gqa", query.shape[1] != key.shape[1])

    output, logsumexp = _dispatch_call(
        "whisper_encoder_sdpa",
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
    )
    # Preserve the aten::_scaled_dot_product_attention_flash_musa schema.
    # dropout is always 0 and return_debug_mask is false in Whisper inference.
    debug_mask = query.new_empty((0,), dtype=torch.float32)
    rng_state = query.new_empty((2,), dtype=torch.uint64)
    return output, logsumexp, debug_mask, rng_state


def _is_eligible_encoder_sdpa(args, kwargs) -> bool:
    if len(args) < 3:
        return False
    query, key, value = args[:3]
    attn_mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
    dropout_p = args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0)
    is_causal = args[5] if len(args) > 5 else kwargs.get("is_causal", False)
    return_debug_mask = (
        args[6] if len(args) > 6 else kwargs.get("return_debug_mask", False)
    )
    return (
        _is_musa_half_tensor(query)
        and _is_musa_half_tensor(key)
        and _is_musa_half_tensor(value)
        and query.device == key.device == value.device
        and query.shape[0] == 1
        and query.shape[1] == key.shape[1]
        and attn_mask is None
        and dropout_p == 0.0
        and not is_causal
        and not return_debug_mask
        and query.shape[-1] in (16, 32, 64, 128, 256)
    )


def _make_whisper_encoder_sdpa_forward(original_forward):
    """Patch only WhisperEncoderAttention._forward_sdpa."""

    @functools.wraps(original_forward)
    def forward(self, query, key, value, cu_seqlens=None):
        if (
            cu_seqlens is None
            and isinstance(query, torch.Tensor)
            and query.device.type == "musa"
            and query.dtype == torch.float16
            and query.shape[0] == 1
            and query.shape[1] == key.shape[1]
            and self.num_heads == self.num_kv_heads
        ):
            bsz, q_len = query.size()[:2]
            kv_len = key.size(1)
            is_reshaped = query.dim() != 4
            query_4d, key_4d, value_4d = self.view_qkv_to_4d(
                query, key, value, bsz, q_len, kv_len
            )
            # FlagGems SDPA expects BHSD.
            query_bhsd = query_4d.permute(0, 2, 1, 3)
            key_bhsd = key_4d.permute(0, 2, 1, 3)
            value_bhsd = value_4d.permute(0, 2, 1, 3)
            target = _torch_op("_scaled_dot_product_attention_flash_musa.default")
            with _SingleOpDispatchMode(
                target, _is_eligible_encoder_sdpa, _gems_sdpa_impl
            ):
                output, _, _, _ = target(
                    query_bhsd,
                    key_bhsd,
                    value_bhsd,
                    None,
                    0.0,
                    False,
                    False,
                    scale=self.scale,
                )
            output = output.permute(0, 2, 1, 3)
            if is_reshaped:
                output = output.reshape(bsz, q_len, -1)
            return output
        return original_forward(self, query, key, value, cu_seqlens)

    return forward


def _varlen_params(args, kwargs) -> dict[str, Any]:
    params = dict(zip(_VENDOR_VARLEN_ARGS, args))
    params.update(kwargs)
    return params


def _route_varlen_to_flaggems(*args, **kwargs):
    """Route supported Whisper varlen attention to FlagGems core."""
    from vllm_fl.patches import musa_flash_attn

    def fallback(reason: str):
        if reason not in _varlen_fallback_logged:
            _varlen_fallback_logged.add(reason)
            logger.warning(
                "MUSA Whisper FlashAttnVarlenFunc fallback to vendor: %s",
                reason,
            )
        return musa_flash_attn._UNHANDLED

    params = _varlen_params(args, kwargs)
    q = params.get("q")
    k = params.get("k")
    v = params.get("v")
    cu_q = params.get("cu_seqlens_q")
    cu_k = params.get("cu_seqlens_k")
    out = params.get("out")
    causal = params.get("causal", False)
    block_table = params.get("block_table")
    seqused_k = params.get("seqused_k")

    if not (_is_musa_half_tensor(q) and _is_musa_half_tensor(out)):
        return fallback("q/out are not FP16 MUSA tensors")
    if q.device != out.device:
        return fallback("q/out device mismatch")
    if q.ndim != 3 or q.shape != out.shape or q.shape[0] <= 0 or q.shape[1] <= 0:
        return fallback("q/out shape is unsupported")
    if q.shape[-1] not in (16, 32, 64, 128, 256):
        return fallback(f"head size {q.shape[-1]} is unsupported")
    if q.stride(-1) != 1 or out.stride(-1) != 1:
        return fallback("q/out head dimension is not contiguous")
    if not (
        isinstance(cu_q, torch.Tensor)
        and cu_q.device == q.device
        and cu_q.dtype == torch.int32
        and cu_q.ndim == 1
        and cu_q.numel() >= 2
        and cu_q.is_contiguous()
    ):
        return fallback("cu_seqlens_q is not a contiguous MUSA int32 vector")
    batch_size = cu_q.numel() - 1
    if not (_is_musa_half_tensor(k) and _is_musa_half_tensor(v)):
        return fallback("k/v are not FP16 MUSA tensors")
    if k.device != q.device or v.device != q.device:
        return fallback("k/v device mismatch")
    if k.shape and v.shape and k.stride() != v.stride():
        return fallback("k/v strides differ")
    if k.ndim not in (3, 4) or k.stride(-1) != 1 or v.stride(-1) != 1:
        return fallback("k/v rank or last-dimension stride is unsupported")

    if params.get("page_table") is not None or params.get("seqused_q") is not None:
        return fallback("page_table/seqused_q is unsupported")
    if params.get("qv") is not None:
        return fallback("q_v is unsupported")
    if params.get("alibi_slopes") is not None:
        return fallback("alibi_slopes is unsupported")
    # vLLM supplies unit FP32 descales even for unquantized FP16 on MUSA; the
    # FP16 q/k/v checks above ensure quantized paths fall back. The FlagGems
    # FP16 path deliberately drops those unit descales.
    descale_shape = (batch_size, k.shape[-2])
    if any(
        params.get(name) is not None
        and (
            not isinstance(params.get(name), torch.Tensor)
            or params.get(name).dtype != torch.float32
            or params.get(name).device != q.device
            or params.get(name).shape != descale_shape
        )
        for name in ("q_descale", "k_descale", "v_descale")
    ):
        return fallback("descale tensor contract is unsupported")
    if (
        params.get("scheduler_metadata") is not None
        or params.get("s_aux") is not None
        or params.get("sinks") is not None
    ):
        return fallback("scheduler metadata/sinks are unsupported")
    if (
        params.get("pack_gqa", False)
        or params.get("attention_chunk") not in (None, 0)
        or params.get("sm_margin") not in (None, 0)
        or params.get("num_splits") not in (None, 0)
    ):
        return fallback("pack_gqa/attention_chunk/sm_margin/num_splits is unsupported")
    if (
        params.get("cp_world_size") not in (None, 1)
        or params.get("cp_rank") not in (None, 0)
        or params.get("cp_tot_seqused_k") is not None
    ):
        return fallback("context parallel is unsupported")
    if params.get("return_attn_probs", False):
        return fallback("return_attn_probs is unsupported")
    if params.get("return_softmax_lse", False):
        return fallback("return_softmax_lse is unsupported")
    if params.get("dropout_p", 0.0) not in (0, 0.0):
        return fallback("dropout_p > 0 is unsupported")
    if params.get("softcap", 0.0) != 0.0:
        return fallback("softcap is unsupported")
    if params.get("window_size") not in (None, (-1, -1), [-1, -1]):
        return fallback("sliding window is unsupported")
    if not isinstance(causal, bool):
        return fallback("non-scalar causal is unsupported")
    max_q = params.get("max_seqlen_q")
    max_k = params.get("max_seqlen_k")
    if not (
        isinstance(max_q, int)
        and isinstance(max_k, int)
        and max_q > 0
        and max_k > 0
    ):
        return fallback("max_seqlen_q/max_seqlen_k are unsupported")

    paged = (
        isinstance(block_table, torch.Tensor)
        and block_table.device == q.device
        and block_table.dtype == torch.int32
        and block_table.ndim == 2
        and block_table.shape[0] == batch_size
        and block_table.shape[1] > 0
        and block_table.stride(1) == 1
        and isinstance(seqused_k, torch.Tensor)
        and seqused_k.device == q.device
        and seqused_k.dtype == torch.int32
        and seqused_k.ndim == 1
        and seqused_k.shape[0] == batch_size
        and seqused_k.is_contiguous()
        and cu_k is None
        and k.ndim == 4
        and v.ndim == 4
        and k.shape == v.shape
        and k.shape[0] > 0
        and k.shape[1] > 0
        # vLLM passes paged K/V as [blocks, block_size, num_kv_heads,
        # head_size]; Whisper uses MHA, so the KV-head dim equals q's heads.
        and k.shape[-2] == q.shape[1]
        and k.shape[-1] == q.shape[-1]
        and block_table.shape[1] * k.shape[1] >= max_k
    )
    non_paged = (
        block_table is None
        and seqused_k is None
        and isinstance(cu_k, torch.Tensor)
        and cu_k.device == q.device
        and cu_k.dtype == torch.int32
        and cu_k.ndim == 1
        and cu_k.numel() == batch_size + 1
        and cu_k.is_contiguous()
        and k.ndim == 3
        and v.ndim == 3
        and q.shape == k.shape == v.shape
    )
    if not (paged or non_paged):
        return fallback(
            "call does not match a supported paged or dense varlen layout "
            f"(q={tuple(q.shape)}, k={tuple(k.shape)}, batch={batch_size}, "
            f"max_q={max_q}, max_k={max_k})"
        )

    route_key = (paged, non_paged)
    if route_key not in _varlen_routes_logged:
        _varlen_routes_logged.add(route_key)
        logger.info(
            "Routing FlashAttnVarlenFunc through FlagGems core "
            "(paged=%s non_paged=%s batch=%d max_q=%d max_k=%d)",
            paged,
            non_paged,
            batch_size,
            max_q,
            max_k,
        )

    window_size = params.get("window_size")
    if window_size is not None:
        window_size = tuple(window_size)
    return _dispatch_call(
        "whisper_flash_attn_varlen",
        q=q,
        k=k,
        v=v,
        max_seqlen_q=max_q,
        cu_seqlens_q=cu_q,
        max_seqlen_k=max_k,
        cu_seqlens_k=cu_k if non_paged else None,
        seqused_k=seqused_k if paged else None,
        q_v=None,
        dropout_p=0.0,
        softmax_scale=params.get("softmax_scale"),
        causal=causal,
        window_size=window_size,
        softcap=0.0,
        alibi_slopes=None,
        deterministic=bool(params.get("deterministic", False)),
        return_attn_probs=False,
        block_table=block_table if paged else None,
        return_softmax_lse=bool(params.get("return_softmax_lse", False)),
        out=out,
        scheduler_metadata=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        s_aux=None,
        num_splits=0,
        cp_world_size=1,
        cp_rank=0,
        cp_tot_seqused_k=None,
        fa_version=2,
    )


def _is_whisper_model(vllm_config) -> bool:
    model_config = getattr(vllm_config, "model_config", None)
    hf_config = getattr(model_config, "hf_config", None)
    model_type = str(getattr(hf_config, "model_type", "")).lower()
    architectures = [
        str(name).lower() for name in (getattr(hf_config, "architectures", None) or [])
    ]
    return model_type == "whisper" or any("whisper" in name for name in architectures)


def maybe_apply_musa_whisper_coverage_patch(vllm_config) -> bool:
    """Install the call-site patch for Whisper on MUSA. Idempotent and atomic."""
    from vllm.platforms import current_platform

    if current_platform.device_type != "musa":
        return False
    if not _is_whisper_model(vllm_config):
        return False

    try:
        from vllm.model_executor.models import whisper
    except ImportError:
        return False

    encoder_cls = getattr(whisper, "WhisperEncoder", None)
    attention_cls = getattr(whisper, "WhisperEncoderAttention", None)
    if encoder_cls is None:
        return False
    current_sdpa = (
        getattr(attention_cls, "_forward_sdpa", None) if attention_cls else None
    )
    can_patch_sdpa = callable(current_sdpa) and _musa_sdpa_op_available()
    if not can_patch_sdpa:
        logger.warning_once(
            "MUSA Whisper SDPA coverage route is unavailable; keeping the "
            "standard Whisper SDPA path while installing the remaining routes."
        )

    try:
        from vllm_fl.patches import musa_flash_attn
    except ImportError:
        musa_flash_attn = None

    rollbacks = []

    def install_attr(obj, attr, value) -> None:
        original = getattr(obj, attr, _MISSING)
        setattr(obj, attr, value)

        def rollback() -> None:
            if original is _MISSING:
                with contextlib.suppress(AttributeError):
                    delattr(obj, attr)
            else:
                setattr(obj, attr, original)

        rollbacks.append(rollback)

    try:
        if not getattr(encoder_cls.__init__, _PATCH_MARK, False):
            original_init = encoder_cls.__init__

            @functools.wraps(original_init)
            def wrapped_init(self, *args, **kwargs):
                original_init(self, *args, **kwargs)
                _install_encoder_addmm_site(self)
                _install_encoder_layer_norm_site(self)
                _install_encoder_position_weight_site(self)

            setattr(wrapped_init, _PATCH_MARK, True)
            install_attr(encoder_cls, "__init__", wrapped_init)

        if not getattr(encoder_cls.forward, _PATCH_MARK, False):
            wrapped = _make_encoder_forward(encoder_cls.forward)
            setattr(wrapped, _PATCH_MARK, True)
            install_attr(encoder_cls, "forward", wrapped)

        if can_patch_sdpa and not getattr(current_sdpa, _PATCH_MARK, False):
            wrapped_sdpa = _make_whisper_encoder_sdpa_forward(current_sdpa)
            setattr(wrapped_sdpa, _PATCH_MARK, True)
            install_attr(attention_cls, "_forward_sdpa", wrapped_sdpa)

        if musa_flash_attn is not None:
            old_override = getattr(musa_flash_attn, "_varlen_override", None)
            if old_override is not _route_varlen_to_flaggems:
                musa_flash_attn.set_musa_varlen_override(_route_varlen_to_flaggems)

                def restore_varlen(module=musa_flash_attn, original=old_override):
                    module.set_musa_varlen_override(original)

                rollbacks.append(restore_varlen)

    except Exception:
        for rollback in reversed(rollbacks):
            rollback()
        raise

    logger.info_once(
        "Enabled MUSA Whisper call-site routing: encoder position add, "
        "encoder layer-0 out_proj addmm, final LayerNorm, supported varlen "
        "FlashAttnVarlenFunc, and batch-1 encoder SDPA=%s use FlagGems.",
        can_patch_sdpa,
    )
    return True


__all__ = ["maybe_apply_musa_whisper_coverage_patch"]
