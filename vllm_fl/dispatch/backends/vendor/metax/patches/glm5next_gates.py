# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
"""Use vLLM CustomOp's OOT path only on the GLM5Next text module aliases."""

from contextlib import ExitStack

import torch

from vllm.logger import init_logger

from vllm_fl.dispatch import resolve_op
from vllm_fl.dispatch.manager import get_default_manager
from vllm_fl.dispatch.policy import get_policy
from vllm_fl.dispatch.types import match_token

logger = init_logger(__name__)


def _selected(name):
    manager = get_default_manager()
    manager.ensure_initialized()
    policy = get_policy()
    order = policy.get_per_op_order(name)
    impl = manager.registry.get_implementation(name, "default.flagos")
    if not (
        order
        and impl is not None
        and any(match_token(impl, token) for token in order)
        and impl.is_available()
    ):
        return None
    return resolve_op(name)


def _kda_class(base, op):
    class MacaKDAGate(base):
        def forward_oot(
            self, x, g, residual=None, prenorm=False, residual_in_fp32=False
        ):
            if (
                self.activation == "sigmoid"
                and self.bias is None
                and residual is None
                and not prenorm
                and not residual_in_fp32
                and not torch.is_grad_enabled()
                and x.ndim == 4
                and x.shape[0] == 1
                and x.shape[1] > 0
                and x.numel() <= 2**31 - 1
                and x.shape[2:] == (8, 128)
                and g.shape == x.shape[1:]
                and self.weight is not None
                and self.weight.shape == (128,)
                and x.device.type == "cuda"
                and x.device == g.device == self.weight.device
                and x.dtype == g.dtype == self.weight.dtype == torch.bfloat16
                and x.is_contiguous()
                and g.is_contiguous()
                and self.weight.is_contiguous()
                and isinstance(self.eps, float)
            ):
                return op(x, g, rms_weight=self.weight, rms_eps=self.eps)
            return super().forward_oot(x, g, residual, prenorm, residual_in_fp32)

    MacaKDAGate._metax_gate_base = base
    return MacaKDAGate


def _swiglu_class(base, op):
    class MacaClampedSiLU(base):
        def forward_oot(self, x):
            if (
                self.alpha == 1.0
                and self.beta == 0.0
                and self.swiglu_limit == 10.0
                and not torch.is_grad_enabled()
                and x.ndim == 2
                and x.shape[0] > 0
                and x.numel() <= 2**31 - 1
                and x.shape[1] in (512, 3072)
                and x.device.type == "cuda"
                and x.dtype == torch.bfloat16
                and x.is_contiguous()
            ):
                gate, up = x.chunk(2, dim=-1)
                return op(gate, up, self.swiglu_limit)
            return super().forward_oot(x)

    MacaClampedSiLU._metax_gate_base = base
    return MacaClampedSiLU


def install_glm5next_gates(config):
    text = getattr(getattr(config, "model_config", None), "hf_text_config", None)
    tp = getattr(config, "parallel_config", None)
    if (
        getattr(text, "model_type", None)
        not in ("glm5_next", "glm5_next_text", "glm5_next_mtp")
        or getattr(tp, "tensor_parallel_size", None) != 8
        or getattr(tp, "pipeline_parallel_size", None) != 1
        or "C550" not in torch.cuda.get_device_name()
    ):
        return False

    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.models.glm5next.common import kda, model

    # FusedRMSNormGated is not globally unique in vLLM. Avoid replacing
    # unrelated FLA and vision operators through the class-name registry.
    changes = []
    for module, key, name, factory in (
        (kda, "FusedRMSNormGated", "rms_norm_sigmoid_gate", _kda_class),
        (model, "SiluAndMulWithClamp", "silu_and_mul_with_clamp", _swiglu_class),
    ):
        base = getattr(module, key)
        if hasattr(base, "_metax_gate_base") or key in op_registry_oot:
            continue
        op = _selected(name)
        if op is not None:
            changes.append((module, key, base, factory(base, op)))
    with ExitStack() as undo:
        for module, key, base, cls in changes:
            undo.callback(setattr, module, key, base)
            setattr(module, key, cls)
        if changes:
            logger.info_once(
                "MetaX GLM5Next selected gated operations: %s",
                tuple(v[1] for v in changes),
            )
        undo.pop_all()
    return bool(changes)
