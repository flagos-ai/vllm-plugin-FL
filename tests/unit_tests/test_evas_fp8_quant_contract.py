# Copyright (c) 2026 BAAI. All rights reserved.
"""Return contracts of the LPU FP8 activation-quant entries.

The review found the replacement returning ``(input, None)`` from a generic
entry and silently downgrading W8A8 to W8A16. These tests pin the three
contracts that keep the entry faithful:

1. the generic entry returns ``(quantized, fp32 scale)`` for the dynamic arms;
2. an unsupported static/scale_ub/padding request fails loudly;
3. the W8A16 "float input, no scale" arm exists only at the MoE call site
   wrapper, not in the generic entry.
"""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.evas.patches.fp8_quant import (
    _lpu_fp8_quantize,
    _scaled_fp8_quant_lpu,
)


def test_dynamic_entry_returns_quantized_container_and_scale():
    x = torch.ones(2, 4, dtype=torch.bfloat16)
    q, scale = _scaled_fp8_quant_lpu(x)
    assert q.shape == x.shape
    assert q.dtype == torch.uint8
    assert scale.dtype == torch.float32
    assert scale.shape == (1,)


def test_static_scaling_fails_loudly():
    x = torch.ones(2, 4)
    with pytest.raises(NotImplementedError):
        _scaled_fp8_quant_lpu(x, scale=torch.ones(1))


def test_padding_and_output_buffers_are_rejected():
    x = torch.ones(2, 4)
    with pytest.raises(NotImplementedError):
        _scaled_fp8_quant_lpu(x, num_token_padding=8)
    with pytest.raises(NotImplementedError):
        _scaled_fp8_quant_lpu(x, output=torch.empty_like(x, dtype=torch.uint8))


def test_w8a16_arm_is_scoped_to_the_moe_call_site():
    seen = []

    def orig(A, A_scale, per_act_token, block_shape=None):
        seen.append((A_scale, per_act_token, block_shape))
        return ("orig",)

    wrapped = _lpu_fp8_quantize(orig)
    A = torch.zeros(1, 2)
    # The MoE shape: float input, no scale, no per-token flag, no block.
    assert wrapped(A, None, False, None) == (A, None)
    assert seen == []
    # Everything else delegates to the upstream quantizer.
    assert wrapped(A, None, True, None) == ("orig",)
    assert wrapped(A, torch.ones(1), False, None) == ("orig",)
    assert len(seen) == 2


def test_group_quant_redirect_binds_the_shared_gems_op():
    """MoE and dense block-quant must resolve the same operator.

    The dense FP8 linear fast path resolves ``per_token_group_quant_fp8``
    through ``get_gems_op``; the MoE redirect must bind that same object (not a
    vendor-qualified copy), or the two call sites silently drift onto
    different kernels.
    """
    from vllm.model_executor.layers.fused_moe import utils as fused_moe_utils

    from vllm_fl.dispatch.backends.vendor.evas.local.gems_ops import get_gems_op
    from vllm_fl.dispatch.backends.vendor.evas.patches.fp8_quant import (
        _redirect_group_quant,
    )

    _redirect_group_quant()
    bound = fused_moe_utils.per_token_group_quant_fp8
    assert bound.__wrapped__ is get_gems_op("per_token_group_quant_fp8")


def test_act_quant_kernel_failure_propagates_without_global_disable(monkeypatch):
    """A failing evas quantizer must not flip the process-wide switch.

    The kernel path is selected only after the usability gate has validated
    device/dtype/layout/op; a failure after that point is a real fault and
    propagates, while the configured path stays as the user left it.
    """
    from vllm_fl.dispatch.backends.vendor.evas.local import e4m3 as mod

    def boom(x, block, eps):
        raise RuntimeError("kernel refused")

    monkeypatch.setattr(mod, "_evas_act_quant_usable", lambda A, b, f: True)
    monkeypatch.setattr(mod, "_ACT_QUANT_OP", boom)
    monkeypatch.setattr(mod, "_ACT_QUANT_EVAS_ENABLED", True)
    x = torch.ones(2, 128, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="kernel refused"):
        mod.quant_act_per_block(x, 128)
    assert mod._ACT_QUANT_EVAS_ENABLED is True
